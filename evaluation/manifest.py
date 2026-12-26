"""Manifest writer for the PitchUp research harness (Req 16.2, 18.3, 14.5).

Every result file (CSV or PNG) written to the Results_Directory gets a sibling
Manifest -- a JSON file with the same base name and a ``.manifest.json`` suffix.
A result file without a matching Manifest is treated as incomplete (Req 16.2),
so the Experiment_Runner (task 25.1) and Figure_Builder (task 25.2) call
:func:`write_manifest` immediately after writing each result/PNG.

The Manifest captures everything needed to rebuild and trust a result:

* the Config and seed list that produced it,
* the protocol version (latest change-log date of ``PROTOCOL_v3.md``),
* the source files/inputs it was derived from (``sources``); for the
  ``sf_city_land`` region these include the real-geography derived files with
  their licence and date,
* the CP-SAT limits and worker count (``solver``), or ``null`` for a run that
  calls no B5,
* the installed version of every pinned package **and** the Python version,
  read from the running environment at execution time via
  ``importlib.metadata`` -- never copied from the pinned dependency file
  (Req 18.3),
* the git commit of the working tree, or ``"uncommitted"`` when the tree is
  dirty, is not a repository, or git is unavailable,
* the process ``argv`` and a UTC ISO-8601 timestamp,
* the hardware (CPU model, physical and logical core counts, total RAM in GB),
  gathered via ``platform``/``os`` with OS-specific fallbacks (``sysctl`` on
  macOS, ``/proc`` on Linux) and degrading gracefully to ``None`` on failure
  so manifest writing never crashes (Req 14.5),
* the solver parameters, the alpha/beta/gamma/size grids, and the statistics
  parameters, and the sources list.

This module lives in ``evaluation/`` and may use the standard library plus any
installed package. It does **not** import ``engine`` internals; callers pass the
Config and parameter blocks as plain mappings.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from datetime import date, datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Mapping

__all__ = [
    "MANIFEST_SUFFIX",
    "PINNED_PACKAGES",
    "PROTOCOL_PATH",
    "REALGEO_DIR",
    "REALGEO_FILES",
    "REALGEO_REGION",
    "manifest_path_for",
    "package_versions",
    "git_commit",
    "hardware_info",
    "parse_protocol_version",
    "protocol_version",
    "realgeo_sources",
    "build_manifest",
    "write_manifest",
]

#: Suffix appended to a result file's base name to form its Manifest path.
#: ``results/e1_raw.csv`` -> ``results/e1_raw.manifest.json`` (Req 16.2).
MANIFEST_SUFFIX = ".manifest.json"

#: The pinned packages whose runtime versions every Manifest records (Req 18.1,
#: 18.3). Distribution names as known to ``importlib.metadata``.
PINNED_PACKAGES = (
    "ortools",
    "numpy",
    "simpy",
    "scipy",
    "statsmodels",
    "pandas",
    "matplotlib",
    "pytest",
    "hypothesis",
)


def manifest_path_for(result_path: str | os.PathLike[str]) -> Path:
    """Return the Manifest path for ``result_path``.

    The Manifest shares the result file's base name (without its final
    extension) and carries the ``.manifest.json`` suffix, in the same
    directory (Req 16.2). ``e6_raw.csv`` -> ``e6_raw.manifest.json`` and
    ``runtime_vs_players.png`` -> ``runtime_vs_players.manifest.json``.
    """
    p = Path(result_path)
    return p.with_name(p.stem + MANIFEST_SUFFIX)


def package_versions(
    packages: Iterable[str] = PINNED_PACKAGES,
) -> dict[str, str | None]:
    """Installed version string of each package, read at runtime (Req 18.3).

    Versions are read from the running environment with
    ``importlib.metadata.version`` -- never copied from the pinned dependency
    file. A package that is not installed maps to ``None`` rather than raising,
    so a Manifest can still be written (the test-suite version gate, not the
    Manifest, is responsible for failing on a missing package).
    """
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _python_version() -> str:
    """The running interpreter's ``major.minor.patch`` version (Req 18.3)."""
    return platform.python_version()


def git_commit(repo_dir: str | os.PathLike[str] | None = None) -> str:
    """Return the current git commit hash, or ``"uncommitted"``.

    Uses ``git rev-parse HEAD`` to read the commit, then ``git status
    --porcelain`` to detect a dirty tree. Returns ``"uncommitted"`` when the
    tree has uncommitted changes, when ``repo_dir`` is not inside a git
    repository, or when git is not available at all -- never raising (Req 16.2
    Manifest ``git_commit`` field; task 23.1 "git commit or 'uncommitted'").
    """
    cwd = os.fspath(repo_dir) if repo_dir is not None else None

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
            )
        except (OSError, ValueError):
            return None
        if out.returncode != 0:
            return None
        return out.stdout.strip()

    commit = _git("rev-parse", "HEAD")
    if not commit:
        return "uncommitted"
    # The pilot writes new files under the protected Results_Directories, so
    # changes there do not make the commit "uncommitted". Every other change does.
    # Imported here because run_all imports this module (top-level import is circular).
    from evaluation.run_all import PROTECTED_RESULTS_SUBDIRS

    excludes = [f":(exclude,top){sub}" for sub in PROTECTED_RESULTS_SUBDIRS]
    status = _git("status", "--porcelain", "--", ":(top)", *excludes)
    # status is "" for a clean tree, non-empty when dirty; None on failure.
    if status is None or status != "":
        return "uncommitted"
    return commit


def _cpu_model() -> str | None:
    """Best-effort human-readable CPU model string, or ``None``."""
    system = platform.system()
    try:
        if system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
            )
            model = out.stdout.strip()
            if out.returncode == 0 and model:
                return model
        elif system == "Linux":
            try:
                text = Path("/proc/cpuinfo").read_text()
            except OSError:
                text = ""
            for line in text.splitlines():
                if line.lower().startswith("model name"):
                    _, _, value = line.partition(":")
                    value = value.strip()
                    if value:
                        return value
        elif system == "Windows":
            model = os.environ.get("PROCESSOR_IDENTIFIER")
            if model:
                return model.strip()
    except (OSError, ValueError):
        pass
    # Fallbacks that work on any platform.
    for candidate in (platform.processor(), platform.machine()):
        if candidate:
            return candidate
    return None


def _logical_cores() -> int | None:
    try:
        return os.cpu_count()
    except (OSError, ValueError):
        return None


def _physical_cores() -> int | None:
    """Physical core count via OS-specific tools, degrading to ``None``."""
    system = platform.system()
    try:
        if system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"],
                capture_output=True,
                text=True,
                check=False,
            )
            if out.returncode == 0:
                value = out.stdout.strip()
                if value.isdigit():
                    return int(value)
        elif system == "Linux":
            try:
                text = Path("/proc/cpuinfo").read_text()
            except OSError:
                text = ""
            # A (physical id, core id) pair identifies one physical core.
            seen: set[tuple[str, str]] = set()
            phys_id: str | None = None
            core_id: str | None = None
            for line in text.splitlines():
                key, _, value = line.partition(":")
                key = key.strip().lower()
                value = value.strip()
                if key == "physical id":
                    phys_id = value
                elif key == "core id":
                    core_id = value
                elif line.strip() == "":
                    if phys_id is not None and core_id is not None:
                        seen.add((phys_id, core_id))
                    phys_id = core_id = None
            if phys_id is not None and core_id is not None:
                seen.add((phys_id, core_id))
            if seen:
                return len(seen)
    except (OSError, ValueError):
        pass
    return None


def _total_ram_gb() -> float | None:
    """Total physical RAM in GB (base-2, GiB), rounded, or ``None``."""
    system = platform.system()
    byte_total: int | None = None
    try:
        if system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=False,
            )
            if out.returncode == 0:
                value = out.stdout.strip()
                if value.isdigit():
                    byte_total = int(value)
        elif system == "Linux":
            try:
                text = Path("/proc/meminfo").read_text()
            except OSError:
                text = ""
            match = re.search(r"^MemTotal:\s+(\d+)\s*kB", text, re.MULTILINE)
            if match:
                byte_total = int(match.group(1)) * 1024
        if byte_total is None:
            # Portable fallback where the POSIX sysconf keys exist.
            page_size = getattr(os, "sysconf_names", {}).get("SC_PAGE_SIZE")
            phys_pages = getattr(os, "sysconf_names", {}).get("SC_PHYS_PAGES")
            if page_size is not None and phys_pages is not None:
                byte_total = os.sysconf("SC_PAGE_SIZE") * os.sysconf(
                    "SC_PHYS_PAGES"
                )
    except (OSError, ValueError, AttributeError):
        byte_total = None
    if byte_total is None or byte_total <= 0:
        return None
    return round(byte_total / (1024**3), 2)


def hardware_info() -> dict[str, Any]:
    """Describe the host hardware for the scalability Manifest (Req 14.5).

    Every field degrades to ``None`` on failure so a Manifest is always
    writable: ``cpu_model`` (str), ``physical_cores`` (int), ``logical_cores``
    (int), ``ram_gb`` (float, base-2 GiB), plus the ``platform``/``machine``
    strings for context.
    """
    return {
        "cpu_model": _cpu_model(),
        "physical_cores": _physical_cores(),
        "logical_cores": _logical_cores(),
        "ram_gb": _total_ram_gb(),
        "platform": platform.platform(),
        "machine": platform.machine() or None,
    }


#: The frozen v3 protocol. Its change log supplies ``protocol_version`` (V3.A12).
PROTOCOL_PATH = Path(__file__).resolve().with_name("PROTOCOL_v3.md")

#: Repository root, used to write derived-file paths relative to the repo.
REPO_ROOT = Path(__file__).resolve().parent.parent

#: Region whose runs read the real-geography derived files (protocol D14).
REALGEO_REGION = "sf_city_land"

#: Directory of the real-geography derived files and their manifest sidecars.
REALGEO_DIR = Path(__file__).resolve().parent / "data" / "derived"

#: Derived files cited under ``sources`` when the region is ``sf_city_land``.
REALGEO_FILES = (
    "sf_block_groups.csv",
    "sf_city_boundary.wkt",
    "sf_coastline.csv",
    "sf_soccer_pitches.csv",
)

_CHANGE_LOG_HEADING = "## 5. Change log"
_DATED_ENTRY = re.compile(r"^- (\d{4}-\d{2}-\d{2})")


def parse_protocol_version(text: str) -> str:
    """Return the latest date among the change-log entries of a protocol text.

    Only bullets that begin with an ISO date, and that follow the
    ``## 5. Change log`` heading, count. Dates are compared as calendar dates,
    so the answer is the latest entry wherever it sits in the log.
    """
    _, sep, log = text.partition(_CHANGE_LOG_HEADING)
    if not sep:
        raise ValueError(f"protocol has no {_CHANGE_LOG_HEADING!r} heading")
    dates: list[str] = []
    for line in log.splitlines():
        match = _DATED_ENTRY.match(line)
        if match:
            dates.append(match.group(1))
    if not dates:
        raise ValueError("protocol change log has no dated entries")
    return max(dates, key=date.fromisoformat)


def protocol_version(path: str | os.PathLike[str] = PROTOCOL_PATH) -> str:
    """The latest change-log date of the v3 protocol file (V3.A12)."""
    return parse_protocol_version(Path(path).read_text(encoding="utf-8"))


def _realgeo_licence(meta: Mapping[str, Any]) -> str:
    """Licence text from a derived-data manifest (one or two licence fields)."""
    parts = [str(meta[key]) for key in ("licence", "licence_tiger", "licence_acs") if meta.get(key)]
    if not parts:
        raise ValueError("derived-data manifest records no licence")
    return "; ".join(parts)


def _realgeo_date(meta: Mapping[str, Any]) -> tuple[str, str]:
    """UTC date and its kind: the retrieval time when recorded, else generation time."""
    if meta.get("retrieved_utc"):
        return str(meta["retrieved_utc"]), "retrieved"
    if meta.get("generated_utc"):
        return str(meta["generated_utc"]), "generated"
    raise ValueError("derived-data manifest records no retrieval or generation time")


def _repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def realgeo_sources(
    derived_dir: str | os.PathLike[str] = REALGEO_DIR,
) -> list[dict[str, Any]]:
    """Source entries for the real-geography derived files (protocol D7, D14 to D16).

    Each entry gives the file path, its licence, and a UTC date read from the
    file's ``.manifest.json`` sidecar. ``date_kind`` is ``"retrieved"`` when the
    sidecar records a retrieval time (the census population file) and
    ``"generated"`` when it records only the generation time.
    """
    base = Path(derived_dir)
    entries: list[dict[str, Any]] = []
    for name in REALGEO_FILES:
        data = base / name
        sidecar = manifest_path_for(data)
        if not data.is_file() or not sidecar.is_file():
            raise FileNotFoundError(f"real-geography file or manifest missing: {data}")
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        when, kind = _realgeo_date(meta)
        entries.append(
            {
                "path": _repo_relative(data),
                "licence": _realgeo_licence(meta),
                "date_utc": when,
                "date_kind": kind,
            }
        )
    return entries


def _source_entry(source: Any) -> dict[str, Any]:
    """One ``sources`` entry: a mapping is kept as is, a path becomes ``{"path": ...}``."""
    if isinstance(source, Mapping):
        return {str(k): _to_jsonable(v) for k, v in source.items()}
    return {"path": os.fspath(source)}


def _sources_for(
    sources: Iterable[Any], region: str | None
) -> list[dict[str, Any]]:
    """The ``sources`` list: the caller's files, plus the real-geography files
    when the region is ``sf_city_land`` (V3.A12)."""
    entries = [_source_entry(s) for s in sources]
    if region == REALGEO_REGION:
        entries.extend(realgeo_sources())
    return entries


def _to_jsonable(value: Any) -> Any:
    """Coerce ``value`` into something ``json.dumps`` can serialize.

    Mappings and sequences are converted recursively; frozensets/sets become
    sorted lists; anything else that is not a JSON primitive falls back to its
    ``repr`` so a stray Config object can never break Manifest writing.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(_to_jsonable(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return repr(value)


def build_manifest(
    result_path: str | os.PathLike[str],
    *,
    config: Any = None,
    seeds: Iterable[int] | None = None,
    sources: Iterable[str | os.PathLike[str]] = (),
    solver: Mapping[str, Any] | None = None,
    grids: Mapping[str, Any] | None = None,
    stats: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    repo_dir: str | os.PathLike[str] | None = None,
    region: str | None = None,
) -> dict[str, Any]:
    """Build the Manifest dict for ``result_path`` without writing it.

    Pure (apart from reading the environment) so callers and tests can inspect
    the structure. The returned mapping follows the design schema:
    ``{result_file, protocol_version, region, sources, config, seeds, packages,
    python, git_commit, argv, utc_timestamp, hardware, solver, grids, stats}``.
    ``solver`` is always present and is ``None`` unless the caller passes the
    CP-SAT settings of a run that calls B5. ``sources`` is a list of
    ``{"path": ...}`` entries; ``region`` decides whether the real-geography
    entries are added.
    """
    result = Path(result_path)
    repo = repo_dir if repo_dir is not None else result.parent

    manifest: dict[str, Any] = {
        "result_file": result.name,
        "protocol_version": protocol_version(),
        "region": region,
        "sources": _sources_for(sources, region),
        "config": _to_jsonable(config),
        "seeds": [int(s) for s in seeds] if seeds is not None else None,
        "packages": package_versions(),
        "python": _python_version(),
        "git_commit": git_commit(repo),
        "argv": list(sys.argv),
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware_info(),
        "solver": _to_jsonable(solver) if solver is not None else None,
        "grids": _to_jsonable(grids) if grids is not None else None,
        "stats": _to_jsonable(stats) if stats is not None else None,
    }
    if extra:
        for key, value in extra.items():
            manifest[str(key)] = _to_jsonable(value)
    return manifest


def write_manifest(
    result_path: str | os.PathLike[str],
    *,
    config: Any = None,
    seeds: Iterable[int] | None = None,
    sources: Iterable[str | os.PathLike[str]] = (),
    solver: Mapping[str, Any] | None = None,
    grids: Mapping[str, Any] | None = None,
    stats: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    repo_dir: str | os.PathLike[str] | None = None,
    region: str | None = None,
) -> Path:
    """Write ``<base>.manifest.json`` next to ``result_path`` and return it.

    Designed so the Experiment_Runner (task 25.1) and Figure_Builder (task
    25.2) call it right after writing each result file or PNG (Req 16.2):

        write_manifest(csv_path, config=cfg, seeds=seed_list,
                       solver=solver_params, grids=grid_block,
                       stats=stats_params, sources=[input_csv])

    The JSON is written with sorted keys and a trailing newline so two runs on
    the same machine produce byte-identical Manifests apart from the timestamp,
    git state, and argv.
    """
    manifest = build_manifest(
        result_path,
        config=config,
        seeds=seeds,
        sources=sources,
        solver=solver,
        grids=grids,
        stats=stats,
        extra=extra,
        repo_dir=repo_dir,
        region=region,
    )
    out_path = manifest_path_for(result_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)
    out_path.write_text(text + "\n", encoding="utf-8")
    return out_path
