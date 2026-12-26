"""Smoke runner for one experiment config (V3.A30, Req 16.2, 20.8, 20.12).

Runs :func:`evaluation.runner.run_experiment` on one config with a chosen seed
count and an optional method list, for quick checks before a full run.

Rules
-----
* The output folder must lie strictly under ``evaluation/smoke/``. Any other
  path is refused before anything is written, and the exit code is
  :data:`EXIT_REFUSED`.
* No repo config is edited. The runner writes a temporary copy under ``/tmp``
  with ``[run].n_seeds`` and ``[run].methods`` overridden, and ``base`` set to
  the absolute path of the base config without the ``.toml`` suffix. The copy
  is deleted after the run.
* Manifests point at the repo config, not the temporary copy. After the run,
  each manifest this module wrote has its config source replaced by the repo
  file (repo-relative path and SHA-256 of its bytes on disk), its ``config``
  block replaced by the repo config as parsed, and a ``smoke_overrides`` block
  added. That block records ``n_seeds``, ``methods`` and the absolute ``base``
  path that the temporary copy used.
* ``scalability`` configs run through :func:`evaluation.runner.run_scalability`
  with the same temporary copy. ``--grid-players``, ``--grid-games``,
  ``--total-budget-s`` and ``--per-run-time-limit-s`` override that copy's
  ``[grid]`` and ``[limits]`` tables. They are refused for other kinds, and the
  values used are recorded under ``smoke_overrides``. The per-run limit comes
  from the copy, so ``per_run_timeout_s`` is not passed for this kind.
  The copy sets ``[extension] enabled = false`` (V3.8, CTO decision 2026-11-14),
  so ``run_scalability`` runs only the base grid, and the setting is recorded
  under ``smoke_overrides.extension``. The copy's ``[limits].total_budget_s``
  (default :data:`SCALABILITY_SMOKE_BUDGET_S`) still bounds the base grid. After
  the run, only base-grid sizes with methods x seeds rows are kept in the raw
  and agg CSVs. Any extension row or partial base size is dropped, the counts go
  under ``smoke_overrides.scalability_bound``, and an incomplete base size makes
  the run exit non-zero.
* ``run_experiment`` and ``run_scalability`` do not write ``failures.csv``, so
  this module writes it.
* Method ids are checked against :data:`engine.METHOD_IDS` before any run
  starts. An unknown id would otherwise surface only as an ``error`` row inside
  a worker.
* Run as ``python -m evaluation.smoke_run``. The ``__main__`` guard is required
  because ``run_experiment`` uses a spawned ``ProcessPoolExecutor``.

Exit codes: :data:`EXIT_OK` for a clean run; :data:`EXIT_FAILED` when the run
raised or wrote at least one failures row; :data:`EXIT_REFUSED` when the run
was refused before writing (bad output folder, unknown method, unreadable or
unsupported config).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Optional, Sequence

from engine import METHOD_IDS
from evaluation.manifest import manifest_path_for
from evaluation.run_all import DEFAULT_PER_RUN_TIMEOUT_S
from evaluation.runner import (
    ConfigError,
    FailureLog,
    load_config,
    run_experiment,
    run_scalability,
)

__all__ = [
    "EXIT_OK",
    "EXIT_FAILED",
    "EXIT_REFUSED",
    "SMOKE_ROOT",
    "TEMP_PARENT",
    "main",
]

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 2

#: The only folder smoke output may be written under (V3.A30).
SMOKE_ROOT: Path = Path(__file__).resolve().parent / "smoke"

#: Parent folder for the temporary config copy. Kept outside the repo.
TEMP_PARENT: Path = Path("/tmp")

#: Repository root. Manifest source paths for repo files are written relative to it.
REPO_ROOT: Path = Path(__file__).resolve().parent.parent

# Config kinds the smoke runner refuses. They need dedicated entry points that
# ``run_all`` calls, and ``run_experiment`` does not dispatch them. ``scalability``
# is not listed: it is dispatched to ``run_scalability``.
_UNSUPPORTED_KINDS: frozenset[str] = frozenset({"grid", "reduction"})

#: Total budget (s) for a scalability smoke when ``--total-budget-s`` is not given.
#: The budget bounds the base grid in the temporary copy. The doubling extension is
#: switched off there (``[extension] enabled = false``).
SCALABILITY_SMOKE_BUDGET_S: float = 240.0


# ===========================================================================
# Temporary config writer
# ===========================================================================
# tomllib reads TOML but cannot write it, and no TOML writer is pinned for this
# project. The writer below covers the value types the experiment configs use:
# strings, numbers, booleans, arrays, nested tables, and arrays of tables.
_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _toml_key(key: str) -> str:
    return key if _BARE_KEY_RE.match(key) else json.dumps(key)


def _is_table_value(value: Any) -> bool:
    """True for a dict, or a non-empty list of dicts (an array of tables)."""
    if isinstance(value, dict):
        return True
    return isinstance(value, list) and len(value) > 0 and all(
        isinstance(v, dict) for v in value
    )


def _toml_inline(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_inline(v) for v in value) + "]"
    raise TypeError(f"cannot write a {type(value).__name__} value to TOML")


def _toml_lines(table: dict[str, Any], prefix: tuple[str, ...], lines: list[str]) -> None:
    """Append ``table`` as TOML: scalar keys first, then each sub-table."""
    for key, value in table.items():
        if not _is_table_value(value):
            lines.append(f"{_toml_key(key)} = {_toml_inline(value)}")
    for key, value in table.items():
        if not _is_table_value(value):
            continue
        path = ".".join(_toml_key(p) for p in (*prefix, key))
        is_array = isinstance(value, list)
        for item in (value if is_array else [value]):
            lines.append("")
            lines.append(f"[[{path}]]" if is_array else f"[{path}]")
            _toml_lines(item, (*prefix, key), lines)


def _write_toml(raw: dict[str, Any], path: Path) -> None:
    """Write ``raw`` to ``path`` and check that it parses back to the same data."""
    lines: list[str] = []
    _toml_lines(raw, (), lines)
    text = "\n".join(lines).strip("\n") + "\n"
    if tomllib.loads(text) != raw:
        raise ValueError(f"temporary config {path} does not round-trip through tomllib")
    path.write_text(text, encoding="utf-8")


# ===========================================================================
# Helpers
# ===========================================================================
def _refuse(message: str) -> int:
    print(message, file=sys.stderr)
    return EXIT_REFUSED


def _data_rows(path: Path) -> int:
    """Count CSV data rows, not counting the header line."""
    with path.open(newline="", encoding="utf-8") as fh:
        return max(sum(1 for _ in csv.reader(fh)) - 1, 0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _path_text(path: Path) -> str:
    """Repo-relative POSIX path for a file inside the repo, else its absolute path."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _point_manifest_at_repo_config(
    result_path: Path,
    *,
    temp_cfg: Path,
    repo_cfg: Path,
    repo_raw: dict[str, Any],
    digest: str,
    overrides: dict[str, Any],
) -> None:
    """Rewrite one manifest this run wrote so it cites the repo config.

    ``run_experiment`` records the temporary copy as the config source and
    the overridden copy as ``config``. This replaces the source with the repo
    file and its hash, sets ``config`` to the repo config as parsed, and adds
    ``smoke_overrides``. Manifests not written by this run are never touched.
    """
    manifest = manifest_path_for(result_path)
    if not manifest.is_file():
        return
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    temp_resolved = temp_cfg.resolve()
    repo_resolved = repo_cfg.resolve()
    other_sources = [
        s
        for s in doc.get("sources", [])
        if Path(s.get("path", "")).resolve() not in (temp_resolved, repo_resolved)
    ]
    doc["sources"] = [{"path": _path_text(repo_cfg), "sha256": digest}, *other_sources]
    if doc.get("config") is not None:
        doc["config"] = repo_raw
    doc["smoke_overrides"] = overrides
    manifest.write_text(
        json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _bound_scalability_outputs(
    raw_path: Path,
    agg_path: Path,
    *,
    experiment_id: str,
    base_sizes: set[tuple[int, int]],
    expected_rows: int,
) -> dict[str, Any]:
    """Keep only complete base-grid sizes in the smoke raw and agg CSVs.

    ``run_scalability`` writes every size it ran. That includes the doubling
    extension (player counts above the base grid) and a base size that the
    budget cut short, which keeps only the replications finished before the
    cut. This keeps a base size only when it has ``expected_rows`` raw rows
    (methods x seeds), then rewrites the raw and agg CSVs with the same columns.
    Returns the dropped counts and the incomplete base sizes for
    ``smoke_overrides``.
    """
    with raw_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        raw_fields = list(reader.fieldnames or [])
        raw_rows = list(reader)
    sizes = [(int(r["n_players"]), int(r["n_games"])) for r in raw_rows]
    extension_rows = sum(1 for s in sizes if s not in base_sizes)
    base_counts: dict[tuple[int, int], int] = {}
    for s in sizes:
        if s in base_sizes:
            base_counts[s] = base_counts.get(s, 0) + 1
    complete = {s for s in base_sizes if base_counts.get(s, 0) == expected_rows}
    incomplete = sorted(base_sizes - complete)
    kept = [r for r, s in zip(raw_rows, sizes) if s in complete]
    partial_rows = sum(base_counts.get(s, 0) for s in incomplete)
    with raw_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=raw_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(kept)

    complete_ids = {f"{experiment_id}_{p}x{g}" for p, g in complete}
    with agg_path.open(newline="", encoding="utf-8") as fh:
        agg_reader = csv.DictReader(fh)
        agg_fields = list(agg_reader.fieldnames or [])
        agg_rows = [r for r in agg_reader if r.get("config_id") in complete_ids]
    with agg_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=agg_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(agg_rows)

    return {
        "extension_rows_dropped": extension_rows,
        "partial_base_rows_dropped": partial_rows,
        "incomplete_base_sizes": [f"{p}x{g}" for p, g in incomplete],
        "raw_rows_kept": len(kept),
    }


# ===========================================================================
# Entry point
# ===========================================================================
def main(
    argv: Optional[Sequence[str]] = None,
    *,
    smoke_root: Path = SMOKE_ROOT,
    temp_parent: Path = TEMP_PARENT,
    per_run_timeout_s: float = DEFAULT_PER_RUN_TIMEOUT_S,
) -> int:
    """Run one config as a smoke check and return the exit code.

    ``smoke_root`` and ``temp_parent`` are testability seams. The tests point them
    at a temporary directory so the real ``evaluation/smoke/`` is never written
    by the test suite.
    """
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.smoke_run",
        description="Run one experiment config with a seed count and an optional method list.",
    )
    parser.add_argument(
        "config",
        help="experiment config, e.g. evaluation/configs/e3c_correlated.toml (read only)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="output folder; must lie under evaluation/smoke/",
    )
    parser.add_argument(
        "--seeds",
        required=True,
        type=int,
        help="number of seeds, starting at the config's seed0",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        metavar="ID",
        help="method ids to run; default is the config's own method list",
    )
    parser.add_argument(
        "--grid-players",
        nargs="+",
        type=int,
        default=None,
        metavar="N",
        help="scalability only: player counts for the temporary copy's [grid].players",
    )
    parser.add_argument(
        "--grid-games",
        nargs="+",
        type=int,
        default=None,
        metavar="N",
        help="scalability only: game counts for the temporary copy's [grid].games",
    )
    parser.add_argument(
        "--total-budget-s",
        type=float,
        default=None,
        metavar="S",
        help="scalability only: [limits].total_budget_s for the temporary copy",
    )
    parser.add_argument(
        "--per-run-time-limit-s",
        type=float,
        default=None,
        metavar="S",
        help="scalability only: [limits].per_run_time_limit_s for the temporary copy",
    )
    ns = parser.parse_args(list(argv) if argv is not None else None)

    # --- 1. Refuse any output folder outside the smoke root, before writing. ---
    out = Path(ns.out).resolve()
    root = Path(smoke_root).resolve()
    if out == root or not out.is_relative_to(root):
        return _refuse(
            f"Refusing to write to {ns.out}: the output folder must lie under "
            f"{root}. Nothing was written."
        )
    if ns.seeds < 1:
        return _refuse("Refusing to run: --seeds must be >= 1. Nothing was written.")

    # --- 2. Load the config (read only) and check what the run would use. ---
    src = Path(ns.config)
    try:
        digest = _sha256(src)
        ec = load_config(src)
    except (OSError, ConfigError) as exc:
        return _refuse(f"Refusing to run: {exc}. Nothing was written.")
    if ec.kind in _UNSUPPORTED_KINDS:
        return _refuse(
            f"Refusing to run {src}: a '{ec.kind}' config needs its dedicated run_all "
            "entry point, and run_experiment does not dispatch it. Nothing was written."
        )
    scale_flags = {
        "--grid-players": ns.grid_players,
        "--grid-games": ns.grid_games,
        "--total-budget-s": ns.total_budget_s,
        "--per-run-time-limit-s": ns.per_run_time_limit_s,
    }
    given_flags = [flag for flag, val in scale_flags.items() if val is not None]
    if given_flags and ec.kind != "scalability":
        return _refuse(
            f"Refusing to run {src}: {', '.join(given_flags)} apply only to scalability "
            f"configs, not '{ec.kind}'. Nothing was written."
        )
    if any(v < 1 for v in (ns.grid_players or []) + (ns.grid_games or [])):
        return _refuse("Refusing to run: --grid-players and --grid-games must be >= 1. Nothing was written.")
    if ns.total_budget_s is not None and not (math.isfinite(ns.total_budget_s) and ns.total_budget_s >= 0):
        return _refuse("Refusing to run: --total-budget-s must be a finite number >= 0. Nothing was written.")
    if ns.per_run_time_limit_s is not None and not (
        math.isfinite(ns.per_run_time_limit_s) and ns.per_run_time_limit_s > 0
    ):
        return _refuse("Refusing to run: --per-run-time-limit-s must be a finite number > 0. Nothing was written.")

    run_tbl = {**ec.base.get("run", {}), **ec.raw.get("run", {})}
    methods = (
        list(ns.methods) if ns.methods else [str(m) for m in run_tbl.get("methods", [])]
    )
    if not methods:
        return _refuse(f"Refusing to run {src}: no method ids given or configured. Nothing was written.")
    unknown = [m for m in methods if m not in METHOD_IDS]
    if unknown:
        return _refuse(
            f"Refusing to run: unknown method id(s) {', '.join(unknown)}; valid ids are: "
            f"{', '.join(METHOD_IDS)}. Nothing was written."
        )

    # --- 3. Write the temporary copy: n_seeds, methods, and an absolute base. ---
    base_name = str(ec.raw.get("base", "baseline"))
    base_abs = str(src.resolve().parent / base_name)
    run_raw = dict(ec.raw.get("run", {}))
    run_raw["n_seeds"] = int(ns.seeds)
    run_raw["methods"] = methods
    temp_raw = {
        **ec.raw,
        "base": base_abs,
        "run": run_raw,
    }
    overrides: dict[str, Any] = {"n_seeds": int(ns.seeds), "methods": methods, "base": base_abs}
    if ec.kind == "scalability":
        grid_set: dict[str, Any] = {}
        limits_set: dict[str, Any] = {}
        if ns.grid_players is not None:
            grid_set["players"] = [int(p) for p in ns.grid_players]
        if ns.grid_games is not None:
            grid_set["games"] = [int(g) for g in ns.grid_games]
        # The budget always applies to a scalability smoke: it is the only bound on the
        # doubling extension. The default applies when --total-budget-s is not given.
        limits_set["total_budget_s"] = (
            float(ns.total_budget_s)
            if ns.total_budget_s is not None
            else SCALABILITY_SMOKE_BUDGET_S
        )
        if ns.per_run_time_limit_s is not None:
            limits_set["per_run_time_limit_s"] = float(ns.per_run_time_limit_s)
        temp_raw["grid"] = {**ec.raw.get("grid", {}), **grid_set}
        temp_raw["limits"] = {**ec.raw.get("limits", {}), **limits_set}
        # V3.8 (CTO decision 2026-11-14): the doubling extension is off in the copy only,
        # so the smoke covers the base grid. The repo config is not changed.
        temp_raw["extension"] = {**ec.raw.get("extension", {}), "enabled": False}
        overrides["extension"] = {"enabled": False}
        if grid_set:
            overrides["grid"] = grid_set
        if limits_set:
            overrides["limits"] = limits_set
    try:
        temp_dir = Path(tempfile.mkdtemp(prefix="pitchup_smoke_", dir=temp_parent))
        temp_cfg = temp_dir / src.name
        _write_toml(temp_raw, temp_cfg)
    except (OSError, TypeError, ValueError) as exc:
        return _refuse(
            f"Refusing to run: could not write the temporary config copy ({exc}). "
            "Nothing was written to the output folder."
        )

    # --- 4. Run, write failures.csv (run_experiment does not), then cite the repo config. ---
    out.mkdir(parents=True, exist_ok=True)
    failures = FailureLog()
    written: list[Path] = []
    error: Optional[str] = None
    try:
        try:
            if ec.kind == "scalability":
                # run_scalability reads the per-run limit from the copy's [limits].
                written = run_scalability(temp_cfg, out, failures=failures)
            else:
                written = run_experiment(
                    temp_cfg, out, failures=failures, per_run_timeout_s=per_run_timeout_s
                )
        except Exception as exc:  # any failure must end in a non-zero exit
            error = f"{type(exc).__name__}: {exc}"
        failures_path = failures.write(out, manifest_sources=[src.resolve()])
        if ec.kind == "scalability" and error is None:
            raw_written = next(Path(p) for p in written if Path(p).name.endswith("_raw.csv"))
            agg_written = next(Path(p) for p in written if Path(p).name.endswith("_agg.csv"))
            try:
                bound = _bound_scalability_outputs(
                    raw_written,
                    agg_written,
                    experiment_id=ec.experiment_id,
                    base_sizes={
                        (int(p), int(g))
                        for p in temp_raw["grid"]["players"]
                        for g in temp_raw["grid"]["games"]
                    },
                    expected_rows=len(methods) * int(ns.seeds),
                )
            except (OSError, ValueError, KeyError) as exc:
                error = f"bounding the scalability outputs failed: {type(exc).__name__}: {exc}"
            else:
                overrides["scalability_bound"] = bound
        for result_path in [*written, failures_path]:
            _point_manifest_at_repo_config(
                Path(result_path),
                temp_cfg=temp_cfg,
                repo_cfg=src,
                repo_raw=ec.raw,
                digest=digest,
                overrides=overrides,
            )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"source config: {_path_text(src)} sha256={digest}")
    print(f"output folder: {out}")
    for path in written:
        if Path(path).name.endswith(("_raw.csv", "_agg.csv")):
            print(f"{Path(path).name}: {_data_rows(Path(path))} data rows")
    print(f"{failures_path.name}: {_data_rows(failures_path)} data rows")
    bound = overrides.get("scalability_bound")
    if bound is not None:
        print(
            f"scalability bound: {bound['extension_rows_dropped']} extension row(s) and "
            f"{bound['partial_base_rows_dropped']} partial base row(s) dropped; "
            f"{len(bound['incomplete_base_sizes'])} incomplete base size(s)"
        )

    if error is not None:
        print(f"run failed: {error}", file=sys.stderr)
    if failures.row_count:
        print(f"{failures.row_count} failure row(s) in {failures_path}", file=sys.stderr)
    incomplete = bound["incomplete_base_sizes"] if bound is not None else []
    if incomplete:
        print(
            "incomplete base size(s) removed from the smoke output (raise --total-budget-s): "
            + ", ".join(incomplete),
            file=sys.stderr,
        )
    failed = error is not None or failures.row_count or bool(incomplete)
    return EXIT_FAILED if failed else EXIT_OK


if __name__ == "__main__":  # pragma: no cover - exercised via `python -m`
    # The __main__ guard is required so spawned ProcessPoolExecutor workers do
    # not re-run this module (see the module docstring).
    raise SystemExit(main())
