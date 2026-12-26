"""Results index and completeness check for the PitchUp harness (Req 16.4, 16.8).

Two jobs live here, both run by ``evaluation/run_all.py`` (task 25.4) after the
Experiment_Runner (task 25.1) and Figure_Builder (task 25.2) have written every
CSV and PNG to the Results_Directory:

1. :func:`write_index` writes ``results/index.json`` -- the map from each paper
   Results section 5.1-5.8 (P21) to the CSV and PNG files in the
   Results_Directory that support it. Only files that actually exist are
   listed, so the index never points at a file that was not produced (Req 16.4,
   which requires every path in the index to exist).

2. :func:`completeness_check` verifies the two invariants Req 16.8 states:
   (a) every CSV and PNG in the Results_Directory has a matching Manifest
   (via :func:`evaluation.manifest.manifest_path_for`), and
   (b) every path named in ``index.json`` exists in the Results_Directory.
   It returns a structured :class:`CompletenessResult` (an ``ok`` flag plus the
   named offending files) so ``run_all`` can decide the process exit code
   (Req 16.8 "name each offending file and exit with a non-zero exit code").

Section -> file mapping (Req 16.4)
----------------------------------
The exact file *names* are not known ahead of time: the Experiment_Runner names
raw/aggregated CSVs after each config id (``e1_raw.csv``, ``e1_agg.csv``,
``alpha_raw.csv``, ...), and a run may be a subset (``--only E1``), so only some
files exist on any given run. The mapping is therefore declared *structurally*
-- each section owns a set of file-name prefixes (for CSVs) and figure name
substrings (for PNGs) -- and :func:`build_index` resolves it against whatever
files are actually present. A section with no produced files maps to empty
lists rather than to a missing file (keeping Req 16.4's "every path exists"
invariant true even for a subset run).

The eight sections follow the paper's Results order (P16, P21: problem -> model
-> algorithm -> experiments -> results), grouping the experiments by the
question each answers:

* **5.1 Baseline comparison** -- E1 across all Methods (the headline
  formation/fill/quality comparison).
* **5.2 Problem structure sensitivity** -- E2 density, E4 search radius, E5
  temporal availability (how the static result moves with the instance).
* **5.3 Scalability and runtime** -- the scalability study (runtime vs
  Players/Games, |E| vs size).
* **5.4 Exact comparison and optimality gap** -- E6 (Proposed vs the exact B5
  optimum: formation gap and quality gap vs size) and its dropped-sizes record.
* **5.5 Dynamic recovery** -- E3 cancellation and the gamma sweep (recovery
  rate, churn).
* **5.6 Parameter sensitivity** -- the alpha sweep; the beta Weighted_Variant
  study is retired (D26), and its heatmap is removed under Requirement 16.3.
* **5.7 Ablation** -- E7 (the full Proposed Method vs its five ablations).
* **5.8 Scenarios and robustness** -- scenarios A-H, the 3DM reduction check
  (complexity evidence), and the failures log that documents what did not run.

The Stats_Module writes ``<exp>_stats.csv`` beside each experiment's raw CSV;
those files share the experiment prefix, so they are indexed under the same
section as the experiment they summarize.

This module lives in ``evaluation/`` and uses only the standard library plus the
sibling :mod:`evaluation.manifest`. It does not import ``engine``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from evaluation.manifest import MANIFEST_SUFFIX, manifest_path_for

__all__ = [
    "INDEX_FILENAME",
    "RESULT_EXTENSIONS",
    "SECTION_TITLES",
    "SECTION_RULES",
    "CompletenessResult",
    "build_index",
    "write_index",
    "completeness_check",
]

#: Name of the Results index file written in the Results_Directory (Req 16.4).
INDEX_FILENAME = "index.json"

#: The result-file extensions the index and completeness check consider. The
#: Manifest sidecars themselves (``.manifest.json``) are not results and are
#: excluded from both the index and the "needs a Manifest" check.
RESULT_EXTENSIONS: tuple[str, ...] = (".csv", ".png")

#: Human-readable titles for each paper Results section (Req 16.4, P21).
SECTION_TITLES: dict[str, str] = {
    "5.1": "Baseline comparison",
    "5.2": "Problem structure sensitivity",
    "5.3": "Scalability and runtime",
    "5.4": "Exact comparison and optimality gap",
    "5.5": "Dynamic recovery",
    "5.6": "Parameter sensitivity",
    "5.7": "Ablation",
    "5.8": "Scenarios and robustness",
}


@dataclass(frozen=True)
class _SectionRule:
    """How to recognise the files that belong to one Results section.

    A file (CSV or PNG) belongs to the section when its *stem* starts with one
    of ``csv_prefixes`` (used for the Experiment_Runner's ``<id>_raw.csv`` /
    ``<id>_agg.csv`` / ``<id>_stats.csv`` family and the named auxiliary CSVs),
    or when its name contains one of ``png_substrings`` (the Figure_Builder's
    descriptive PNG names, Req 16.3). ``exact_names`` matches specific files by
    full name (e.g. ``failures.csv``, ``reduction_3dm.csv``). Matching is
    case-insensitive so ``E1_raw.csv`` and ``e1_raw.csv`` both resolve.
    """

    csv_prefixes: tuple[str, ...] = ()
    png_substrings: tuple[str, ...] = ()
    exact_names: tuple[str, ...] = ()


#: The declared section -> matching rules (Req 16.4). Prefixes/substrings are
#: lower-case; matching lower-cases the candidate file name. The scenario
#: config ids A-H produce ``a_raw.csv`` ... ``h_raw.csv`` (the Experiment_Runner
#: lower-cases each config id), so 5.8 lists the single-letter scenario stems.
SECTION_RULES: dict[str, _SectionRule] = {
    # 5.1 Baseline comparison -- E1.
    "5.1": _SectionRule(
        csv_prefixes=("e1_raw", "e1_agg", "e1_stats", "e1_"),
        png_substrings=("baseline", "formation_rate_by_method", "fill_rate_by_method"),
    ),
    # 5.2 Problem structure sensitivity -- E2 density, E4 radius, E5 availability.
    "5.2": _SectionRule(
        csv_prefixes=(
            "e2_raw", "e2_agg", "e2_stats", "e2_",
            "e4_raw", "e4_agg", "e4_stats", "e4_",
            "e5_raw", "e5_agg", "e5_stats", "e5_",
        ),
        png_substrings=(
            "formation_rate_vs_density",
            "formation_rate_by_radius",
            "formation_rate_by_availability",
        ),
    ),
    # 5.3 Scalability and runtime.
    "5.3": _SectionRule(
        csv_prefixes=("scalability_raw", "scalability_agg", "scalability_stats", "scalability_"),
        png_substrings=(
            "runtime_vs_players",
            "runtime_vs_games",
            "edges_vs_size",
            "e_vs_size",
        ),
    ),
    # 5.4 Exact comparison and optimality gap -- E6 and its dropped-sizes record.
    "5.4": _SectionRule(
        csv_prefixes=("e6_raw", "e6_agg", "e6_stats", "e6_dropped_sizes", "e6_"),
        png_substrings=(
            "formation_gap_vs_size",
            "quality_gap_vs_size",
            "gap_vs_size",
        ),
    ),
    # 5.5 Dynamic recovery -- E3 cancellation and the gamma sweep.
    "5.5": _SectionRule(
        csv_prefixes=(
            "e3_raw", "e3_agg", "e3_stats", "e3_",
            "gamma_raw", "gamma_agg", "gamma_stats", "gamma_",
        ),
        png_substrings=(
            "recovery_rate_vs_cancellation",
            "recovery_rate",
            "churn_vs_gamma",
        ),
    ),
    # 5.6 Parameter sensitivity -- alpha sweep and beta Weighted_Variant study.
    "5.6": _SectionRule(
        csv_prefixes=(
            "alpha_raw", "alpha_agg", "alpha_stats", "alpha_",
            "beta_raw", "beta_agg", "beta_stats", "beta_",
        ),
        png_substrings=(
            "formation_rate_vs_alpha",
            "alpha_sweep",
        ),
    ),
    # 5.7 Ablation -- E7.
    "5.7": _SectionRule(
        csv_prefixes=("e7_raw", "e7_agg", "e7_stats", "e7_"),
        png_substrings=("ablation",),
    ),
    # 5.8 Scenarios and robustness -- scenarios A-H, reduction check, failures.
    "5.8": _SectionRule(
        csv_prefixes=(
            "a_raw", "a_agg", "a_stats",
            "b_raw", "b_agg", "b_stats",
            "c_raw", "c_agg", "c_stats",
            "d_raw", "d_agg", "d_stats",
            "e_raw", "e_agg", "e_stats",
            "f_raw", "f_agg", "f_stats",
            "g_raw", "g_agg", "g_stats",
            "h_raw", "h_agg", "h_stats",
            "scenario",
            "reduction",
        ),
        png_substrings=("scenario", "reduction"),
        exact_names=("reduction_3dm.csv", "failures.csv"),
    ),
}


def _is_result_file(path: Path) -> bool:
    """True iff ``path`` is a result file (CSV/PNG) and not a Manifest sidecar."""
    name = path.name
    if name.endswith(MANIFEST_SUFFIX):
        return False
    return path.suffix.lower() in RESULT_EXTENSIONS


def _list_result_files(results_dir: Path) -> list[Path]:
    """Every CSV/PNG result file directly in ``results_dir``, sorted by name.

    Manifest sidecars and the ``index.json`` file itself are excluded. Sorting
    keeps the index and the completeness report deterministic (Req 16.5 spirit).
    """
    out: list[Path] = []
    for entry in sorted(results_dir.iterdir(), key=lambda p: p.name):
        if entry.is_file() and _is_result_file(entry):
            out.append(entry)
    return out


def _section_for(file_name: str, rule: _SectionRule) -> bool:
    """Whether ``file_name`` matches a section's rule (case-insensitive)."""
    lname = file_name.lower()
    stem = lname.rsplit(".", 1)[0]
    if lname in rule.exact_names:
        return True
    if lname.endswith(".csv"):
        return any(stem.startswith(prefix) for prefix in rule.csv_prefixes)
    if lname.endswith(".png"):
        return any(sub in lname for sub in rule.png_substrings)
    return False


def build_index(results_dir: str | os.PathLike[str]) -> dict[str, dict[str, list[str]]]:
    """Build the section -> ``{"csv": [...], "png": [...]}`` map (Req 16.4).

    Scans ``results_dir`` for existing CSV/PNG files and assigns each to every
    section whose rule it matches, keyed by the paper Results section id
    (``"5.1"`` ... ``"5.8"``). File names are stored relative to ``results_dir``
    (just the base name, since results are flat) so the index is portable, and
    every listed file exists at build time by construction. Each section is
    always present even when it has no files, so the shape is stable for the
    paper writer and the completeness check.
    """
    results_dir = Path(results_dir)
    files = _list_result_files(results_dir)

    index: dict[str, dict[str, list[str]]] = {
        section: {"csv": [], "png": []} for section in SECTION_RULES
    }
    for path in files:
        suffix = path.suffix.lower()
        bucket = "csv" if suffix == ".csv" else "png"
        for section, rule in SECTION_RULES.items():
            if _section_for(path.name, rule):
                index[section][bucket].append(path.name)
    # Deduplicate and sort each list for determinism (a file may legitimately
    # match more than one prefix within a section's rule).
    for section in index:
        for bucket in ("csv", "png"):
            index[section][bucket] = sorted(set(index[section][bucket]))
    return index


def write_index(
    results_dir: str | os.PathLike[str],
    *,
    index: Mapping[str, Mapping[str, list[str]]] | None = None,
) -> Path:
    """Write ``results/index.json`` and return its path (Req 16.4).

    When ``index`` is omitted it is built from the files currently in
    ``results_dir`` via :func:`build_index`. The JSON is written with sorted
    keys and a trailing newline, matching the Manifest writer's style, so two
    runs over the same files produce byte-identical index files. The index file
    is written *in* the Results_Directory but is itself excluded from the
    result-file scan (it is neither a CSV nor a PNG), so it never needs a
    Manifest.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(index) if index is not None else build_index(results_dir)
    out_path = results_dir / INDEX_FILENAME
    text = json.dumps(payload, indent=2, sort_keys=True)
    out_path.write_text(text + "\n", encoding="utf-8")
    return out_path


@dataclass(frozen=True)
class CompletenessResult:
    """Structured result of the Req 16.8 completeness check.

    ``ok`` is true iff both invariants hold. ``missing_manifests`` names every
    result file (CSV/PNG) in the Results_Directory that has no matching
    Manifest. ``missing_indexed`` names every path referenced in ``index.json``
    that does not exist. ``index_error`` is set when ``index.json`` is missing
    or unreadable (which also makes ``ok`` false). All file lists are base names
    relative to the Results_Directory and are sorted. ``run_all`` (task 25.4)
    uses ``ok`` to decide the exit code and the lists to name each offending
    file (Req 16.8).
    """

    ok: bool
    missing_manifests: list[str] = field(default_factory=list)
    missing_indexed: list[str] = field(default_factory=list)
    index_error: str | None = None

    def report(self) -> str:
        """A human-readable, file-naming summary for ``run_all`` to print."""
        if self.ok:
            return "Completeness check passed: every result file has a Manifest and every indexed path exists."
        lines: list[str] = ["Completeness check FAILED:"]
        if self.index_error is not None:
            lines.append(f"  - index.json error: {self.index_error}")
        if self.missing_manifests:
            lines.append("  - result files missing a Manifest:")
            lines.extend(f"      {name}" for name in self.missing_manifests)
        if self.missing_indexed:
            lines.append("  - indexed paths that do not exist:")
            lines.extend(f"      {name}" for name in self.missing_indexed)
        return "\n".join(lines)


def _iter_indexed_paths(index: Mapping[str, Mapping[str, list[str]]]) -> Iterable[str]:
    """Yield every file path referenced anywhere in a parsed index mapping."""
    for section in index.values():
        if not isinstance(section, Mapping):
            continue
        for bucket in ("csv", "png"):
            for name in section.get(bucket, []) or []:
                yield str(name)


def completeness_check(
    results_dir: str | os.PathLike[str],
) -> CompletenessResult:
    """Run the Req 16.8 completeness check over ``results_dir``.

    Verifies (a) every CSV/PNG result file has a matching Manifest (via
    :func:`manifest_path_for`) and (b) every path named in ``index.json`` exists
    in the Results_Directory. Returns a :class:`CompletenessResult`; it never
    raises for a *content* failure (missing Manifest / missing indexed path) so
    the caller can report every offending file at once. A missing or malformed
    ``index.json`` is reported via ``index_error`` and also fails the check.
    """
    results_dir = Path(results_dir)

    # (a) every result file has a matching Manifest.
    missing_manifests: list[str] = []
    for path in _list_result_files(results_dir):
        manifest = manifest_path_for(path)
        if not manifest.exists():
            missing_manifests.append(path.name)

    # (b) every path named in index.json exists.
    missing_indexed: list[str] = []
    index_error: str | None = None
    index_path = results_dir / INDEX_FILENAME
    if not index_path.exists():
        index_error = f"{INDEX_FILENAME} not found in {results_dir}"
    else:
        try:
            parsed = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            index_error = f"could not read {INDEX_FILENAME}: {exc}"
            parsed = None
        if isinstance(parsed, Mapping):
            seen: set[str] = set()
            for name in _iter_indexed_paths(parsed):
                if name in seen:
                    continue
                seen.add(name)
                if not (results_dir / name).exists():
                    missing_indexed.append(name)
        elif index_error is None:
            index_error = f"{INDEX_FILENAME} is not a JSON object"

    missing_manifests.sort()
    missing_indexed.sort()
    ok = (
        not missing_manifests
        and not missing_indexed
        and index_error is None
    )
    return CompletenessResult(
        ok=ok,
        missing_manifests=missing_manifests,
        missing_indexed=missing_indexed,
        index_error=index_error,
    )
