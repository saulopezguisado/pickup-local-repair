"""Top-level experiment driver for the PitchUp research harness (task 25.4).

``python -m evaluation.run_all [--only ITEM ...]`` is the single command that
reproduces every number in the paper. It wires the Stage 6 components together
behind a *fixed startup sequence that cannot be bypassed* (Req 18.7, 19.3): the
version gate and the Stage 0-5 test gate run first and can only be passed, never
skipped. There is deliberately no ``--skip-tests`` / ``--force`` flag.

Startup sequence (design "Experiment_Runner", Req 18.7, 19.3, 13.13)
--------------------------------------------------------------------
1. **Version gate (Req 18.7).** Compare the installed version of every pinned
   package (and the running Python ``major.minor.patch``) against ``requirements.txt``
   using the *same* pin-parsing + comparison mechanism the test ``conftest`` uses
   (Req 18.2-18.6). On any mismatch/missing package/wrong Python, print the
   problems and exit non-zero **before writing anything** to the Results_Directory.
2. **Test gate (Req 19.3).** Run the Stage 0-5 test suite via ``pytest.main`` with
   the ``solver`` Hypothesis profile active (so the B5 property tests run at >= 20
   examples). The gate passes only with *zero* failed, errored, or skipped tests
   (the ``conftest`` skip->fail hook makes a skip a failure). On any failure the
   failing test ids are printed and the process exits non-zero, again before any
   experiment runs or any file is written. No command-line option bypasses this.
3. **``--only`` validation (Req 13.10, 13.13).** Every requested item is validated
   against the known experiment/scenario/study set *before any write*; an unknown
   item prints an error naming it and exits non-zero having written nothing.

Then, in order (design step 4-6): **runner** (all items, or the ``--only`` subset)
-> **stats** (over the raw CSVs just written) -> **figures** (every figure whose
source CSVs this run produced, Req 16.9) -> ``index.write_index``
-> ``index.completeness_check``. A :class:`~evaluation.runner.ConstraintViolationAbort`
from the runner stops the run with the files written so far plus the failures CSV
and exits non-zero (Req 19.4).

Exit code (Req 13.9, 16.8)
--------------------------
Exit ``0`` only when **all** of: the version gate passed, the test gate passed,
no ``--only`` error, the completeness check is ``ok``, **and** the failures CSV
gained no rows during the run. Exit ``10`` when the worker stop rule fired (decision
D38: 20 Replications in a row were excluded). Any other outcome exits non-zero.

Testability seam (task 25.5)
----------------------------
:func:`main` takes ``argv`` plus keyword seams -- ``results_dir`` (default the real
``evaluation/results/``), ``configs_dir``, ``stats_config_path``, ``per_run_timeout_s``,
``run_gates`` (the integration test points these at a temp dir, a tiny 3-seed
config set, and turns the full gates off so it can exercise the runner/stats/
figures/index path cheaply; the full gate path is covered by task 25.5/26.1).

macOS spawn caveat
------------------
The runner executes each Replication in a ``ProcessPoolExecutor`` whose workers
are *spawned* on macOS, so this module must be importable without side effects
and is only run via ``python -m evaluation.run_all`` under the ``if __name__ ==
"__main__"`` guard at the bottom.

This module lives in ``evaluation/`` and uses only the standard library plus the
sibling evaluation modules (runner, stats, figures, index, manifest). It does not
import ``engine`` directly.
"""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import pandas as pd

from evaluation import figures, index
from evaluation import runner as runner_mod
from evaluation.runner import ConstraintViolationAbort, FailureLog, WorkerFailureStop
from evaluation.stats import (
    CSV_COLUMNS,
    StatsConfig,
    compare_unadjusted,
    holm_comparisons,
    rows_to_dataframe,
)
from evaluation.manifest import write_manifest

__all__ = [
    "KNOWN_ITEMS",
    "EXPERIMENT_ITEMS",
    "SCENARIO_ITEMS",
    "STUDY_ITEMS",
    "UnknownItemError",
    "VersionGateError",
    "TestGateError",
    "validate_only",
    "run_version_gate",
    "run_test_gate",
    "build_present_figures",
    "main",
]

# Project root = parent of the evaluation/ package directory.
_PACKAGE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _PACKAGE_DIR.parent

#: Default Results_Directory for the real run (design: ``evaluation/results/``).
DEFAULT_RESULTS_DIR = _PACKAGE_DIR / "results"
#: Default config directory (the versioned production configs, task 23.2).
DEFAULT_CONFIGS_DIR = _PACKAGE_DIR / "configs"
#: Default pinned dependency file (same one the test conftest reads, Req 18.1).
DEFAULT_REQUIREMENTS = _PROJECT_ROOT / "requirements.txt"
#: Default stats config (``stats.toml``) resolved relative to the configs dir.
DEFAULT_STATS_FILENAME = "stats.toml"

#: The Stage 0-5 test directories run by the startup test gate (Req 19.3).
STAGE_TEST_DIRS: tuple[str, ...] = (
    "tests/stage0",
    "tests/stage1",
    "tests/stage2",
    "tests/stage3",
    "tests/stage4",
    "tests/stage5",
)

# The default per-Replication time limit (seconds). Scalability has its own limit
# from its config; the other entry points take this timeout.
DEFAULT_PER_RUN_TIMEOUT_S = 300.0


# ===========================================================================
# Known items and their config-file / runner-entry wiring (Req 13.10)
# ===========================================================================
#: The experiment items: E1-E7, the E3 sub-runs (E3L, E3K, E3C), the tau sweep
#: (TAU), and the real-geography checks (REALGEO for the E3 settings, REALGEO_E1
#: for the E1 settings). Each is a standard experiment config run by
#: ``runner.run_experiment``. The V3.12 phase 5 runs are listed here (CTO
#: decision 2026-11-16) so a full run includes them.
EXPERIMENT_ITEMS: dict[str, str] = {
    "E1": "e1_baseline_comparison.toml",
    "E2": "e2_player_density.toml",
    "E3": "e3_cancellation.toml",
    "E4": "e4_search_radius.toml",
    "E5": "e5_temporal_availability.toml",
    "E6": "e6_exact_comparison.toml",
    "E7": "e7_ablation.toml",
    "E3L": "arrival_sensitivity.toml",
    "E3K": "e3k_near_kickoff.toml",
    "E3C": "e3c_correlated.toml",
    "TAU": "tau.toml",
    "REALGEO": "realgeo_check.toml",
    "REALGEO_E1": "realgeo_check_e1.toml",
}

#: The scenario items A-H, all read from the single ``scenarios.toml`` file and
#: selected by name via ``run_scenarios(only={name})`` (Req 13.8).
SCENARIO_ITEMS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")

#: The Requirement 14 / 17 study items and their config files. The beta study is
#: retired (design D26, task V3.A10): it is not listed here, so ``--only beta`` is
#: an unknown item. ``configs/beta.toml`` is kept as a record and cannot run.
STUDY_ITEMS: dict[str, str] = {
    "alpha": "alpha.toml",
    "gamma": "gamma.toml",
    "scalability": "scalability.toml",
    "reduction": "reduction.toml",
}

#: The complete, canonical set of valid ``--only`` items (Req 13.10, 13.13).
KNOWN_ITEMS: tuple[str, ...] = (
    tuple(EXPERIMENT_ITEMS)
    + SCENARIO_ITEMS
    + tuple(STUDY_ITEMS)
)


class UnknownItemError(ValueError):
    """Raised when a ``--only`` item is not one of :data:`KNOWN_ITEMS` (Req 13.13)."""


class VersionGateError(RuntimeError):
    """Raised when the startup version gate finds a mismatch (Req 18.7)."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__(
            "version gate failed:\n  - " + "\n  - ".join(self.problems)
        )


class TestGateError(RuntimeError):
    """Raised when the Stage 0-5 test gate is not clean (Req 19.3)."""

    def __init__(self, return_code: int, failing_ids: Sequence[str]) -> None:
        self.return_code = int(return_code)
        self.failing_ids = list(failing_ids)
        super().__init__(
            f"test gate failed (pytest rc={return_code}); "
            f"{len(self.failing_ids)} non-passing test id(s)"
        )


# ===========================================================================
# --only validation (Req 13.10, 13.13) -- runs BEFORE any write
# ===========================================================================
def _canonical_item(item: str) -> Optional[str]:
    """Return the canonical form of ``item`` if known, else ``None``.

    Experiment ids (``E1``..``E7``) and scenario ids (``A``..``H``) are matched
    case-insensitively and returned upper-cased; study names (``alpha``, ...)
    are matched case-insensitively and returned lower-cased. Anything else is
    unknown.
    """
    up = item.strip().upper()
    low = item.strip().lower()
    if up in EXPERIMENT_ITEMS:
        return up
    if up in SCENARIO_ITEMS:
        return up
    if low in STUDY_ITEMS:
        return low
    return None


def validate_only(only: Optional[Iterable[str]]) -> Optional[list[str]]:
    """Validate the ``--only`` items and return the canonical list (Req 13.13).

    ``None`` (no subset) returns ``None`` -- run everything. Otherwise every item
    is canonicalised against :data:`KNOWN_ITEMS`; the first unknown item raises
    :class:`UnknownItemError` naming it and listing the valid items, so the
    caller can exit non-zero *before writing anything* (Req 13.13). Duplicates
    are collapsed while preserving first-seen order.
    """
    if only is None:
        return None
    canonical: list[str] = []
    seen: set[str] = set()
    for raw in only:
        item = _canonical_item(raw)
        if item is None:
            raise UnknownItemError(
                f"unknown --only item {raw!r}; valid items are: "
                + ", ".join(KNOWN_ITEMS)
            )
        if item not in seen:
            seen.add(item)
            canonical.append(item)
    return canonical


# ===========================================================================
# Version gate (Req 18.7) -- reuses the conftest pin mechanism
# ===========================================================================
# A pip-style exact pin ``name==version`` and the ``# python_version == X.Y.Z``
# comment line, identical in form to tests/conftest.py so the Runner's version
# gate and the test suite's gate agree (design: "the version check in Req 18.2").
_PIN_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*([^\s#]+)\s*$")
_PYTHON_PIN_RE = re.compile(
    r"^\s*#\s*python_version\s*==\s*([0-9]+\.[0-9]+\.[0-9]+)\s*$"
)


def _normalize(name: str) -> str:
    """PEP 503 distribution-name normalisation (lowercase, collapse -_. to -)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_pins(path: Path) -> tuple[dict[str, str], Optional[str]]:
    """Parse ``requirements.txt`` into ``({name: version}, python_pin)``.

    Mirrors ``tests/conftest._parse_dependency_file`` so the Runner reads the
    pins exactly as the test gate does.
    """
    if not path.is_file():
        raise VersionGateError([f"pinned dependency file not found: {path}"])
    packages: dict[str, str] = {}
    python_pin: Optional[str] = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        pym = _PYTHON_PIN_RE.match(raw_line)
        if pym is not None:
            python_pin = pym.group(1)
            continue
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _PIN_RE.match(raw_line)
        if m is None:
            raise VersionGateError(
                [f"dependency file entry is not an exact pin: {raw_line!r}"]
            )
        packages[m.group(1)] = m.group(2)
    return packages, python_pin


def _version_problems(
    packages: dict[str, str], python_pin: Optional[str]
) -> list[str]:
    """Compare installed vs pinned versions; return the list of problem lines.

    An empty list means the environment matches the pins exactly (Req 18.2
    mismatch, 18.5 missing, 18.6 Python version).
    """
    problems: list[str] = []
    running_python = "{0.major}.{0.minor}.{0.micro}".format(sys.version_info)
    if python_pin is None:
        problems.append(
            "Python version pin ('# python_version == X.Y.Z') is missing from "
            "the dependency file; cannot verify the interpreter version."
        )
    elif running_python != python_pin:
        problems.append(
            f"Python version mismatch: pinned {python_pin}, running {running_python}."
        )
    for name, pinned in sorted(packages.items(), key=lambda kv: kv[0].lower()):
        try:
            installed = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            problems.append(f"Missing package: {name} (pinned {pinned}).")
            continue
        if _normalize(installed) != _normalize(pinned) and installed != pinned:
            problems.append(
                f"Version mismatch: {name} pinned {pinned}, installed {installed}."
            )
    return problems


def run_version_gate(requirements_path: str | Path = DEFAULT_REQUIREMENTS) -> None:
    """Run the Req 18.7 version gate; raise :class:`VersionGateError` on any problem.

    Called first in :func:`main`, before any file is written to the
    Results_Directory, so a mismatch aborts the run with nothing on disk.
    """
    packages, python_pin = _parse_pins(Path(requirements_path))
    problems = _version_problems(packages, python_pin)
    if problems:
        raise VersionGateError(problems)


# ===========================================================================
# Test gate (Req 19.3) -- Stage 0-5 via pytest.main, zero failed/errored/skipped
# ===========================================================================
class _FailCollector:
    """A pytest plugin that records the ids of non-passing tests (Req 19.3).

    ``conftest`` already turns a *skipped* test into a *failed* one for gate
    runs, so collecting failed/errored reports captures skips too; we still note
    the raw outcome so the printed id list is informative. Collection errors
    (``pytest_collectreport`` with ``failed``) are recorded as well so an import
    error in a Stage test is reported as a failing id rather than silently
    passing the gate.
    """

    def __init__(self) -> None:
        self.failing_ids: list[str] = []

    # Per-test call/ setup/ teardown reports.
    def pytest_runtest_logreport(self, report) -> None:  # noqa: ANN001
        if report.failed or report.outcome == "failed":
            self.failing_ids.append(f"{report.nodeid} [{report.when}:{report.outcome}]")

    # Collection-time failures (e.g. an import error in a test module).
    def pytest_collectreport(self, report) -> None:  # noqa: ANN001
        if report.failed:
            self.failing_ids.append(f"{report.nodeid} [collect:error]")


def run_test_gate(
    stage_dirs: Sequence[str] = STAGE_TEST_DIRS,
    *,
    rootdir: str | Path = _PROJECT_ROOT,
) -> None:
    """Run the Stage 0-5 test suite and raise :class:`TestGateError` unless clean.

    Sets ``HYPOTHESIS_PROFILE=solver`` before invoking ``pytest.main`` so the
    Exact-Solver property tests run at >= 20 examples (Req 19.2). The gate passes
    only when ``pytest.main`` returns exit code 0 **and** the collector recorded
    no non-passing test ids (zero failed/errored/skipped -- the conftest hook
    turns a skip into a failure). On any failure the failing ids are available on
    the raised error for the caller to print (Req 19.3).

    ``pytest`` is imported lazily so merely importing this module (which the
    spawned ProcessPoolExecutor workers do on macOS) does not pull in pytest.
    """
    import pytest  # lazy: keep module import side-effect free for spawned workers

    # Req 19.2 / task 25.4: run the solver Hypothesis profile so B5-based
    # property tests execute at >= 20 examples during the gate.
    os.environ["HYPOTHESIS_PROFILE"] = "solver"

    collector = _FailCollector()
    args = [str(Path(rootdir) / d) for d in stage_dirs]
    # -p no:cacheprovider keeps the gate run from writing a .pytest_cache into
    # the project; -q keeps the printed summary compact.
    args += ["-q", "-p", "no:cacheprovider"]
    return_code = pytest.main(args, plugins=[collector])

    if return_code != 0 or collector.failing_ids:
        raise TestGateError(return_code, collector.failing_ids)


# ===========================================================================
# Stats step (design step 6): run the Stats_Module over the raw CSVs written
# ===========================================================================
# The metric columns the Stats_Module compares across Methods, by run family.
# These are the metrics Req 15 reports on; each is a column in the raw CSV with
# a matching ``<name>_undefined`` flag that marks a per-seed value NaN.
_STATIC_STATS_METRICS: tuple[str, ...] = (
    "formation_rate",
    "fill_rate",
    "min_roster_margin",
    "mean_distance_mi",
    "mean_temporal",
    "formation_gap",
    "quality_gap",
)
_DYNAMIC_STATS_METRICS: tuple[str, ...] = (
    "recovery_rate",
    "recovery_time_mean_min",
    "post_cancel_formation_rate",
    "churn_total",
    "reassignments_total",
)


def _load_stats_config(stats_config_path: str | Path) -> StatsConfig:
    """Build a :class:`StatsConfig` from ``stats.toml`` (task 23.2)."""
    path = Path(stats_config_path)
    with path.open("rb") as fh:
        doc = tomllib.load(fh)
    s = doc.get("stats", {})
    return StatsConfig(
        decimals=int(s.get("decimals", 6)),
        zero_method=str(s.get("zero_method", "wilcox")),
        n_resamples=int(s.get("n_resamples", 9_999)),
        ci_method=str(s.get("ci_method", "BCa")),
        rng_seed=int(s.get("rng_seed", 0)),
        n_permutations=int(s.get("n_permutations", 9_999)),
        perm_seed=int(s.get("perm_seed", 0)),
    )


def _melt_raw_long(df: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    """Reshape a wide raw-results frame into the long format ``compare`` expects.

    The runner's raw CSV is *wide* (one column per metric). The Stats_Module's
    :func:`evaluation.stats.compare` wants one row per
    ``(configuration, metric, method, seed)`` with a single ``value`` column, and
    treats an undefined value as NaN so the Req 15.10 NaN-seed drop fires. For
    each requested metric present in the frame, this emits those long rows,
    setting ``value`` to NaN wherever the metric's ``<name>_undefined`` flag is
    true. Metrics absent from the frame (e.g. dynamic metrics on a static CSV)
    are skipped.
    """
    present = [m for m in metrics if m in df.columns]
    out_frames: list[pd.DataFrame] = []
    for metric in present:
        value = pd.to_numeric(df[metric], errors="coerce")
        flag_col = f"{metric}_undefined"
        if flag_col in df.columns:
            undefined = df[flag_col].astype(str).str.lower().isin(("true", "1", "1.0"))
            value = value.mask(undefined)
        chunk = pd.DataFrame(
            {
                "configuration": df["config_id"].astype(str),
                "method": df["method"].astype(str),
                "seed": pd.to_numeric(df["seed"], errors="coerce"),
                "metric": metric,
                "value": value,
            }
        )
        out_frames.append(chunk)
    if not out_frames:
        return pd.DataFrame(
            columns=["configuration", "method", "seed", "metric", "value"]
        )
    return pd.concat(out_frames, ignore_index=True)


def _stats_metrics_for(raw_df: pd.DataFrame, raw_name: str) -> tuple[str, ...]:
    """Pick the stats metric set matching a raw CSV's shape.

    A CSV that carries any *defined* dynamic metric is a dynamic experiment and
    is compared on the dynamic metrics; otherwise the static metric set is used.
    Only the scalability raw CSV (``scalability_raw.csv``) adds ``runtime_total_s``
    (protocol F12).
    """
    for metric in _DYNAMIC_STATS_METRICS:
        flag = f"{metric}_undefined"
        if flag in raw_df.columns:
            # Defined iff the flag is not uniformly true.
            flags = raw_df[flag].astype(str).str.lower()
            if not flags.isin(("true", "1", "1.0")).all():
                return _DYNAMIC_STATS_METRICS
    if raw_name.startswith("scalability"):
        return _STATIC_STATS_METRICS + ("runtime_total_s",)
    return _STATIC_STATS_METRICS


def run_stats_over_raw_csvs(
    results_dir: Path,
    raw_csv_paths: Sequence[Path],
    stats_cfg: StatsConfig,
    *,
    stats_config_path: Path,
) -> list[Path]:
    """Run the Stats_Module over the raw CSVs the runner just wrote (design step 6).

    For each ``<exp>_raw.csv`` this reshapes the wide rows to long form, and for
    every ``(configuration, metric)`` with at least two Methods present it calls
    :func:`evaluation.stats.compare_unadjusted`. Holm is then applied once per
    ``metric`` family across the experiment's configurations
    (:func:`evaluation.stats.holm_comparisons`, protocol section 4c).
    All rows for one experiment are written to ``<exp>_stats.csv`` beside the raw
    CSV, with a Manifest citing the raw CSV and the stats config (Req 16.2). The
    stats params are recorded in the Manifest ``stats`` block. Returns the stats
    CSV paths written (one per raw CSV that produced any comparison).
    """
    written: list[Path] = []
    stats_block = {
        "decimals": stats_cfg.decimals,
        "zero_method": stats_cfg.zero_method,
        "n_resamples": stats_cfg.n_resamples,
        "ci_method": stats_cfg.ci_method,
        "rng_seed": stats_cfg.rng_seed,
        "n_permutations": stats_cfg.n_permutations,
        "perm_seed": stats_cfg.perm_seed,
    }
    for raw_path in raw_csv_paths:
        if not raw_path.name.endswith("_raw.csv"):
            continue
        raw_df = pd.read_csv(raw_path)
        if raw_df.empty or "config_id" not in raw_df.columns:
            continue
        metrics = _stats_metrics_for(raw_df, raw_path.name)
        long_df = _melt_raw_long(raw_df, metrics)
        if long_df.empty:
            continue

        parts = []
        for cfg in sorted(long_df["configuration"].unique()):
            cfg_rows = long_df[long_df["configuration"] == cfg]
            for metric in metrics:
                metric_rows = cfg_rows[cfg_rows["metric"] == metric]
                methods = sorted(metric_rows["method"].unique())
                if len(methods) < 2:
                    # Friedman/Wilcoxon need >= 2 Methods; a single-method metric
                    # (e.g. the alpha sweep's lone Proposed) has nothing to compare.
                    continue
                parts.append(compare_unadjusted(long_df, cfg, metric, methods, stats_cfg))

        # Holm runs once per (experiment, metric) family, across this raw CSV's
        # configurations (protocol section 4c). holm_comparisons pools by metric.
        rows = [row for part_rows in holm_comparisons(parts) for row in part_rows]

        if not rows:
            continue
        base = raw_path.name[: -len("_raw.csv")]
        stats_path = results_dir / f"{base}_stats.csv"
        rows_to_dataframe(rows).to_csv(stats_path, index=False)
        write_manifest(
            stats_path,
            sources=[str(raw_path), str(stats_config_path)],
            stats=stats_block,
        )
        written.append(stats_path)
    return written


# ===========================================================================
# Figures step (design step 6): build the figures whose sources exist
# ===========================================================================
def build_present_figures(results_dir: Path) -> list[Path]:
    """Build every :data:`figures.FIGURE_SPECS` figure whose source CSVs exist.

    The real full run produces every experiment's CSVs, so every figure's
    sources are present and all figures build. A ``--only`` subset omits whole
    experiments, leaving some figure sources absent; Req 16.9's rule ("name the
    missing source and do not write the figure") means such a figure is *skipped*
    for a subset run, not a hard failure. A figure whose sources are all present
    but that still raises while rendering is a genuine failure and the exception
    propagates (``main`` turns it into exit code 6).

    Returns the PNG paths written, in :data:`figures.FIGURE_SPECS` order.
    """
    results_dir = Path(results_dir)
    written: list[Path] = []
    for spec in figures.FIGURE_SPECS:
        if all((results_dir / name).is_file() for name in spec.sources):
            written.append(figures.build_figure(spec, results_dir))
    return written


# ===========================================================================
# The runner stage (design step 4-5): run every item (or the --only subset)
# ===========================================================================
@dataclass(frozen=True)
class _RunPlan:
    """One unit of work for the runner stage: a label and the call that runs it."""

    item: str
    call: Callable[[], list[Path]]


def _build_run_plans(
    items: Optional[Sequence[str]],
    *,
    configs_dir: Path,
    results_dir: Path,
    failures: FailureLog,
    per_run_timeout_s: float,
) -> list[_RunPlan]:
    """Map the requested items (or all) to their runner entry-point calls.

    Each experiment E1-E7 -> :func:`runner.run_experiment`; each scenario A-H ->
    :func:`runner.run_scenarios` restricted to that one scenario; the studies ->
    their dedicated entry points. The shared ``failures`` log is threaded through
    every call so one failures CSV covers the whole run (Req 16.6), and the exit
    code can be decided from its final row count (Req 13.9).
    """
    selected = list(items) if items is not None else list(KNOWN_ITEMS)
    plans: list[_RunPlan] = []

    def cfg(name: str) -> Path:
        return configs_dir / name

    for item in selected:
        if item in EXPERIMENT_ITEMS:
            path = cfg(EXPERIMENT_ITEMS[item])
            plans.append(
                _RunPlan(
                    item,
                    lambda p=path: runner_mod.run_experiment(
                        p, results_dir, failures=failures,
                        per_run_timeout_s=per_run_timeout_s,
                    ),
                )
            )
        elif item in SCENARIO_ITEMS:
            path = cfg("scenarios.toml")
            plans.append(
                _RunPlan(
                    item,
                    lambda p=path, name=item: runner_mod.run_scenarios(
                        p, results_dir, failures=failures,
                        per_run_timeout_s=per_run_timeout_s, only={name},
                    ),
                )
            )
        elif item == "alpha":
            path = cfg(STUDY_ITEMS["alpha"])
            plans.append(
                _RunPlan(item, lambda p=path: runner_mod.run_alpha_sweep(
                    p, results_dir, failures=failures,
                    per_run_timeout_s=per_run_timeout_s))
            )
        elif item == "gamma":
            path = cfg(STUDY_ITEMS["gamma"])
            plans.append(
                _RunPlan(item, lambda p=path: runner_mod.run_gamma_sweep(
                    p, results_dir, failures=failures,
                    per_run_timeout_s=per_run_timeout_s))
            )
        elif item == "scalability":
            path = cfg(STUDY_ITEMS["scalability"])
            # Scalability uses its own per-run limit from the config; passing
            # None lets run_scalability read [limits].per_run_time_limit_s.
            plans.append(
                _RunPlan(item, lambda p=path: runner_mod.run_scalability(
                    p, results_dir, failures=failures))
            )
        elif item == "reduction":
            path = cfg(STUDY_ITEMS["reduction"])
            plans.append(
                _RunPlan(item, lambda p=path: runner_mod.run_reduction_check(
                    p, results_dir, failures=failures,
                    per_run_timeout_s=per_run_timeout_s))
            )
        else:  # pragma: no cover - validate_only already rejected unknowns
            raise UnknownItemError(item)
    return plans


# ===========================================================================
# Dirty-tree refusal (V3.A12, Req 20.12)
# ===========================================================================
#: Exit code when a protected Results_Directory refuses writes on a dirty git tree.
EXIT_DIRTY_TREE = 9

#: Results_Directories the dirty-tree refusal protects, relative to the repo root.
PROTECTED_RESULTS_SUBDIRS: tuple[str, ...] = (
    "evaluation/results",
    "evaluation/results_v3_pilot",
)


def _git_status_porcelain(repo_root: Path) -> str:
    """Return the output of ``git status --porcelain`` run in ``repo_root``.

    This is the git seam: a test points ``repo_root`` at a temporary repository.
    Raises ``OSError`` or ``CalledProcessError`` when git cannot report status.
    Untracked files count, because the default ``--porcelain`` lists them as ``??``.
    """
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _dirty_tree_refusal(results_dir: Path, repo_root: Path) -> Optional[str]:
    """Return a one-line refusal message, or ``None`` when the write may proceed.

    Only the protected Results_Directories are checked, so any other directory (for
    example a temp directory in a test) is never refused. If git cannot report the
    status, the write is refused, because the state of the tree is unknown.
    """
    resolved = results_dir.resolve()
    protected = {(repo_root / sub).resolve() for sub in PROTECTED_RESULTS_SUBDIRS}
    if resolved not in protected:
        return None
    try:
        porcelain = _git_status_porcelain(repo_root)
    except (OSError, subprocess.CalledProcessError) as exc:
        return (
            f"Refusing to write to the Results_Directory {results_dir}: could not run "
            f"git status --porcelain in {repo_root} ({exc}). Nothing was written."
        )
    if porcelain.strip():
        return (
            f"Refusing to write to the Results_Directory {results_dir}: git status "
            f"--porcelain reports changes in {repo_root}. Commit or stash them, then "
            "rerun. Nothing was written."
        )
    return None


# ===========================================================================
# main
# ===========================================================================
def main(
    argv: Optional[Sequence[str]] = None,
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    configs_dir: str | Path = DEFAULT_CONFIGS_DIR,
    requirements_path: str | Path = DEFAULT_REQUIREMENTS,
    stats_config_path: Optional[str | Path] = None,
    per_run_timeout_s: float = DEFAULT_PER_RUN_TIMEOUT_S,
    run_gates: bool = True,
    stage_test_dirs: Sequence[str] = STAGE_TEST_DIRS,
    repo_root: str | Path = _PROJECT_ROOT,
) -> int:
    """Entry point for ``python -m evaluation.run_all``; returns the process exit code.

    The keyword arguments are the testability seam (task 25.5): the real run uses
    the defaults (``evaluation/results/``, the production configs, the full
    gates); the integration test points ``results_dir`` at a temp dir, ``configs_dir``
    at a tiny 3-seed config set, and sets ``run_gates=False`` to skip the
    expensive full gate run while still exercising validation-before-write and the
    runner -> stats -> figures -> index -> completeness path. ``run_gates`` is NOT a
    user-facing CLI flag -- there is no command-line bypass for the gates (Req
    18.7, 19.3).

    Exit code (Req 13.9, 16.8): ``0`` only when the version gate passed, the test
    gate passed, ``--only`` validated, the completeness check is ``ok``, and the
    failures CSV gained no rows; non-zero otherwise.
    """
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.run_all",
        description=(
            "Run the PitchUp experiments end to end behind a fixed, "
            "non-bypassable version + test gate."
        ),
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="ITEM",
        default=None,
        help=(
            "Run only the named experiment(s)/scenario(s)/study(ies). "
            "Valid items: " + ", ".join(KNOWN_ITEMS) + "."
        ),
    )
    ns = parser.parse_args(list(argv) if argv is not None else None)

    results_dir = Path(results_dir)
    configs_dir = Path(configs_dir)
    if stats_config_path is None:
        stats_config_path = configs_dir / DEFAULT_STATS_FILENAME
    stats_config_path = Path(stats_config_path)

    # --- 1. Version gate (Req 18.7): before ANY write. -------------------- #
    if run_gates:
        try:
            run_version_gate(requirements_path)
        except VersionGateError as exc:
            print("Version gate FAILED (Req 18.7):", file=sys.stderr)
            for problem in exc.problems:
                print(f"  - {problem}", file=sys.stderr)
            print(
                "No files were written to the Results_Directory.", file=sys.stderr
            )
            return 2

    # --- 2. Test gate (Req 19.3): Stage 0-5, zero failed/errored/skipped. - #
    if run_gates:
        try:
            run_test_gate(stage_test_dirs)
        except TestGateError as exc:
            print(
                f"Test gate FAILED (Req 19.3): pytest exit code {exc.return_code}.",
                file=sys.stderr,
            )
            if exc.failing_ids:
                print("Non-passing tests:", file=sys.stderr)
                for tid in exc.failing_ids:
                    print(f"  - {tid}", file=sys.stderr)
            print(
                "No experiment was run and no result file was written.",
                file=sys.stderr,
            )
            return 3

    # --- 3. --only validation (Req 13.13): before ANY write. -------------- #
    try:
        items = validate_only(ns.only)
    except UnknownItemError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print("No files were written to the Results_Directory.", file=sys.stderr)
        return 4

    # --- 3b. Dirty-tree refusal (V3.A12, Req 20.12): before ANY write. ---- #
    refusal = _dirty_tree_refusal(results_dir, Path(repo_root))
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return EXIT_DIRTY_TREE

    # Only now may we touch the Results_Directory.
    results_dir.mkdir(parents=True, exist_ok=True)
    stats_cfg = _load_stats_config(stats_config_path)
    failures = FailureLog()

    # --- 4-5. Runner stage (per item; may abort on a violation, Req 19.4). - #
    plans = _build_run_plans(
        items,
        configs_dir=configs_dir,
        results_dir=results_dir,
        failures=failures,
        per_run_timeout_s=per_run_timeout_s,
    )
    raw_csv_paths: list[Path] = []
    aborted = False
    worker_stopped = False
    try:
        for plan in plans:
            produced = plan.call()
            raw_csv_paths.extend(
                p for p in produced if p.name.endswith("_raw.csv")
            )
    except ConstraintViolationAbort as exc:
        # The runner already wrote the constraint_violation failures row and
        # flushed the failures CSV; files written so far keep their Manifests
        # (Req 19.4). Stop the run and exit non-zero.
        print(
            "ABORTED: constraint violation in a must-be-feasible method "
            f"({exc.method} in {exc.experiment}/{exc.config_id}, seed {exc.seed}): "
            f"{exc.violations}",
            file=sys.stderr,
        )
        aborted = True
    except WorkerFailureStop as exc:
        # The runner already wrote the failures rows and flushed the failures CSV
        # (decision D38). Stop the run and exit with code 10.
        print(f"STOPPED (D38): {exc}", file=sys.stderr)
        print("No further result files were written.", file=sys.stderr)
        aborted = True
        worker_stopped = True

    # Always flush the failures CSV so an empty run still writes a header-only
    # file with a Manifest (the completeness check and the integration test rely
    # on it being present). On an abort the runner already flushed it.
    if not aborted:
        failures.write(results_dir)

    if aborted:
        # Earlier result files remain with Manifests; exit non-zero (Req 19.4, D38).
        return 10 if worker_stopped else 5

    # --- 6a. Stats over the raw CSVs just written (design step 6). -------- #
    run_stats_over_raw_csvs(
        results_dir, raw_csv_paths, stats_cfg, stats_config_path=stats_config_path
    )

    # --- 6b. Figures: PNGs from the CSVs only (Req 16.3, 16.9). ----------- #
    # Build every figure whose source CSV(s) were produced by this run. A
    # ``--only`` subset legitimately omits whole experiments (so the scalability
    # / E6 / E2 / E3 / gamma / alpha / beta CSVs may be absent); Req 16.9 says to
    # name a missing source and *not write that figure*, which for a subset run
    # means skipping it rather than aborting the whole run. A figure whose
    # sources are all present but that still fails to render is a real failure
    # and surfaces as a non-zero exit.
    try:
        build_present_figures(results_dir)
    except FileNotFoundError as exc:
        print(f"Figure build FAILED: {exc}", file=sys.stderr)
        return 6

    # --- 6c. Results index (Req 16.4). ------------------------------------ #
    index.write_index(results_dir)

    # --- 6d. Completeness check (Req 16.8). ------------------------------- #
    completeness = index.completeness_check(results_dir)
    print(completeness.report())

    # --- Exit code (Req 13.9, 16.8). -------------------------------------- #
    failure_rows = failures.row_count
    print(f"Failures CSV rows added during the run: {failure_rows}")
    if not completeness.ok:
        return 7
    if failure_rows > 0:
        print(
            "Exiting non-zero because the failures CSV gained rows (Req 13.9).",
            file=sys.stderr,
        )
        return 8
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via `python -m`
    # The __main__ guard is required so spawned ProcessPoolExecutor workers on
    # macOS can import this module without re-running main (design note).
    raise SystemExit(main())
