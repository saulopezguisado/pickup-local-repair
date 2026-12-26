"""Experiment_Runner for the PitchUp research harness (Req 13, 14, 16, 17.7).

The Experiment_Runner is the Stage 6 component that turns the versioned TOML
configs under ``evaluation/configs/`` into result files under a Results_Directory
(Req 16.1). It is the only place experiments actually run; every number reported
in the paper traces to a CSV written here with a matching Manifest (Req 16.2).

What this module does (task 25.1)
---------------------------------
* Loads a config (``load_config``) and resolves the ``base`` inheritance chain,
  the per-experiment sweeps, sizes, grids, and the shared seed list.
* Runs each Replication (``generate -> match | Simulator -> evaluate -> metrics``)
  inside a ``concurrent.futures.ProcessPoolExecutor(max_workers=1)`` worker with a
  per-run timeout (Req 14.6, 16.6). Running in a worker is what lets a single
  slow or hung Replication time out without taking down the run.
* Collects worker results in the main process and writes the raw-results CSV
  rows in deterministic ``(config, method, seed)`` order (Req 16.5), each metric
  carrying its ``<metric>_undefined`` flag and NaN value when undefined (Req
  16.1).
* Writes a failures CSV with one row per failure, categorized ``error`` |
  ``timeout`` | ``constraint_violation`` | ``solver_failed`` (Req 16.6, 9.9).
* Treats a non-zero Constraint_Violation from a Method that must be feasible as
  a hard abort: it writes a ``constraint_violation`` failures row with the four
  violation counts and stops the whole run (Req 19.4). B1-B4, Proposed_Static,
  Proposed_Dynamic, and B5 results marked exact/non-exact must be feasible.
* For B5: a result not marked exact leaves the optimality gaps undefined; a
  result marked ``failed`` is excluded and gets a ``solver_failed`` failures row
  (Req 9.5, 9.9).
* Enforces the E6 "keep a size only if >= 90 of 100 seeds are exact" rule and records
  each dropped size with its exact-seed count (Req 13.6).
* Extends the scalability study beyond 1000 players by doubling, stopping on the
  per-run time limit or the total budget, recording the largest fully-completed
  size and per-size timeout counts (Req 14.4, 14.6).
* Runs the alpha sweep, the beta Weighted_Variant study, and the gamma sweep
  (Req 14.1, 14.2), the reduction-check CSV (Req 17.7), and writes aggregated
  tables carrying ``n_replications`` and ``n_excluded_failures`` (Req 16.7).
* Calls :func:`evaluation.manifest.write_manifest` immediately after writing
  **every** result file (Req 16.2).

Division of labour (design "Experiment_Runner" / "Stats_Module")
----------------------------------------------------------------
The runner writes RAW per-Replication CSVs and the aggregated mean/median/sd
tables. It does **not** compute the Friedman/Wilcoxon statistics; those are the
Stats_Module's job (``evaluation/stats.py``), run after the runner by
``evaluation/run_all.py`` (task 25.4). Keeping the two apart means the runner can
be driven per-config by run_all, which calls the per-experiment entry points
exposed here (see "Entry points for run_all" at the bottom of this module).

Imports (design "stdlib + evaluation + engine public API")
----------------------------------------------------------
This module lives in ``evaluation/`` so it may use the standard library, NumPy,
pandas, the engine's public API, and the sibling evaluation modules. It imports
only names exported by the top-level ``engine`` package (Req 1.3): ``build_graph``,
the Metrics_Module entry points ``static_metrics``/``dynamic_metrics``, the
Evaluator ``evaluate``, the Exact_Solver entry points ``solve_static`` and
``solve_weighted_variant``, and the 3DM ``reduce_3dm`` -- the public surface the
exact-comparison, metric, and reduction-check paths require. No engine submodule
or unexported engine name is imported, and no engine-internal state is touched
beyond these documented public entry points.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import datetime as _dt
import itertools
import math
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import pandas as pd

from engine import (
    Config,
    Instance,
    build_graph,
    dynamic_metrics,
    evaluate,
    get_method,
    reduce_3dm,
    solve_static,
    solve_weighted_variant,
    static_metrics,
)

from evaluation import generator as gen
from evaluation import simulator as sim
from evaluation.manifest import write_manifest

__all__ = [
    # Config loading
    "ConfigError",
    "ExperimentConfig",
    "RunConfig",
    "load_config",
    # Per-config entry points for run_all (task 25.4)
    "run_experiment",
    "run_scenarios",
    "run_alpha_sweep",
    "run_beta_study",
    "run_gamma_sweep",
    "run_scalability",
    "run_reduction_check",
    # Shared failures state
    "FailureLog",
    "ConstraintViolationAbort",
    # Column schema (used by figures/stats and the integration test)
    "RAW_COLUMNS",
    "FAILURE_COLUMNS",
    "AGG_COLUMNS",
    "REDUCTION_COLUMNS",
]


# ===========================================================================
# Errors
# ===========================================================================
class ConfigError(ValueError):
    """A malformed or inconsistent experiment config file."""


#: Config ``id`` values of retired studies. ``run_experiment`` refuses these before
#: it writes anything, so the TOML stays on disk as a record and cannot run. The
#: beta Weighted_Variant study is retired by design decision D26 (task V3.A10).
RETIRED_CONFIG_IDS: frozenset[str] = frozenset({"beta"})


class ConstraintViolationAbort(RuntimeError):
    """Raised to abort the whole run on a must-be-feasible violation (Req 19.4).

    Carries the offending ``(experiment, config_id, method, seed)`` and the four
    Constraint_Violation counts so the caller (run_all) can report them and exit
    non-zero. The failures row has already been written before this is raised,
    and every result file written before the abort stays on disk with its
    Manifest (Req 19.4).
    """

    def __init__(
        self,
        experiment: str,
        config_id: str,
        method: str,
        seed: int,
        violations: Mapping[str, int],
    ) -> None:
        self.experiment = experiment
        self.config_id = config_id
        self.method = method
        self.seed = seed
        self.violations = dict(violations)
        super().__init__(
            f"constraint violation in must-be-feasible method {method!r} "
            f"({experiment}/{config_id}, seed {seed}): {self.violations}"
        )


# ===========================================================================
# CSV schemas (design "Data Models")
# ===========================================================================
# Static metric columns produced by engine.metrics.static_metrics, in the order
# the design's raw-CSV "Static"/"Violations"/"Solver"/"Runtime" groups list them.
_STATIC_METRIC_KEYS: tuple[str, ...] = (
    "formation_rate",
    "fill_rate",
    "min_roster_margin",
    "mean_distance_mi",
    "mean_temporal",
    "formation_gap",
    "quality_gap",
)
# The violation counts the Metrics_Module reports (also used for the abort test).
_VIOLATION_KEYS: tuple[str, ...] = (
    "ineligible",
    "over_capacity",
    "overlap",
    "duplicate",
)
# Dynamic metric columns produced by engine.metrics.dynamic_metrics.
# v3 (Req 20.2, 20.3): handler_wall_s_mean is wall-clock time, so like runtime_s it
# is excluded from the reproducibility check (Req 16.5).
_DYNAMIC_METRIC_KEYS: tuple[str, ...] = (
    "recovery_rate",
    "recovery_time_mean_min",
    "post_cancel_formation_rate",
    "churn_total",
    "reassignments_total",
    "arrivals",
    "recruits_total",
    "same_event_share",
    "displaced_per_recovery_mean",
    "handler_wall_s_mean",
    "recovery_later_mean_min",
    "kickoff_left_min_mean",
    "donor_candidate_events",
    "lost_games",
    "restored_games",
)
# Weighted_Variant-only metric columns (beta study): the single Z_beta value.
_WEIGHTED_METRIC_KEYS: tuple[str, ...] = ("weighted_obj",)

# Every metric column that can be undefined gets a boolean "<name>_undefined"
# flag column (design raw-CSV "Flags" group). formed_count/quality are always
# defined; the gaps, rates, margins, means, and dynamic metrics can be undefined.
_FLAGGED_METRIC_KEYS: tuple[str, ...] = (
    _STATIC_METRIC_KEYS + _DYNAMIC_METRIC_KEYS + _WEIGHTED_METRIC_KEYS
)

#: Columns of the per-Replication raw-results CSV (design "Raw results CSV").
RAW_COLUMNS: tuple[str, ...] = (
    # Keys
    "experiment",
    "config_id",
    "method",
    "seed",
    # Size
    "n_players",
    "n_games",
    "n_edges",
    "n_overlap_pairs",
    # Static metrics
    "formation_rate",
    "fill_rate",
    "min_roster_margin",
    "mean_distance_mi",
    "mean_temporal",
    "formed_count",
    "quality",
    # Violations
    "viol_ineligible",
    "viol_over_capacity",
    "viol_overlap",
    "viol_duplicate",
    # Exact comparison
    "formation_gap",
    "quality_gap",
    "exact_label",
    # Weighted_Variant (beta study only)
    "objective_name",
    "beta",
    "weighted_obj",
    # Dynamic
    "recovery_rate",
    "recovery_time_mean_min",
    "post_cancel_formation_rate",
    "churn_total",
    "reassignments_total",
    # v3 (Req 20.2, 20.3): arrivals, Recruits, displacement, timing (handler wall
    # clock is runtime-like, Req 16.5).
    "arrivals",
    "recruits_total",
    "same_event_share",
    "displaced_per_recovery_mean",
    "handler_wall_s_mean",
    "recovery_later_mean_min",
    "kickoff_left_min_mean",
    "donor_candidate_events",
    "lost_games",
    "restored_games",
    # Solver
    "solver_status",
    "solver_bound",
    # Runtime (excluded from the reproducibility check)
    "runtime_s",
    "wallclock_utc",
) + tuple(f"{k}_undefined" for k in _FLAGGED_METRIC_KEYS)

#: Columns of the failures CSV (design "Other files").
FAILURE_COLUMNS: tuple[str, ...] = (
    "experiment",
    "config_id",
    "method",
    "seed",
    "failure_type",  # error | timeout | constraint_violation | solver_failed
    "description",
    "viol_ineligible",
    "viol_over_capacity",
    "viol_overlap",
    "viol_duplicate",
)
# v3 (Req 14.5, 20.6): graph construction, total time, and peak memory.
RAW_COLUMNS = RAW_COLUMNS + ("graph_build_s", "runtime_total_s", "peak_rss_mb")

#: Columns of an aggregated table (design "Aggregated tables", Req 16.7).
AGG_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "metric",
    "mean",
    "median",
    "sd",
    "n_replications",
    "n_excluded_failures",
)

#: Columns of the reduction-check CSV (design "Reduction check", Req 17.7).
REDUCTION_COLUMNS: tuple[str, ...] = (
    "q",
    "m",
    "brute_force_perfect",
    "exact_formed",
    "exact_status",
    "agree",
)

# Methods whose Evaluator result must have zero Constraint_Violations (Req 19.4):
# B1-B4 (Req 8.5), Proposed_Static and its static ablations (Req 10.2), and the
# dynamic Proposed variants (Req 11.7): Proposed-no_recovery,
# Proposed-no_churn_penalty, and the three cancellation-step recovery variants
# Proposed-NER, Proposed-GR and Proposed-BLR (V3.A17). B5 is handled specially:
# only results marked exact/non-exact must be feasible (Req 9.6); a failed B5 is
# excluded.
_MUST_BE_FEASIBLE: frozenset[str] = frozenset(
    {
        "B1",
        "B2",
        "B3",
        "B4",
        "Proposed",
        "Proposed-no_distance",
        "Proposed-no_temporal",
        "Proposed-no_min_roster",
        "Proposed-no_recovery",
        "Proposed-no_churn_penalty",
        "Proposed-no_arrival_repair",
        "Proposed-NER",
        "Proposed-GR",
        "Proposed-BLR",
    }
)

# The static ablation flag each ablation method id carries into Config.ablation.
_STATIC_ABLATION_FLAG: dict[str, str] = {
    "Proposed-no_distance": "no_distance",
    "Proposed-no_temporal": "no_temporal",
    "Proposed-no_min_roster": "no_min_roster",
}


# ===========================================================================
# Config model
# ===========================================================================
@dataclass(frozen=True)
class RunConfig:
    """One fully-resolved configuration ready to run (one point of a sweep).

    A single experiment config file (e.g. E2) expands into several
    :class:`RunConfig`-driven configurations -- one per sweep value or size.
    Each resolves a ``ScenarioParams``, an engine ``Config``, an optional
    ``SimParams`` for dynamic runs, the method list, the shared seed list, and a
    ``config_id`` that labels its rows in the CSVs.
    """

    experiment: str
    config_id: str
    scenario: gen.ScenarioParams
    config: Config
    methods: tuple[str, ...]
    seeds: tuple[int, ...]
    simulate: bool
    sim_params: Optional[sim.SimParams]
    # Which single B5 configuration supplies the exact result for the gaps, or
    # None when no exact comparison applies to this configuration.
    exact_method: Optional[str]
    # Weighted_Variant beta study marker (selects the single-solve B5 objective).
    weighted_variant: bool


@dataclass
class ExperimentConfig:
    """A loaded experiment config file plus its resolved base (design "configs").

    ``raw`` is the parsed TOML of the experiment file; ``base`` is the parsed
    base scenario/Config (``baseline.toml`` by default). ``kind`` records the
    structural shape the runner dispatches on (``"sweep"``, ``"sizes"``,
    ``"grid"``, ``"scalability"``, ``"reduction"``, ``"scenarios"``, or
    ``"plain"``). The ``path`` is kept so the Manifest can cite the source file.
    """

    experiment_id: str
    kind: str
    raw: dict[str, Any]
    base: dict[str, Any]
    path: Path


# ===========================================================================
# Config loading
# ===========================================================================
def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc


def _deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``over`` onto ``base`` (over wins), returning a new dict.

    Used to layer an experiment's ``[scenario]``/``[config]``/``[sim]`` overrides
    on top of the inherited base so "every other parameter at the baseline value"
    (Req 13.2-13.5) is honoured without the experiment file repeating the base.
    """
    out: dict[str, Any] = dict(base)
    for key, value in over.items():
        if (
            key in out
            and isinstance(out[key], Mapping)
            and isinstance(value, Mapping)
        ):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _configs_dir(path: Path) -> Path:
    return path.parent


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an experiment config file and resolve its ``base`` inheritance.

    Reads ``path`` with :mod:`tomllib`, follows its ``base`` key to the base
    config in the same directory (default ``baseline``), and classifies the
    config's structural ``kind`` so the runner can dispatch to the right entry
    point. The returned :class:`ExperimentConfig` holds both parsed documents.
    """
    path = Path(path)
    raw = _read_toml(path)
    base_name = raw.get("base", "baseline")
    base_path = _configs_dir(path) / f"{base_name}.toml"
    base = _read_toml(base_path) if base_path != path else {}

    experiment_id = str(raw.get("id", path.stem))
    kind = _classify(raw)
    return ExperimentConfig(
        experiment_id=experiment_id,
        kind=kind,
        raw=raw,
        base=base,
        path=path,
    )


def _classify(raw: Mapping[str, Any]) -> str:
    """Determine the structural kind of a parsed experiment config."""
    if "sizes" in raw:
        return "sizes"
    if "check" in raw:
        return "reduction"
    if "grid" in raw and ("players" in raw["grid"] or "games" in raw["grid"]):
        return "scalability"
    if "grid" in raw and "beta" in raw["grid"]:
        return "grid"
    if "sweep" in raw:
        return "sweep"
    return "plain"


# ---------------------------------------------------------------------------
# Resolving ScenarioParams / Config / SimParams from merged TOML tables
# ---------------------------------------------------------------------------
def _scenario_from(table: Mapping[str, Any]) -> gen.ScenarioParams:
    """Build a :class:`ScenarioParams` from a merged ``[scenario]`` table.

    TOML arrays become the tuples ``ScenarioParams`` expects; ``format_mix`` and
    ``formats`` stay mappings (formats values become ``(L, U)`` tuples). The
    Generator validates every field, so a bad value raises there, named.
    """
    kickoff = tuple(
        (str(lbl), float(w)) for lbl, w in table["kickoff_slots"]
    )
    formats = {
        str(fmt): (int(lu[0]), int(lu[1])) for fmt, lu in table["formats"].items()
    }
    format_mix = {str(fmt): float(w) for fmt, w in table["format_mix"].items()}
    return gen.ScenarioParams(
        name=str(table["name"]),
        n_players=int(table["n_players"]),
        n_games=int(table["n_games"]),
        bbox=tuple(float(v) for v in table["bbox"]),
        location=str(table["location"]),
        n_clusters=int(table["n_clusters"]),
        cluster_sd_mi=float(table["cluster_sd_mi"]),
        mixed_uniform_frac=float(table["mixed_uniform_frac"]),
        n_fields=int(table["n_fields"]),
        kickoff_slots=kickoff,
        durations_min=tuple(int(d) for d in table["durations_min"]),
        availability=table["availability"],
        format_mix=format_mix,
        formats=formats,
        horizon_days=int(table["horizon_days"]),
        epoch_utc=str(table["epoch_utc"]),
        region=str(table.get("region", "bbox")),
    )


def _config_from(table: Mapping[str, Any], seed: int) -> Config:
    """Build an engine :class:`Config` for ``seed`` from a merged ``[config]``.

    ``seed`` is the per-Replication seed, which drives both the Generator and the
    CP-SAT ``random_seed``. ``encoding`` maps ``"weighted_variant"`` to the
    engine's weighted encoding selector; the Weighted_Variant solve itself is
    selected by the runner calling ``solve_weighted_variant`` on the beta study.
    """
    encoding = str(table.get("encoding", "two-stage"))
    # The engine Config.encoding selects two-stage vs weighted for lexicographic
    # solves; the beta study's single-solve Weighted_Variant is dispatched by the
    # runner, so a "weighted_variant" encoding is normalized to "weighted" here.
    engine_encoding = "weighted" if encoding == "weighted" else "two-stage"
    return Config(
        radius_mi=float(table["radius_mi"]),
        tau=float(table["tau"]),
        alpha=float(table["alpha"]),
        beta=float(table.get("beta", 0.0)),
        gamma=float(table.get("gamma", 0.0)),
        seed=int(seed),
        cpsat_max_time_s=float(table.get("cpsat_max_time_s", 60.0)),
        cpsat_max_deterministic_time=float(
            table.get("cpsat_max_deterministic_time", 30.0)
        ),
        cpsat_num_workers=int(table.get("cpsat_num_workers", 1)),
        cpsat_interleave_search=bool(table.get("cpsat_interleave_search", False)),
        cost_scale=int(table.get("cost_scale", 10_000)),
        encoding=engine_encoding,
        # Validated by Config.__post_init__ ("game" or "player", Req 2.3, D22).
        overlap_norm=str(table.get("overlap_norm", "game")),
    )


def _sim_from(table: Mapping[str, Any]) -> sim.SimParams:
    """Build a :class:`SimParams` from a merged ``[sim]`` table (Req 12)."""
    return sim.SimParams(
        arrival_rate_per_min=float(table["arrival_rate_per_min"]),
        horizon_min=float(table["horizon_min"]),
        cancel_prob=float(table["cancel_prob"]),
        cancel_time_dist=str(table.get("cancel_time_dist", "uniform")),
        correlation_rho=float(table.get("correlation_rho", 0.0)),
    )


def _seed_list(run_table: Mapping[str, Any]) -> tuple[int, ...]:
    """Resolve the shared seed list ``range(seed0, seed0 + n_seeds)`` (Req 13.11)."""
    seed0 = int(run_table.get("seed0", 0))
    n_seeds = int(run_table.get("n_seeds", 0))
    if n_seeds < 1:
        raise ConfigError("[run].n_seeds must be >= 1")
    return tuple(range(seed0, seed0 + n_seeds))


def _set_dotted(tables: dict[str, dict[str, Any]], dotted: str, value: Any) -> None:
    """Apply a ``[sweep].field`` override like ``config.alpha`` to the tables.

    ``dotted`` is ``"<table>.<field>"`` where ``<table>`` is ``scenario``,
    ``config``, or ``sim``; the value replaces that field in the merged table.
    """
    section, _, field_name = dotted.partition(".")
    if section not in tables:
        raise ConfigError(f"sweep field {dotted!r} targets unknown section {section!r}")
    tables[section][field_name] = value


def _merged_tables(ec: ExperimentConfig) -> dict[str, dict[str, Any]]:
    """Return the merged ``scenario``/``config``/``sim``/``run`` tables.

    The experiment file's top-level ``[scenario]``/``[config]``/``[sim]``/``[run]``
    tables are layered onto the base's, so inherited values survive and overrides
    win (Req 13.2-13.5). Missing sections default to the base's or empty.
    """
    merged: dict[str, dict[str, Any]] = {}
    for section in ("scenario", "config", "sim", "run"):
        base_tbl = ec.base.get(section, {})
        over_tbl = ec.raw.get(section, {})
        merged[section] = _deep_merge(base_tbl, over_tbl)
    return merged


# ===========================================================================
# Failures CSV
# ===========================================================================
#: Decision D38. The run stops when this many Replications in a row are excluded
#: (timeouts or worker errors). Req 16.6 says to continue; D38 amends it for this case.
WORKER_STOP_THRESHOLD: int = 20


class WorkerFailureStop(RuntimeError):
    """Raised when WORKER_STOP_THRESHOLD Replications in a row are excluded (D38)."""

    def __init__(self, count: int, experiment: str, config_id: str, method: str, seed: int) -> None:
        self.count = int(count)
        self.experiment = experiment
        self.config_id = config_id
        self.method = method
        self.seed = int(seed)
        super().__init__(
            f"{self.count} Replications in a row were excluded; the last was "
            f"{experiment}/{config_id} {method} seed {seed}"
        )


def _record_excluded(
    failures: "FailureLog", results_dir: Path, rc: Any, method: str, seed: int
) -> None:
    """Count one excluded Replication and stop the run at the threshold (D38)."""
    failures.consecutive_excluded += 1
    if failures.consecutive_excluded >= WORKER_STOP_THRESHOLD:
        failures.write(results_dir)
        raise WorkerFailureStop(
            failures.consecutive_excluded, rc.experiment, rc.config_id, method, seed
        )


class FailureLog:
    """Accumulates failure rows and writes the single ``failures.csv`` (Req 16.6).

    One failures CSV is shared across every experiment in a run (design "Other
    files"), so run_all passes one :class:`FailureLog` through all the entry
    points. :meth:`add` records a row; :meth:`write` flushes the accumulated rows
    (and their Manifest) to ``results/failures.csv``. ``row_count`` lets run_all
    decide the exit code (exit 0 only when no rows were added, Req 13.9).
    """

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []
        # Replications excluded in a row, across the whole run (D38).
        self.consecutive_excluded: int = 0

    def add(
        self,
        *,
        experiment: str,
        config_id: str,
        method: str,
        seed: int,
        failure_type: str,
        description: str,
        violations: Optional[Mapping[str, int]] = None,
    ) -> None:
        v = violations or {}
        self._rows.append(
            {
                "experiment": experiment,
                "config_id": config_id,
                "method": method,
                "seed": seed,
                "failure_type": failure_type,
                "description": description,
                "viol_ineligible": v.get("ineligible", ""),
                "viol_over_capacity": v.get("over_capacity", ""),
                "viol_overlap": v.get("overlap", ""),
                "viol_duplicate": v.get("duplicate", ""),
            }
        )

    @property
    def row_count(self) -> int:
        return len(self._rows)

    def write(self, results_dir: Path, *, manifest_sources: Sequence[Path] = ()) -> Path:
        """Write ``failures.csv`` and its Manifest; always writes (even if empty).

        A failures CSV is always present so completeness checks and run_all can
        rely on it; an empty run writes a header-only CSV.
        """
        path = Path(results_dir) / "failures.csv"
        df = pd.DataFrame(self._rows, columns=list(FAILURE_COLUMNS))
        df.to_csv(path, index=False)
        write_manifest(path, sources=[str(s) for s in manifest_sources])
        return path


# ===========================================================================
# The per-Replication worker (runs inside the ProcessPoolExecutor)
# ===========================================================================
@dataclass
class _ReplResult:
    """What one worker returns to the main process for a single Replication.

    ``metrics`` is the ``name -> (value, undefined)`` metric mapping; ``info``
    holds the size counts, solver status/bound/label, and the Weighted_Variant
    objective fields. ``violations`` is the four-count mapping used for the
    must-be-feasible abort check. ``error`` is set only when the worker itself
    raised (as opposed to a solver_failed / non-exact B5, which are reported via
    ``info``). The main process -- never the worker -- writes the CSV row, so
    ordering is deterministic (Req 16.5).
    """

    metrics: dict[str, tuple[float, bool]]
    info: dict[str, Any]
    violations: dict[str, int]
    error: Optional[str] = None


def _metric_pairs(metrics: Mapping[str, Any]) -> dict[str, tuple[float, bool]]:
    """Flatten a ``name -> MetricValue`` mapping to ``name -> (value, undefined)``.

    MetricValue objects do not survive the process boundary cleanly as a public
    type contract, so the worker returns plain tuples the main process turns back
    into CSV cells.
    """
    return {
        name: (float(mv.value), bool(mv.undefined)) for name, mv in metrics.items()
    }


def _peak_rss_mb() -> float:
    """Peak resident memory of this worker process so far, in MB (v3).

    ``ru_maxrss`` is a process-lifetime maximum, so with a reused worker it is an
    upper bound for the current replication. macOS reports bytes, Linux reports KB.
    """
    import resource
    import sys as _sys

    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw / (1024.0 * 1024.0) if _sys.platform == "darwin" else raw / 1024.0


def _run_static_replication(
    scenario: gen.ScenarioParams,
    config: Config,
    seed: int,
    method: str,
    exact_result: Optional[Any],
    weighted_variant: bool,
) -> _ReplResult:
    """Run one static Replication end to end (``generate -> match -> metrics``).

    Executes inside the ProcessPoolExecutor worker. Builds the Instance from the
    seed, applies any static ablation flag the method id carries, runs the
    Method's ``match``, scores it with the Evaluator (already done inside
    ``match``), and computes the static metrics against an optional exact B5
    EvaluationResult. For a Weighted_Variant beta-study run the Z_beta objective
    is recomputed by the Evaluator and reported. All randomness is seeded, so a
    repeat run is identical (Req 16.5).
    """
    inst = gen.generate(seed, scenario)
    # Re-stamp the engine Config onto the Instance (the Generator sets a
    # permissive default Config; the experiment Config governs eligibility and
    # the solver). Apply the static ablation flag for ablation method ids.
    run_config = config
    flag = _STATIC_ABLATION_FLAG.get(method)
    if flag is not None:
        run_config = dataclasses.replace(run_config, ablation=frozenset({flag}))
    exp_inst = Instance(
        players=inst.players,
        games=inst.games,
        config=run_config,
        metadata=inst.metadata,
    )

    import time as _time

    _t_graph = _time.perf_counter()
    graph = build_graph(exp_inst)
    graph_build_s = _time.perf_counter() - _t_graph

    if weighted_variant and method == "B5":
        # Weighted_Variant single-solve on a Small_Instance (beta study, Req
        # 9.12 / 14.1(ii)). Use solve_weighted_variant directly so the explicit
        # non-lexicographic objective is maximized, then score with the Evaluator
        # (weighted_variant=True so Z_beta is computed). solve_weighted_variant
        # validates the CP-SAT params itself (Req 9.11) as its first step.
        raw, solver_info = solve_weighted_variant(exp_inst, graph)
        ev = evaluate(exp_inst, graph, raw, weighted_variant=True)
        runtime_s = 0.0
    else:
        match = get_method(method)
        result = match(exp_inst.players, exp_inst.games, exp_inst.config)
        raw = result.raw
        ev = result.evaluation
        solver_info = dict(result.solver_info)
        runtime_s = result.runtime_s

    exact_ev = exact_result if method != "B5" else None
    metrics = static_metrics(exp_inst, graph, ev, runtime_s, exact_ev)

    info: dict[str, Any] = {
        "n_players": len(exp_inst.players),
        "n_games": len(exp_inst.games),
        "n_edges": int(graph.pi.size),
        "n_overlap_pairs": len(graph.overlap_pairs),
        "solver_status": solver_info.get("status"),
        "solver_bound": solver_info.get("bound"),
        "exact_label": solver_info.get("label"),
        "formed_count": ev.static_obj[0],
        "quality": ev.static_obj[1],
        "objective_name": solver_info.get("objective"),
        "beta": float(exp_inst.config.beta) if weighted_variant else None,
        "weighted_obj": ev.weighted_obj,
        "graph_build_s": graph_build_s,
        "runtime_total_s": float(runtime_s) + float(graph_build_s),
        "peak_rss_mb": _peak_rss_mb(),
    }
    return _ReplResult(
        metrics=_metric_pairs(metrics),
        info=info,
        violations=dict(ev.violations),
    )


def _run_dynamic_replication(
    scenario: gen.ScenarioParams,
    config: Config,
    seed: int,
    method: str,
    sim_params: sim.SimParams,
) -> _ReplResult:
    """Run one dynamic Replication through the Simulator (Req 12, 13.14).

    Executes inside the worker. Generates the Instance, runs the Simulator for
    the method (the Simulator seeds its own event stream from ``seed`` and
    applies dynamic ablation from the method id), and computes dynamic metrics
    from the event log and kickoff formation. A handler failure recorded by the
    Simulator is surfaced as a worker error so the main process writes an
    ``error`` failures row (Req 16.6, 12.10). The final assignment is scored for
    the Constraint_Violation check (Req 11.7 / 19.4).

    Timing follows the static path (v3, Req 14.5, 20.6): ``runtime_s`` is the
    wall-clock time of ``sim.run``, ``graph_build_s`` is the scoring graph build,
    ``runtime_total_s`` is their sum, and ``peak_rss_mb`` is the worker's peak RSS.
    ``runtime_s`` therefore includes the per-event Req 11.14 invariant checks, which run inside ``sim.run``.
    """
    inst = gen.generate(seed, scenario)
    exp_inst = Instance(
        players=inst.players,
        games=inst.games,
        config=config,
        metadata=inst.metadata,
    )

    import time as _time

    _t_sim = _time.perf_counter()
    sim_run = sim.run(exp_inst, sim_params, seed, method)
    sim_run_s = _time.perf_counter() - _t_sim
    if sim_run.failure is not None:
        return _ReplResult(
            metrics={},
            info={
                "n_players": len(exp_inst.players),
                "n_games": len(exp_inst.games),
            },
            violations={},
            error=sim_run.failure.error,
        )

    games_by_id = {g.id: g for g in exp_inst.games}
    dyn = dynamic_metrics(
        sim_run.event_log,
        sim_run.kickoff_formed,
        games_by_id,
        viability_instants_by_game=sim_run.viability_instants_by_game,
    )

    # The final dynamic assignment must be feasible for a must-be-feasible
    # method (Req 11.7). It is scored over every Player the Simulator used: the
    # initial Players and the arriving Players that SimRun exposes. No pair is
    # filtered out; an unknown Player or Game id makes evaluate raise a
    # ValidationError, so a pair cannot disappear from the check silently.
    sim_players = list(exp_inst.players) + list(sim_run.arriving_players)
    sim_inst = Instance(
        players=tuple(sim_players),
        games=exp_inst.games,
        config=exp_inst.config,
        metadata=exp_inst.metadata,
    )
    _t_graph = _time.perf_counter()
    graph = build_graph(sim_inst)
    graph_build_s = _time.perf_counter() - _t_graph
    scorable = tuple(sim_run.final_assignment)
    ev = evaluate(sim_inst, graph, scorable)

    info: dict[str, Any] = {
        "n_players": len(exp_inst.players),
        "n_games": len(exp_inst.games),
        "n_edges": int(graph.pi.size),
        "n_overlap_pairs": len(graph.overlap_pairs),
        "solver_status": None,
        "solver_bound": None,
        "exact_label": None,
        "formed_count": ev.static_obj[0],
        "quality": ev.static_obj[1],
        "objective_name": None,
        "beta": None,
        "weighted_obj": None,
        "graph_build_s": graph_build_s,
        "runtime_total_s": float(sim_run_s) + float(graph_build_s),
        "peak_rss_mb": _peak_rss_mb(),
    }
    metrics = _metric_pairs(dyn)
    # The four Constraint_Violation counts, under the same metric names the static
    # path writes (engine.metrics.static_metrics), so _fill_row writes viol_* for
    # dynamic rows too. A missing key in ev.violations raises KeyError here.
    for key in _VIOLATION_KEYS:
        metrics[f"violations_{key}"] = (float(ev.violations[key]), False)
    # runtime_s is the Simulator run time (sim.run, which includes its own graph
    # build at the start of the run). It is a defined value, never undefined.
    metrics["runtime_s"] = (float(sim_run_s), False)
    return _ReplResult(
        metrics=metrics,
        info=info,
        violations=dict(ev.violations),
    )


# ===========================================================================
# Row assembly
# ===========================================================================
def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _blank_row(experiment: str, config_id: str, method: str, seed: int) -> dict[str, Any]:
    """A raw row with every column present and NaN/empty defaults.

    Columns are filled in by :func:`_fill_row`; a replication that failed in the
    worker never produces a raw row (it goes to the failures CSV instead), so
    this is only used for successful replications.
    """
    row: dict[str, Any] = {col: "" for col in RAW_COLUMNS}
    row["experiment"] = experiment
    row["config_id"] = config_id
    row["method"] = method
    row["seed"] = seed
    return row


def _fill_row(
    row: dict[str, Any], repl: _ReplResult
) -> dict[str, Any]:
    """Populate a raw row from a worker :class:`_ReplResult` (Req 16.1).

    Metric values carry their ``<name>_undefined`` flag; an undefined metric is
    written as NaN with the flag True (Req 16.1). Size, solver, and
    Weighted_Variant fields come from ``repl.info``.
    """
    info = repl.info
    row["n_players"] = info.get("n_players", "")
    row["n_games"] = info.get("n_games", "")
    row["n_edges"] = info.get("n_edges", "")
    row["n_overlap_pairs"] = info.get("n_overlap_pairs", "")
    row["formed_count"] = info.get("formed_count", "")
    row["quality"] = info.get("quality", "")
    row["exact_label"] = _none_to_blank(info.get("exact_label"))
    row["objective_name"] = _none_to_blank(info.get("objective_name"))
    row["beta"] = _none_to_blank(info.get("beta"))
    row["solver_status"] = _none_to_blank(info.get("solver_status"))
    row["solver_bound"] = _none_to_blank(info.get("solver_bound"))
    row["wallclock_utc"] = _utc_now_iso()
    row["graph_build_s"] = info.get("graph_build_s", "")
    row["runtime_total_s"] = info.get("runtime_total_s", "")
    row["peak_rss_mb"] = info.get("peak_rss_mb", "")

    # Violation counts come from the metric mapping (they are always defined).
    for key in _VIOLATION_KEYS:
        mkey = f"violations_{key}"
        if mkey in repl.metrics:
            row[f"viol_{key}"] = int(repl.metrics[mkey][0])
        else:
            row[f"viol_{key}"] = ""

    # runtime_s is a metric; copy it to the dedicated runtime column too.
    if "runtime_s" in repl.metrics:
        row["runtime_s"] = repl.metrics["runtime_s"][0]

    # Every flagged metric column + its undefined flag.
    for key in _FLAGGED_METRIC_KEYS:
        if key == "weighted_obj":
            # weighted_obj comes from info (Evaluator Z_beta), flagged undefined
            # when None (non-Weighted_Variant runs).
            val = info.get("weighted_obj")
            if val is None:
                row["weighted_obj"] = math.nan
                row["weighted_obj_undefined"] = True
            else:
                row["weighted_obj"] = float(val)
                row["weighted_obj_undefined"] = False
            continue
        if key in repl.metrics:
            value, undefined = repl.metrics[key]
            row[key] = value
            row[f"{key}_undefined"] = undefined
        else:
            # Metric not produced for this replication kind (e.g. dynamic
            # metrics on a static run): undefined, NaN.
            row[key] = math.nan
            row[f"{key}_undefined"] = True
    return row


def _none_to_blank(value: Any) -> Any:
    return "" if value is None else value


# ===========================================================================
# Running a batch of RunConfigs
# ===========================================================================
def _check_feasibility_or_abort(
    repl: _ReplResult,
    *,
    experiment: str,
    config_id: str,
    method: str,
    seed: int,
    failures: FailureLog,
    results_dir: Path,
) -> None:
    """Enforce the must-be-feasible abort rule (Req 19.4) and B5 rules (Req 9.5/9.9).

    * A must-be-feasible method with any Constraint_Violation > 0 -> write a
      ``constraint_violation`` failures row with the counts, flush the failures
      CSV so the row survives the abort, and raise :class:`ConstraintViolationAbort`.
    * B5 marked ``failed`` -> ``solver_failed`` failures row and the replication
      is excluded (handled by the caller skipping its raw row).
    * B5 marked exact/non-exact with a violation -> also a hard abort (Req 9.6).
    """
    label = repl.info.get("exact_label")
    violations = repl.violations
    any_violation = any(int(v) > 0 for v in violations.values())

    if method == "B5":
        if label == "failed":
            failures.add(
                experiment=experiment,
                config_id=config_id,
                method=method,
                seed=seed,
                failure_type="solver_failed",
                description=f"B5 CP-SAT status {repl.info.get('solver_status')!r} marked failed",
            )
            return
        # exact/non-exact B5 must be feasible (Req 9.6).
        if any_violation:
            _abort(experiment, config_id, method, seed, violations, failures, results_dir)
        return

    if method in _MUST_BE_FEASIBLE and any_violation:
        _abort(experiment, config_id, method, seed, violations, failures, results_dir)


def _abort(
    experiment: str,
    config_id: str,
    method: str,
    seed: int,
    violations: Mapping[str, int],
    failures: FailureLog,
    results_dir: Path,
) -> None:
    failures.add(
        experiment=experiment,
        config_id=config_id,
        method=method,
        seed=seed,
        failure_type="constraint_violation",
        description=(
            f"must-be-feasible method {method!r} produced "
            f"{sum(int(v) for v in violations.values())} constraint violation(s)"
        ),
        violations=violations,
    )
    failures.write(results_dir)
    raise ConstraintViolationAbort(experiment, config_id, method, seed, violations)


def _run_batch(
    run_configs: Sequence[RunConfig],
    *,
    results_dir: Path,
    failures: FailureLog,
    per_run_timeout_s: float,
    exact_results: Optional[Mapping[tuple[str, int], Any]] = None,
) -> list[dict[str, Any]]:
    """Run a batch of configurations and return raw rows in deterministic order.

    Rows are emitted in ``(config, method, seed)`` order (Req 16.5): the
    ``run_configs`` list fixes the config order, ``methods`` the method order,
    and ``seeds`` the ascending seed order. Each Replication runs in a
    ``ProcessPoolExecutor(max_workers=1)`` worker with ``per_run_timeout_s``; a
    timeout, worker error, or solver_failed/non-exact B5 is logged to the
    failures CSV, and a must-be-feasible violation aborts (Req 19.4).

    ``exact_results`` maps ``(config_id, seed)`` to a B5 EvaluationResult marked
    exact for the exact-comparison gaps; ``None`` means no exact comparison.
    """
    rows: list[dict[str, Any]] = []
    exact_results = exact_results or {}

    for rc in run_configs:
        for method in rc.methods:
            for seed in rc.seeds:
                exact_ev = exact_results.get((rc.config_id, seed))
                repl = _execute_one(
                    rc,
                    method,
                    seed,
                    exact_ev,
                    per_run_timeout_s=per_run_timeout_s,
                    failures=failures,
                )
                if repl is None:
                    # A timeout or worker error already recorded a failures row;
                    # the replication is excluded from the raw CSV (Req 16.6).
                    _record_excluded(failures, results_dir, rc, method, seed)
                    continue
                failures.consecutive_excluded = 0
                # Feasibility / B5-label gate (may abort, Req 19.4; may drop a
                # failed B5, Req 9.9).
                before = failures.row_count
                _check_feasibility_or_abort(
                    repl,
                    experiment=rc.experiment,
                    config_id=rc.config_id,
                    method=method,
                    seed=seed,
                    failures=failures,
                    results_dir=results_dir,
                )
                if failures.row_count > before:
                    # A solver_failed row was added for a failed B5: exclude it.
                    continue
                row = _fill_row(_blank_row(rc.experiment, rc.config_id, method, seed), repl)
                rows.append(row)
    return rows


def _execute_one(
    rc: RunConfig,
    method: str,
    seed: int,
    exact_ev: Optional[Any],
    *,
    per_run_timeout_s: float,
    failures: FailureLog,
) -> Optional[_ReplResult]:
    """Run one Replication in a single-worker pool with a timeout (Req 14.6, 16.6).

    Returns the worker :class:`_ReplResult`, or ``None`` when the Replication was
    excluded (timeout -> ``timeout`` row; worker exception -> ``error`` row).
    A fresh ``ProcessPoolExecutor(max_workers=1)`` is used per Replication so a
    timed-out (and therefore un-cancellable) worker process can be abandoned
    without poisoning later Replications.
    """
    if rc.simulate:
        assert rc.sim_params is not None
        fn = _run_dynamic_replication
        args = (rc.scenario, rc.config, seed, method, rc.sim_params)
    else:
        fn = _run_static_replication
        args = (rc.scenario, rc.config, seed, method, exact_ev, rc.weighted_variant)

    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, *args)
        try:
            repl = future.result(timeout=per_run_timeout_s)
        except concurrent.futures.TimeoutError:
            failures.add(
                experiment=rc.experiment,
                config_id=rc.config_id,
                method=method,
                seed=seed,
                failure_type="timeout",
                description=f"exceeded per-run time limit of {per_run_timeout_s}s",
            )
            # The CP-SAT solve has already started, so cancel_futures cannot
            # stop it and (on macOS spawn) the worker would be orphaned and keep
            # burning CPU. Kill the worker process(es) directly so they do not
            # leak and starve later Replications (the orphan-accumulation bug
            # that wedged the scalability study). _processes is a CPython
            # ProcessPoolExecutor internal: a {pid: Process} mapping.
            for _proc in list(getattr(pool, "_processes", {}).values()):
                try:
                    if _proc.is_alive():
                        _proc.kill()
                        _proc.join(timeout=5)
                except Exception:  # pragma: no cover - best-effort reaping
                    pass
            pool.shutdown(wait=False, cancel_futures=True)
            return None
        except Exception as exc:  # worker raised: error row (Req 16.6)
            failures.add(
                experiment=rc.experiment,
                config_id=rc.config_id,
                method=method,
                seed=seed,
                failure_type="error",
                description=f"{type(exc).__name__}: {exc}",
            )
            return None

    if repl.error is not None:
        # Dynamic handler failure surfaced by the Simulator (Req 12.10).
        failures.add(
            experiment=rc.experiment,
            config_id=rc.config_id,
            method=method,
            seed=seed,
            failure_type="error",
            description=repl.error,
        )
        return None
    return repl


# ===========================================================================
# Aggregation (Req 16.7)
# ===========================================================================
# Which metric columns are aggregated into the mean/median/sd tables, per run
# kind. Keys are the raw-CSV column names.
_STATIC_AGG_METRICS: tuple[str, ...] = (
    "formation_rate",
    "fill_rate",
    "min_roster_margin",
    "mean_distance_mi",
    "mean_temporal",
    "formation_gap",
    "quality_gap",
    "runtime_s",
)
_DYNAMIC_AGG_METRICS: tuple[str, ...] = (
    "recovery_rate",
    "recovery_time_mean_min",
    "post_cancel_formation_rate",
    "churn_total",
    "reassignments_total",
    "arrivals",
    "recruits_total",
    "same_event_share",
    "displaced_per_recovery_mean",
    "handler_wall_s_mean",
    "recovery_later_mean_min",
    "kickoff_left_min_mean",
    "donor_candidate_events",
    "lost_games",
    "restored_games",
    "runtime_s",
)
_WEIGHTED_AGG_METRICS: tuple[str, ...] = (
    "formation_rate",
    "fill_rate",
    "mean_distance_mi",
    "mean_temporal",
    "weighted_obj",
)


def _aggregate(
    raw_rows: Sequence[Mapping[str, Any]],
    metric_cols: Sequence[str],
    *,
    n_excluded: Mapping[tuple[str, str], int],
) -> list[dict[str, Any]]:
    """Compute the mean/median/sd aggregated table from raw rows (Req 16.7).

    Groups by ``(config_id, method)``; for each metric column, drops rows whose
    ``<metric>_undefined`` flag is True (an undefined metric is not aggregated),
    and reports mean/median/sd plus ``n_replications`` (the count of defined
    values) and ``n_excluded_failures`` (replications dropped from this
    config/method because of a failure, Req 16.7).
    """
    if not raw_rows:
        return []
    df = pd.DataFrame(list(raw_rows))
    out: list[dict[str, Any]] = []
    for (config_id, method), group in df.groupby(["config_id", "method"], sort=False):
        excluded = int(n_excluded.get((str(config_id), str(method)), 0))
        for metric in metric_cols:
            if metric not in group.columns:
                continue
            flag_col = f"{metric}_undefined"
            if flag_col in group.columns:
                defined = group[group[flag_col] != True]  # noqa: E712
            else:
                defined = group
            values = pd.to_numeric(defined[metric], errors="coerce").dropna()
            n = int(len(values))
            out.append(
                {
                    "config_id": str(config_id),
                    "method": str(method),
                    "metric": metric,
                    "mean": float(values.mean()) if n else math.nan,
                    "median": float(values.median()) if n else math.nan,
                    "sd": float(values.std(ddof=1)) if n > 1 else math.nan,
                    "n_replications": n,
                    "n_excluded_failures": excluded,
                }
            )
    return out


def _excluded_counts(
    failures: FailureLog, run_configs: Sequence[RunConfig], before_count: int
) -> dict[tuple[str, str], int]:
    """Count failures added during this experiment per ``(config_id, method)``.

    Only the failures appended since ``before_count`` belong to this experiment;
    they feed the ``n_excluded_failures`` column (Req 16.7).
    """
    counts: dict[tuple[str, str], int] = {}
    for row in failures._rows[before_count:]:
        key = (str(row["config_id"]), str(row["method"]))
        counts[key] = counts.get(key, 0) + 1
    return counts


# ===========================================================================
# Writing result files + manifests
# ===========================================================================
def _solver_block_for(config: Config) -> dict[str, Any]:
    """CP-SAT time limits and worker count of a B5 run (manifest ``solver``, V3.A12)."""
    return {
        "cpsat_max_time_s": float(config.cpsat_max_time_s),
        "cpsat_max_deterministic_time": float(config.cpsat_max_deterministic_time),
        "cpsat_num_workers": int(config.cpsat_num_workers),
    }


def _solver_block(run_configs: Sequence[RunConfig]) -> Optional[dict[str, Any]]:
    """The manifest ``solver`` block: CP-SAT settings if any run calls B5, else None."""
    for rc in run_configs:
        if "B5" in rc.methods:
            return _solver_block_for(rc.config)
    return None


def _region_of(run_configs: Sequence[RunConfig]) -> Optional[str]:
    """The placement region of a run's scenario, or None when no run is given."""
    return run_configs[0].scenario.region if run_configs else None


def _write_raw(
    rows: Sequence[Mapping[str, Any]],
    results_dir: Path,
    base_name: str,
    *,
    seeds: Sequence[int],
    config: Any = None,
    solver: Optional[Mapping[str, Any]] = None,
    grids: Optional[Mapping[str, Any]] = None,
    sources: Sequence[Path] = (),
    run_configs: Sequence[RunConfig] = (),
) -> Path:
    """Write ``<base>_raw.csv`` with every RAW column, then its Manifest (Req 16.2).

    ``run_configs`` are the configurations whose rows fill the CSV. They set the
    manifest ``solver`` block (CP-SAT limits when B5 runs) and ``region``.
    """
    path = Path(results_dir) / f"{base_name}_raw.csv"
    df = pd.DataFrame(list(rows), columns=list(RAW_COLUMNS))
    df.to_csv(path, index=False)
    write_manifest(
        path,
        config=config,
        seeds=list(seeds),
        solver=solver if solver is not None else _solver_block(run_configs),
        grids=grids,
        sources=[str(s) for s in sources],
        region=_region_of(run_configs),
    )
    return path


def _write_agg(
    agg_rows: Sequence[Mapping[str, Any]],
    results_dir: Path,
    base_name: str,
    *,
    seeds: Sequence[int],
    source_csv: Path,
    run_configs: Sequence[RunConfig] = (),
) -> Path:
    """Write ``<base>_agg.csv`` and its Manifest citing the raw CSV (Req 16.2, 16.7)."""
    path = Path(results_dir) / f"{base_name}_agg.csv"
    df = pd.DataFrame(list(agg_rows), columns=list(AGG_COLUMNS))
    df.to_csv(path, index=False)
    write_manifest(
        path,
        seeds=list(seeds),
        sources=[str(source_csv)],
        solver=_solver_block(run_configs),
        region=_region_of(run_configs),
    )
    return path


# ===========================================================================
# Entry points for run_all (task 25.4)
# ===========================================================================
def run_experiment(
    config_path: str | Path,
    results_dir: str | Path,
    *,
    failures: FailureLog,
    per_run_timeout_s: float,
) -> list[Path]:
    """Run a standard experiment config (E1-E5, E7, scenarios A-H use this shape).

    Handles the ``plain``, ``sweep``, and ``sizes`` kinds plus E1's optional
    ``[small_instance]`` block and E7's ``[static]``/``[dynamic]`` split. Returns
    the result files written (raw CSV + agg CSV); their Manifests are written
    alongside. E6 (``sizes``) applies the >= 90 of 100 keep rule (Req 13.6). The
    reduction, scalability, alpha, beta, and gamma studies have their own entry
    points below.
    """
    ec = load_config(config_path)
    if ec.experiment_id in RETIRED_CONFIG_IDS:
        raise ConfigError(
            f"config id {ec.experiment_id!r} is retired: this study is retired "
            f"(design D26, task V3.A10) and cannot run ({ec.path})"
        )
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if ec.kind == "sizes":
        return _run_e6(ec, results_dir, failures, per_run_timeout_s)
    if "static" in ec.raw or "dynamic" in ec.raw:
        return _run_e7(ec, results_dir, failures, per_run_timeout_s)

    run_configs = _resolve_run_configs(ec)
    # E1's small-instance block adds B5 on a dedicated small configuration.
    run_configs += _resolve_small_instance(ec)

    exact_results, exact_files = _collect_exact_results(
        run_configs, results_dir, failures, per_run_timeout_s
    )

    before = failures.row_count
    rows = _run_batch(
        run_configs,
        results_dir=results_dir,
        failures=failures,
        per_run_timeout_s=per_run_timeout_s,
        exact_results=exact_results,
    )
    excluded = _excluded_counts(failures, run_configs, before)

    base_name = ec.experiment_id.lower()
    seeds = run_configs[0].seeds if run_configs else ()
    raw_path = _write_raw(
        rows,
        results_dir,
        base_name,
        seeds=seeds,
        config=ec.raw,
        sources=[ec.path],
        run_configs=run_configs,
    )
    metric_cols = _metric_cols_for(run_configs)
    agg_rows = _aggregate(rows, metric_cols, n_excluded=excluded)
    agg_path = _write_agg(
        agg_rows, results_dir, base_name, seeds=seeds, source_csv=raw_path,
        run_configs=run_configs,
    )
    return [raw_path, agg_path] + list(exact_files)


def _metric_cols_for(run_configs: Sequence[RunConfig]) -> tuple[str, ...]:
    """Pick the aggregation metric columns matching the run kind."""
    if any(rc.simulate for rc in run_configs):
        return _DYNAMIC_AGG_METRICS
    if any(rc.weighted_variant for rc in run_configs):
        return _WEIGHTED_AGG_METRICS
    return _STATIC_AGG_METRICS


def _resolve_run_configs(ec: ExperimentConfig) -> list[RunConfig]:
    """Expand an experiment config into one RunConfig per sweep point / plain run."""
    tables = _merged_tables(ec)
    run_table = tables["run"]
    seeds = _seed_list(run_table)
    methods = tuple(str(m) for m in run_table.get("methods", []))
    simulate = bool(ec.raw.get("simulate", False))

    sim_present = "sim" in tables and tables["sim"]
    sweeps = ec.raw.get("sweep")

    base_scenario_tbl = tables["scenario"]
    base_config_tbl = tables["config"]
    base_sim_tbl = tables["sim"] if sim_present else None

    run_configs: list[RunConfig] = []
    if sweeps:
        field_name = str(sweeps["field"])
        for value in sweeps["values"]:
            local = {
                "scenario": dict(base_scenario_tbl),
                "config": dict(base_config_tbl),
                "sim": dict(base_sim_tbl) if base_sim_tbl is not None else {},
            }
            _set_dotted(local, field_name, value)
            cfg_id = f"{ec.experiment_id}_{field_name.split('.')[-1]}={value}"
            run_configs.append(
                _make_run_config(
                    ec.experiment_id,
                    cfg_id,
                    local["scenario"],
                    local["config"],
                    methods,
                    seeds,
                    simulate,
                    local["sim"] if simulate else None,
                )
            )
    else:
        run_configs.append(
            _make_run_config(
                ec.experiment_id,
                ec.experiment_id,
                base_scenario_tbl,
                base_config_tbl,
                methods,
                seeds,
                simulate,
                base_sim_tbl if simulate else None,
            )
        )
    return run_configs


def _make_run_config(
    experiment: str,
    config_id: str,
    scenario_tbl: Mapping[str, Any],
    config_tbl: Mapping[str, Any],
    methods: Sequence[str],
    seeds: Sequence[int],
    simulate: bool,
    sim_tbl: Optional[Mapping[str, Any]],
    *,
    weighted_variant: bool = False,
    exact_method: Optional[str] = None,
) -> RunConfig:
    """Assemble a :class:`RunConfig` from merged tables (seed 0 config placeholder).

    The engine Config is rebuilt per-seed inside the worker, so the Config stored
    here uses the first seed only as a representative (its CP-SAT/cost fields are
    seed-independent; the Generator uses the per-seed value directly).
    """
    scenario = _scenario_from(scenario_tbl)
    seed0 = seeds[0] if seeds else 0
    config = _config_from(config_tbl, seed0)
    sim_params = _sim_from(sim_tbl) if (simulate and sim_tbl) else None
    return RunConfig(
        experiment=experiment,
        config_id=config_id,
        scenario=scenario,
        config=config,
        methods=tuple(methods),
        seeds=tuple(seeds),
        simulate=simulate,
        sim_params=sim_params,
        exact_method=exact_method,
        weighted_variant=weighted_variant,
    )


def _resolve_small_instance(ec: ExperimentConfig) -> list[RunConfig]:
    """Resolve E1's ``[small_instance]`` B5 configuration, if present (Req 13.1)."""
    small = ec.raw.get("small_instance")
    if not small:
        return []
    tables = _merged_tables(ec)
    seeds = _seed_list(tables["run"])
    scenario_tbl = _deep_merge(tables["scenario"], small.get("scenario", {}))
    config_tbl = dict(tables["config"])
    methods = tuple(str(m) for m in small.get("methods", tables["run"].get("methods", [])))
    return [
        _make_run_config(
            ec.experiment_id,
            f"{ec.experiment_id}_small",
            scenario_tbl,
            config_tbl,
            methods,
            seeds,
            False,
            None,
            exact_method="B5",
        )
    ]


def _collect_exact_results(
    run_configs: Sequence[RunConfig],
    results_dir: Path,
    failures: FailureLog,
    per_run_timeout_s: float,
) -> tuple[dict[tuple[str, int], Any], list[Path]]:
    """Pre-run B5 per (config, seed) where an exact comparison is needed (Req 9.5).

    For any configuration whose ``exact_method`` is B5, run B5 first and keep its
    Evaluator result (only when marked exact) keyed by ``(config_id, seed)`` so
    the other methods' rows can report the formation/quality gaps. A B5 that is
    not exact leaves the gaps undefined for that seed (Req 9.5); a failed B5 is
    logged (Req 9.9). Returns the exact-result map and any files written (none
    here; B5's rows are part of the main batch).
    """
    exact: dict[tuple[str, int], Any] = {}
    for rc in run_configs:
        if rc.exact_method != "B5" or "B5" not in rc.methods:
            continue
        for seed in rc.seeds:
            try:
                repl = _run_static_replication(
                    rc.scenario, rc.config, seed, "B5", None, False
                )
            except Exception:
                # A worker-style error here is handled when B5 runs in the main
                # batch; skip exact comparison for this seed.
                continue
            if repl.info.get("exact_label") == "exact":
                # Rebuild the EvaluationResult so the gaps use the true exact
                # objective. Re-run through the Evaluator deterministically.
                exact[(rc.config_id, seed)] = _exact_eval(rc, seed)
    return exact, []


def _exact_eval(rc: RunConfig, seed: int) -> Any:
    """Recompute the B5 exact EvaluationResult for ``(rc, seed)`` (Req 9.5)."""
    inst = gen.generate(seed, rc.scenario)
    exp_inst = Instance(
        players=inst.players, games=inst.games, config=rc.config, metadata=inst.metadata
    )
    graph = build_graph(exp_inst)
    raw, _info = solve_static(exp_inst, graph)
    return evaluate(exp_inst, graph, raw)


# ---------------------------------------------------------------------------
# E6 exact-solver comparison with the >= 90 of 100 keep rule (Req 13.6)
# ---------------------------------------------------------------------------
def _run_e6(
    ec: ExperimentConfig,
    results_dir: Path,
    failures: FailureLog,
    per_run_timeout_s: float,
) -> list[Path]:
    """Run E6 over its sizes, keeping a size only if >= 90 of 100 seeds are exact.

    For each ``[[sizes]]`` entry a configuration runs B5 and Proposed; the size
    is kept only when the Exact_Solver marks at least ``min_exact_fraction`` of
    seeds exact within the time limit (Req 13.6). Dropped sizes are recorded with
    their exact-seed count in ``e6_dropped_sizes.csv`` (with a Manifest). Kept
    sizes' rows go to the raw CSV; the gaps use each seed's exact B5 result.
    """
    tables = _merged_tables(ec)
    seeds = _seed_list(tables["run"])
    methods = tuple(str(m) for m in tables["run"].get("methods", ["B5", "Proposed"]))
    min_fraction = float(ec.raw.get("min_exact_fraction", 0.9))

    kept_rows: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    size_configs: list[RunConfig] = []
    before = failures.row_count

    for size in ec.raw["sizes"]:
        scenario_tbl = _deep_merge(
            tables["scenario"],
            {"n_players": int(size["n_players"]), "n_games": int(size["n_games"])},
        )
        config_tbl = dict(tables["config"])
        cfg_id = f"{ec.experiment_id}_{size['n_players']}x{size['n_games']}"
        rc = _make_run_config(
            ec.experiment_id, cfg_id, scenario_tbl, config_tbl, methods, seeds,
            False, None, exact_method="B5",
        )
        size_configs.append(rc)

        # Pass 1: run B5 on every seed, collect exact results and count exacts.
        exact_map: dict[tuple[str, int], Any] = {}
        n_exact = 0
        for seed in rc.seeds:
            repl = _execute_one(
                rc, "B5", seed, None,
                per_run_timeout_s=per_run_timeout_s, failures=failures,
            )
            if repl is None:
                continue
            label = repl.info.get("exact_label")
            if label == "exact":
                n_exact += 1
                exact_map[(cfg_id, seed)] = _exact_eval(rc, seed)
            elif label == "failed":
                failures.add(
                    experiment=ec.experiment_id, config_id=cfg_id, method="B5",
                    seed=seed, failure_type="solver_failed",
                    description="B5 marked failed in E6 exact check",
                )

        keep = n_exact >= math.ceil(min_fraction * len(rc.seeds))
        if not keep:
            dropped.append(
                {
                    "config_id": cfg_id,
                    "n_players": int(size["n_players"]),
                    "n_games": int(size["n_games"]),
                    "n_exact": n_exact,
                    "n_seeds": len(rc.seeds),
                    "min_required": math.ceil(min_fraction * len(rc.seeds)),
                }
            )
            continue

        # Pass 2: run B5 + Proposed rows for the kept size with the gaps.
        size_rows = _run_batch(
            [rc],
            results_dir=results_dir,
            failures=failures,
            per_run_timeout_s=per_run_timeout_s,
            exact_results=exact_map,
        )
        kept_rows.extend(size_rows)

    base_name = ec.experiment_id.lower()
    excluded = _excluded_counts(failures, [], before)
    raw_path = _write_raw(
        kept_rows, results_dir, base_name, seeds=seeds, config=ec.raw, sources=[ec.path],
        run_configs=size_configs,
    )
    agg_rows = _aggregate(
        kept_rows,
        ("formation_gap", "quality_gap", "formation_rate", "fill_rate", "runtime_s"),
        n_excluded=excluded,
    )
    agg_path = _write_agg(
        agg_rows, results_dir, base_name, seeds=seeds, source_csv=raw_path,
        run_configs=size_configs,
    )

    # Dropped-sizes record (Req 13.6).
    dropped_path = Path(results_dir) / "e6_dropped_sizes.csv"
    pd.DataFrame(
        dropped,
        columns=["config_id", "n_players", "n_games", "n_exact", "n_seeds", "min_required"],
    ).to_csv(dropped_path, index=False)
    write_manifest(
        dropped_path,
        seeds=list(seeds),
        sources=[str(ec.path)],
        solver=_solver_block(size_configs),
        region=_region_of(size_configs),
    )
    return [raw_path, agg_path, dropped_path]


# ---------------------------------------------------------------------------
# E7 ablation (static variants + dynamic variants) (Req 13.7, 13.14)
# ---------------------------------------------------------------------------
def _run_e7(
    ec: ExperimentConfig,
    results_dir: Path,
    failures: FailureLog,
    per_run_timeout_s: float,
) -> list[Path]:
    """Run E7: the full Proposed plus its five ablation variants (Req 13.7).

    The ``[static]`` block runs Proposed and the three static ablations statically
    (ablation flags carried via the method id into Config.ablation). The
    ``[dynamic]`` block runs Proposed and the two dynamic ablations through the
    Simulator so each variant sees the same event stream per seed (Req 13.14).
    Both write to one E7 raw CSV.
    """
    tables = _merged_tables(ec)
    seeds = _seed_list(tables["run"])
    run_configs: list[RunConfig] = []

    static_blk = ec.raw.get("static")
    if static_blk:
        methods = tuple(str(m) for m in static_blk["methods"])
        run_configs.append(
            _make_run_config(
                ec.experiment_id, f"{ec.experiment_id}_static",
                tables["scenario"], tables["config"], methods, seeds, False, None,
            )
        )

    dynamic_blk = ec.raw.get("dynamic")
    if dynamic_blk:
        methods = tuple(str(m) for m in dynamic_blk["methods"])
        dyn_config_tbl = _deep_merge(tables["config"], dynamic_blk.get("config", {}))
        sim_tbl = _deep_merge(tables.get("sim", {}), dynamic_blk.get("sim", {}))
        run_configs.append(
            _make_run_config(
                ec.experiment_id, f"{ec.experiment_id}_dynamic",
                tables["scenario"], dyn_config_tbl, methods, seeds, True, sim_tbl,
            )
        )

    before = failures.row_count
    rows = _run_batch(
        run_configs, results_dir=results_dir, failures=failures,
        per_run_timeout_s=per_run_timeout_s,
    )
    excluded = _excluded_counts(failures, run_configs, before)
    base_name = ec.experiment_id.lower()
    raw_path = _write_raw(
        rows, results_dir, base_name, seeds=seeds, config=ec.raw, sources=[ec.path],
        run_configs=run_configs,
    )
    # E7 mixes static and dynamic metrics; aggregate both sets (undefined ones
    # are dropped per metric automatically).
    agg_rows = _aggregate(
        rows, _STATIC_AGG_METRICS + _DYNAMIC_AGG_METRICS, n_excluded=excluded
    )
    agg_path = _write_agg(
        agg_rows, results_dir, base_name, seeds=seeds, source_csv=raw_path,
        run_configs=run_configs,
    )
    return [raw_path, agg_path]


# ---------------------------------------------------------------------------
# Scenarios A-H (Req 13.8)
# ---------------------------------------------------------------------------
def run_scenarios(
    scenarios_path: str | Path,
    results_dir: str | Path,
    *,
    failures: FailureLog,
    per_run_timeout_s: float,
    only: Optional[Iterable[str]] = None,
) -> list[Path]:
    """Run scenarios A-H from the scenarios config file (Req 13.8).

    Each top-level table (``[A]`` .. ``[H]``) is a mini experiment config with its
    own ``base``, ``[X.run]``, ``[X.scenario]``/``[X.config]``/``[X.sim]`` and an
    optional ``[X.sweep]``. ``only`` restricts to a subset of scenario names.
    Each scenario writes its own ``scenario_<name>_raw.csv`` and agg CSV with a
    Manifest copying the scenario's full parameter set (Req 13.8).
    """
    scenarios_path = Path(scenarios_path)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    doc = _read_toml(scenarios_path)
    only_set = {s.upper() for s in only} if only is not None else None

    written: list[Path] = []
    for name, blk in doc.items():
        if not isinstance(blk, Mapping) or "run" not in blk:
            continue
        if only_set is not None and name.upper() not in only_set:
            continue
        # Build a synthetic ExperimentConfig per scenario so the standard
        # sweep/plain machinery applies.
        base_name = str(blk.get("base", "baseline"))
        base = _read_toml(scenarios_path.parent / f"{base_name}.toml")
        synthetic = dict(blk)
        synthetic.setdefault("id", f"scenario_{name}")
        ec = ExperimentConfig(
            experiment_id=f"scenario_{name}",
            kind=_classify(synthetic),
            raw=synthetic,
            base=base,
            path=scenarios_path,
        )
        run_configs = _resolve_run_configs(ec)
        before = failures.row_count
        rows = _run_batch(
            run_configs, results_dir=results_dir, failures=failures,
            per_run_timeout_s=per_run_timeout_s,
        )
        excluded = _excluded_counts(failures, run_configs, before)
        bname = ec.experiment_id.lower()
        seeds = run_configs[0].seeds if run_configs else ()
        raw_path = _write_raw(
            rows, results_dir, bname, seeds=seeds, config=synthetic, sources=[scenarios_path],
            run_configs=run_configs,
        )
        agg_rows = _aggregate(rows, _metric_cols_for(run_configs), n_excluded=excluded)
        agg_path = _write_agg(
            agg_rows, results_dir, bname, seeds=seeds, source_csv=raw_path,
            run_configs=run_configs,
        )
        written += [raw_path, agg_path]
    return written


# ---------------------------------------------------------------------------
# Alpha sweep (Req 14.1(i))
# ---------------------------------------------------------------------------
def run_alpha_sweep(
    config_path: str | Path,
    results_dir: str | Path,
    *,
    failures: FailureLog,
    per_run_timeout_s: float,
) -> list[Path]:
    """Run the alpha sweep: Proposed_Static (lexicographic) over the alpha grid.

    The alpha sweep is a plain ``[sweep]`` on ``config.alpha`` with a single
    method (Proposed), so it reuses :func:`run_experiment`'s sweep machinery but
    records the alpha grid in the Manifest ``grids`` block (Req 14.7).
    """
    ec = load_config(config_path)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    run_configs = _resolve_run_configs(ec)
    before = failures.row_count
    rows = _run_batch(
        run_configs, results_dir=results_dir, failures=failures,
        per_run_timeout_s=per_run_timeout_s,
    )
    excluded = _excluded_counts(failures, run_configs, before)
    seeds = run_configs[0].seeds if run_configs else ()
    grids = {"alpha": ec.raw.get("sweep", {}).get("values", [])}
    raw_path = _write_raw(
        rows, results_dir, "alpha", seeds=seeds, config=ec.raw, grids=grids, sources=[ec.path],
        run_configs=run_configs,
    )
    agg_rows = _aggregate(
        rows,
        ("formation_rate", "fill_rate", "mean_distance_mi", "mean_temporal"),
        n_excluded=excluded,
    )
    agg_path = _write_agg(
        agg_rows, results_dir, "alpha", seeds=seeds, source_csv=raw_path,
        run_configs=run_configs,
    )
    return [raw_path, agg_path]


# ---------------------------------------------------------------------------
# Beta Weighted_Variant study (Req 14.1(ii))
# ---------------------------------------------------------------------------
def run_beta_study(
    config_path: str | Path,
    results_dir: str | Path,
    *,
    failures: FailureLog,
    per_run_timeout_s: float,
) -> list[Path]:
    """Run the beta sensitivity study: B5 Weighted_Variant over alpha x beta.

    Each ``(alpha, beta)`` cell is one configuration solved by B5's
    single-solve Weighted_Variant on the Small_Instance (Req 9.12, 14.1(ii)),
    with the shared seed list (paired design, Req 14.7). Rows carry the Z_beta
    objective and its alpha/beta cell id. The alpha and beta grids go into the
    Manifest ``grids`` block.
    """
    ec = load_config(config_path)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    tables = _merged_tables(ec)
    seeds = _seed_list(tables["run"])

    grid = ec.raw["grid"]
    alphas = list(grid["alpha"])
    betas = list(grid["beta"])
    small = ec.raw.get("small_instance", {})
    scenario_tbl = _deep_merge(
        tables["scenario"],
        {k: v for k, v in small.items() if k in ("n_players", "n_games")},
    )

    run_configs: list[RunConfig] = []
    for a, b in itertools.product(alphas, betas):
        config_tbl = _deep_merge(
            tables["config"],
            {"alpha": float(a), "beta": float(b), "encoding": "weighted_variant"},
        )
        cfg_id = f"{ec.experiment_id}_a={a}_b={b}"
        run_configs.append(
            _make_run_config(
                ec.experiment_id, cfg_id, scenario_tbl, config_tbl, ("B5",),
                seeds, False, None, weighted_variant=True,
            )
        )

    before = failures.row_count
    rows = _run_batch(
        run_configs, results_dir=results_dir, failures=failures,
        per_run_timeout_s=per_run_timeout_s,
    )
    excluded = _excluded_counts(failures, run_configs, before)
    grids = {"alpha": alphas, "beta": betas}
    raw_path = _write_raw(
        rows, results_dir, "beta", seeds=seeds, config=ec.raw, grids=grids, sources=[ec.path],
        run_configs=run_configs,
    )
    agg_rows = _aggregate(rows, _WEIGHTED_AGG_METRICS, n_excluded=excluded)
    agg_path = _write_agg(
        agg_rows, results_dir, "beta", seeds=seeds, source_csv=raw_path,
        run_configs=run_configs,
    )
    return [raw_path, agg_path]


# ---------------------------------------------------------------------------
# Gamma sweep (Req 14.2)
# ---------------------------------------------------------------------------
def run_gamma_sweep(
    config_path: str | Path,
    results_dir: str | Path,
    *,
    failures: FailureLog,
    per_run_timeout_s: float,
) -> list[Path]:
    """Run the gamma sweep: Proposed_Dynamic through the Simulator at fixed p.

    A ``[sweep]`` on ``config.gamma`` with ``simulate = true`` and a single
    method (Proposed), run per gamma with the shared seed list (Req 14.2, 14.7).
    Rows carry the dynamic recovery/churn/reassignment metrics; the gamma grid
    goes into the Manifest.
    """
    ec = load_config(config_path)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    run_configs = _resolve_run_configs(ec)
    before = failures.row_count
    rows = _run_batch(
        run_configs, results_dir=results_dir, failures=failures,
        per_run_timeout_s=per_run_timeout_s,
    )
    excluded = _excluded_counts(failures, run_configs, before)
    seeds = run_configs[0].seeds if run_configs else ()
    grids = {"gamma": ec.raw.get("sweep", {}).get("values", [])}
    raw_path = _write_raw(
        rows, results_dir, "gamma", seeds=seeds, config=ec.raw, grids=grids, sources=[ec.path],
        run_configs=run_configs,
    )
    agg_rows = _aggregate(rows, _DYNAMIC_AGG_METRICS, n_excluded=excluded)
    agg_path = _write_agg(
        agg_rows, results_dir, "gamma", seeds=seeds, source_csv=raw_path,
        run_configs=run_configs,
    )
    return [raw_path, agg_path]


# ---------------------------------------------------------------------------
# Scalability with doubling extension (Req 14.3, 14.4, 14.6)
# ---------------------------------------------------------------------------
def run_scalability(
    config_path: str | Path,
    results_dir: str | Path,
    *,
    failures: FailureLog,
    per_run_timeout_s: Optional[float] = None,
) -> list[Path]:
    """Run the scalability study over players x games with the doubling extension.

    Runs B1-B4 + Proposed_Static over the full ``players x games`` grid with the
    shared seed list (paired design, Req 14.3, 14.7). Then it extends beyond 1000
    players by doubling, stopping when any run at a step times out or the
    cumulative runtime exceeds the total budget, and records the largest
    fully-completed size and per-size timeout counts (Req 14.4, 14.6). The
    per-run time limit is the config's ``[limits].per_run_time_limit_s`` (an
    explicit ``per_run_timeout_s`` argument overrides it, used by the fast test).
    """
    ec = load_config(config_path)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    tables = _merged_tables(ec)
    seeds = _seed_list(tables["run"])
    methods = tuple(str(m) for m in tables["run"].get("methods", []))
    grid = ec.raw["grid"]
    players_grid = [int(p) for p in grid["players"]]
    games_grid = [int(g) for g in grid["games"]]

    limits = ec.raw.get("limits", {})
    per_run_limit = (
        float(per_run_timeout_s)
        if per_run_timeout_s is not None
        else float(limits.get("per_run_time_limit_s", 300.0))
    )
    total_budget = float(limits.get("total_budget_s", math.inf))

    # V3.8 extension switch (CTO decision, 2026-11-14): [extension].enabled = false
    # skips the doubling extension and runs only the base grid. Absent or true keeps
    # the default behaviour. The smoke runner sets it to false in its temporary copy
    # only. Checked here, before the base grid runs, so a bad value fails fast.
    extension_enabled = ec.raw.get("extension", {}).get("enabled", True)
    if not isinstance(extension_enabled, bool):
        raise ConfigError(
            f"[extension].enabled must be a boolean, got {extension_enabled!r}"
        )

    rows: list[dict[str, Any]] = []
    timeout_counts: dict[str, int] = {}
    before = failures.row_count

    # The total budget is enforced in WALL-CLOCK time, checked before EVERY
    # single Replication (not just between sizes). A large size is 5 methods x
    # >=30 seeds, each able to burn the full per-run limit, so a between-sizes
    # check alone could overrun the cap by many hours (observed: a 4h cap ran
    # ~7h). ``_budget_start`` anchors the clock at the first Replication.
    _budget_start: Optional[float] = None

    def _budget_exhausted() -> bool:
        if _budget_start is None or math.isinf(total_budget):
            return False
        return (time.monotonic() - _budget_start) > total_budget

    total_sizes = len(players_grid) * len(games_grid)
    sized_configs: list[RunConfig] = []

    def _one_size(
        n_players: int, n_games: int, label: str
    ) -> tuple[list[dict[str, Any]], int, bool]:
        """Run one players x games size seed-by-seed with a per-Replication budget
        check and progress printing. Returns (rows, n_timeouts, budget_hit)."""
        nonlocal _budget_start
        scenario_tbl = _deep_merge(
            tables["scenario"], {"n_players": n_players, "n_games": n_games}
        )
        cfg_id = f"{ec.experiment_id}_{n_players}x{n_games}"
        rc = _make_run_config(
            ec.experiment_id, cfg_id, scenario_tbl, dict(tables["config"]),
            methods, seeds, False, None,
        )
        sized_configs.append(rc)
        size_rows: list[dict[str, Any]] = []
        before_f = failures.row_count
        budget_hit = False
        print(
            f"[scalability] {label}: size {n_players}x{n_games} "
            f"({len(methods)} methods x {len(seeds)} seeds) starting",
            flush=True,
        )
        for method in rc.methods:
            for seed in rc.seeds:
                if _budget_exhausted():
                    budget_hit = True
                    break
                if _budget_start is None:
                    _budget_start = time.monotonic()
                repl = _execute_one(
                    rc, method, seed, None,
                    per_run_timeout_s=per_run_limit, failures=failures,
                )
                if repl is None:
                    continue
                before_feas = failures.row_count
                _check_feasibility_or_abort(
                    repl, experiment=rc.experiment, config_id=rc.config_id,
                    method=method, seed=seed, failures=failures,
                    results_dir=results_dir,
                )
                if failures.row_count > before_feas:
                    continue
                size_rows.append(
                    _fill_row(_blank_row(rc.experiment, rc.config_id, method, seed), repl)
                )
            if budget_hit:
                break
        n_timeouts = sum(
            1 for r in failures._rows[before_f:] if r["failure_type"] == "timeout"
        )
        elapsed = 0.0 if _budget_start is None else (time.monotonic() - _budget_start)
        print(
            f"[scalability] {label}: size {n_players}x{n_games} done "
            f"({len(size_rows)} rows, {n_timeouts} timeouts, "
            f"{elapsed/60:.1f} min of {total_budget/60:.0f} min budget used)",
            flush=True,
        )
        return size_rows, n_timeouts, budget_hit

    # --- Base grid (full cross product). ---
    base_truncated = False
    for i, (n_players, n_games) in enumerate(
        itertools.product(players_grid, games_grid), start=1
    ):
        if _budget_exhausted():
            print(
                f"[scalability] total budget ({total_budget/60:.0f} min) reached; "
                f"stopping base grid after {i-1}/{total_sizes} sizes.",
                flush=True,
            )
            base_truncated = True
            break
        label = f"base {i}/{total_sizes}"
        size_rows, n_timeouts, budget_hit = _one_size(n_players, n_games, label)
        rows.extend(size_rows)
        timeout_counts[f"{n_players}x{n_games}"] = n_timeouts
        if budget_hit:
            base_truncated = True
            break

    # --- Doubling extension beyond 1000 players (Req 14.4). ---
    ext = ec.raw.get("extension", {})
    ext_games = int(ext.get("game_count", max(games_grid)))
    n_players = int(ext.get("start_players", max(players_grid) * 2))
    largest_complete = (max(players_grid), max(games_grid))
    while extension_enabled and not base_truncated:
        if _budget_exhausted():
            print(
                f"[scalability] total budget reached; stopping extension.",
                flush=True,
            )
            break
        size_rows, n_timeouts, budget_hit = _one_size(
            n_players, ext_games, f"extension {n_players}x{ext_games}"
        )
        rows.extend(size_rows)
        timeout_counts[f"{n_players}x{ext_games}"] = n_timeouts
        if budget_hit:
            break
        if n_timeouts > 0:
            # A run at this step exceeded the per-run limit: stop extending and
            # do not advance the "largest complete" size (Req 14.4).
            break
        largest_complete = (n_players, ext_games)
        n_players *= 2

    excluded = _excluded_counts(failures, [], before)
    raw_path = _write_raw(
        rows, results_dir, "scalability", seeds=seeds, config=ec.raw,
        grids={"players": players_grid, "games": games_grid}, sources=[ec.path],
        run_configs=sized_configs,
    )
    agg_rows = _aggregate(
        rows, ("runtime_s", "formation_rate", "fill_rate"), n_excluded=excluded
    )
    agg_path = _write_agg(
        agg_rows, results_dir, "scalability", seeds=seeds, source_csv=raw_path,
        run_configs=sized_configs,
    )

    # Extension summary: largest fully-completed size + per-size timeout counts.
    summary_path = Path(results_dir) / "scalability_extension.csv"
    summary_rows = [
        {
            "size": size,
            "n_timeouts": count,
            "largest_complete_players": largest_complete[0],
            "largest_complete_games": largest_complete[1],
        }
        for size, count in timeout_counts.items()
    ]
    pd.DataFrame(
        summary_rows,
        columns=[
            "size",
            "n_timeouts",
            "largest_complete_players",
            "largest_complete_games",
        ],
    ).to_csv(summary_path, index=False)
    write_manifest(
        summary_path,
        seeds=list(seeds),
        sources=[str(ec.path)],
        grids={"players": players_grid, "games": games_grid},
        solver=_solver_block(sized_configs),
        region=_region_of(sized_configs),
    )
    return [raw_path, agg_path, summary_path]


# ---------------------------------------------------------------------------
# Reduction check (Req 17.7)
# ---------------------------------------------------------------------------
def run_reduction_check(
    config_path: str | Path,
    results_dir: str | Path,
    *,
    failures: FailureLog,
    per_run_timeout_s: float,
) -> list[Path]:
    """Run the 3DM reduction check and write the complexity-evidence CSV (Req 17.7).

    For each checked 3DM instance (the fixed fixtures plus random instances per
    ``q``), reduce it with :func:`engine.reduction.reduce_3dm`, solve exactly with
    B5 over the explicit-edge Instance, and compare the exact Formed_Game count to
    an independent brute-force perfect-matching search. One CSV row per instance
    carries ``q, m, brute_force_perfect, exact_formed, exact_status, agree``
    (Req 17.7). A B5 result not marked exact is a disagreement row (and a
    ``solver_failed`` failures row), never a silent discard (Req 17.2).
    """
    ec = load_config(config_path)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    tables = _merged_tables(ec)
    check = ec.raw.get("check", {})
    q_values = [int(q) for q in check.get("q_values", [1, 2, 3, 4])]
    n_random = int(check.get("n_random_per_q", 10))
    rng_seed = int(check.get("rng_seed", 0))
    config = _config_from(tables["config"], tables["run"].get("seed0", 0))

    import numpy as np

    rng = np.random.default_rng(rng_seed)
    instances = _build_3dm_instances(q_values, n_random, rng)

    rows: list[dict[str, Any]] = []
    for (x, y, z, triples) in instances:
        m = len(triples)
        q = len(x)
        bf_perfect = _has_perfect_matching(x, y, z, triples)
        result = reduce_3dm(x, y, z, triples, config)
        graph = build_graph(result.instance)
        raw, info = solve_static(result.instance, graph)
        label = info.get("label")
        if label == "exact":
            ev = evaluate(result.instance, graph, raw)
            exact_formed = len(ev.formed)
            # Agreement: a perfect matching iff exactly q games formed (Req 17.2).
            agree = bool(bf_perfect) == (exact_formed == q)
        else:
            exact_formed = ""
            agree = False
            failures.add(
                experiment=ec.experiment_id, config_id=ec.experiment_id, method="B5",
                seed=0, failure_type="solver_failed",
                description=f"B5 not exact on 3DM q={q} m={m}: status {info.get('status')!r}",
            )
        rows.append(
            {
                "q": q,
                "m": m,
                "brute_force_perfect": bool(bf_perfect),
                "exact_formed": exact_formed,
                "exact_status": label,
                "agree": agree,
            }
        )

    path = Path(results_dir) / "reduction_3dm.csv"
    pd.DataFrame(rows, columns=list(REDUCTION_COLUMNS)).to_csv(path, index=False)
    write_manifest(
        path,
        config=ec.raw,
        sources=[str(ec.path)],
        solver=_solver_block_for(config),
    )
    return [path]


def _build_3dm_instances(q_values, n_random, rng):
    """Build 3DM instances: a perfect+non-perfect fixture per q plus random ones.

    Mirrors the Stage 3 property fixture rule (Req 17.2): for each q in
    ``q_values`` include at least one instance with a perfect matching and one
    without, then ``n_random`` additional random instances with 1 <= |M| <= 3q.
    Each instance is ``(x, y, z, triples)`` with prefixed, disjoint ids.
    """
    out = []
    for q in q_values:
        x = [f"x{i}" for i in range(q)]
        y = [f"y{i}" for i in range(q)]
        z = [f"z{i}" for i in range(q)]
        all_triples = [(a, b, c) for a in x for b in y for c in z]

        # Perfect-matching fixture: the diagonal triples (x_i, y_i, z_i).
        perfect = [(x[i], y[i], z[i]) for i in range(q)]
        out.append((x, y, z, perfect))

        # Non-perfect fixture: a single triple when q > 1 (cannot cover all).
        if q > 1:
            out.append((x, y, z, [all_triples[0]]))
        else:
            # q == 1: a single triple IS perfect; the empty-matching case cannot
            # exist with |M| >= 1, so use the only non-perfect option: none.
            # |M| >= 1 is required, so for q=1 the only instance is perfect;
            # skip adding a redundant non-perfect fixture.
            pass

        # Random instances: sample a non-empty subset of the product, |M| <= 3q.
        max_m = min(3 * q, len(all_triples))
        for _ in range(n_random):
            m = int(rng.integers(1, max_m + 1))
            idx = rng.choice(len(all_triples), size=m, replace=False)
            triples = [all_triples[int(i)] for i in sorted(idx)]
            out.append((x, y, z, triples))
    return out


def _has_perfect_matching(x, y, z, triples) -> bool:
    """Brute-force 3DM perfect-matching test over all q-subsets of M (Req 17.7).

    A perfect matching is a set of ``q`` triples that together cover every
    element of ``X union Y union Z`` exactly once. For the small sizes checked
    (q <= 4, |M| <= 3q <= 12) an exhaustive search over q-subsets is cheap and is
    the independent reference the exact solver is compared against.
    """
    q = len(x)
    if len(triples) < q:
        return False
    targets = (set(x), set(y), set(z))
    for combo in itertools.combinations(triples, q):
        cover_x = {t[0] for t in combo}
        cover_y = {t[1] for t in combo}
        cover_z = {t[2] for t in combo}
        if (
            len(cover_x) == q
            and len(cover_y) == q
            and len(cover_z) == q
            and cover_x == targets[0]
            and cover_y == targets[1]
            and cover_z == targets[2]
        ):
            return True
    return False
