"""S9 run isolation, failure policy, worker execution, and Manifests.

This module is the S9 runner core.  It deliberately does not reuse the v3
exact-comparison orchestration: an exact S9 seed performs exactly one B5
solve in a fresh single-replication worker and that one :class:`B5SolveRecord`
supplies the B5 raw row, status evidence, and exact reference.

Responsibilities
----------------
* unique ``run_id`` directories with ``run.json`` state transitions;
* amendment snapshots and same-freeze, new-run-id-only resume;
* atomic CSV-then-Manifest writes and append-only result paths;
* complete-run/Manifest checks before a run can be marked complete;
* the S9 must-be-feasible policy for every non-B5 id in ``ALL_METHOD_IDS``;
* the S9 :class:`FailureLog`, per-run D38 timeout/worker-error counting,
  failure deduplication, and exit-code behaviour;
* fresh single-replication workers with the inherited 300 s timeout;
* one timed B5 solve per exact seed, with exact/non-exact/failed handling;
* the regression scoring path through unchanged ``evaluate`` and
  ``static_metrics``/``dynamic_metrics``.

No function here edits a frozen v3 artifact, and no output is written outside
the S9 development or Results_V4 roots.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import datetime as _dt
import hashlib
import importlib
import json
import math
import os
import shlex
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import pandas as pd

from engine import (
    Config,
    Instance,
    build_graph,
    dynamic_metrics,
    evaluate,
    get_method,
    static_metrics,
)

from evaluation import generator as gen
from evaluation import runner as v3_runner
from evaluation import simulator as sim
from evaluation.manifest import (
    build_manifest,
    manifest_path_for,
)
from evaluation.runner import (
    AGG_COLUMNS as V3_AGG_COLUMNS,
    FAILURE_COLUMNS as V3_FAILURE_COLUMNS,
    RAW_COLUMNS as V3_RAW_COLUMNS,
    _STATIC_ABLATION_FLAG,
    _blank_row,
    _config_from,
    _fill_row,
    _metric_pairs,
    _peak_rss_mb,
    _scenario_from,
    _sim_from,
    _solver_block_for,
)
from evaluation.s9 import paths as s9_paths
from evaluation.s9 import recovery_audit
from evaluation.s9.analyze_recovery import (
    D31_COMPARATOR,
    RECOVERY_GATE_BY_PLANNED,
    build_lost_game_rows,
    build_matched_pair_outputs,
    build_recovery_reliability,
    build_recovery_summary,
    reconcile_donor_audit,
    recovery_applicability,
    verify_event_stream_hashes,
)
from evaluation.s9.amendment_guard import (
    AMENDMENT_V1_PATH,
    SPEC_DIR,
    Amendment,
    AmendmentBundle,
    AmendmentError,
    AmendmentMissingError,
    ROLLING_SELECTION_FILENAME,
    assert_development_selection_matches,
    assert_no_development_only_ids,
    assert_recovery_config_matches_addendum,
    assert_rolling_selection_ready,
    assert_single_addendum,
    config_requires_recovery_addendum,
    load_v1,
    require_confirmatory_amendment,
    require_development_amendment,
    require_recovery_addendum,
)
from evaluation.s9.config import (
    ALL_METHOD_IDS,
    CANONICAL_CONFIG_IDS,
    DEVELOPMENT_SEEDS,
    S9_CONFIG_DIR,
    S9_METHOD_IDS,
    ROLLING_GRID_METHOD_IDS,
    ROLLING_TUNING_SEEDS,
    S9R_COMPETITOR_CONFIG_IDS,
    S9R_COMPETITOR_DEV_CONFIG_IDS,
    S9R_COMPETITOR_FINAL_CONFIG_IDS,
    S9R_COMPETITOR_TUNING_CONFIG_IDS,
    S9Config,
    S9ConfigError,
    load_s9_config,
    load_stats,
    sha256_file,
)
from evaluation.s9.schemas import (
    EVIDENCE_STATUSES,
    FAMILY_IDS,
    METHOD_ROLES,
    SEARCH_STOP_REASON_COMPLETED,
    S9_AGG_COLUMNS,
    S9_B5_REFERENCE_IDENTITY_COLUMNS,
    S9_CANDIDATE_GATE_COLUMNS,
    S9_DONOR_AUDIT_COLUMNS,
    S9_RECOVERY_SOLVER_EVENT_COLUMNS,
    S9_DONOR_EVENT_COLUMNS,
    S9_DONOR_RECONCILIATION_COLUMNS,
    S9_DONOR_SUMMARY_COLUMNS,
    S9_EXACT_CELL_STATUS_COLUMNS,
    S9_EXACT_DROPPED_SIZE_COLUMNS,
    S9_EXACT_STATUS_EVENT_COLUMNS,
    S9_EXACT_UNDEFINED_FLAGS,
    S9_FAILURE_COLUMNS,
    S9_MANIFEST_EXTRA_KEYS,
    S9_RAW_APPEND_COLUMNS,
    S9_RAW_COLUMNS,
    S9_RECOVERY_EVENT_STREAM_COLUMNS,
    S9_RECOVERY_IDENTITY_CHECK_COLUMNS,
    S9_RECOVERY_LOST_GAME_COLUMNS,
    S9_RECOVERY_MATCHED_PAIR_COLUMNS,
    S9_RECOVERY_PAIR_SUMMARY_COLUMNS,
    S9_RECOVERY_RELIABILITY_COLUMNS,
    S9_RECOVERY_SUMMARY_COLUMNS,
    S9_RUN_JSON_FIELDS,
    S9_RUN_STATUSES,
    S9_SCHEMAS,
    S9_SEARCH_COUNTER_COLUMNS,
    assert_raw_row_invariants,
    is_blank,
    is_exact_config_id,
)
from evaluation.s9.seed_guard import (
    assert_config_matches_seed_role,
    assert_disjoint_seed_sets,
    canonical_role,
    seed_set_hash,
    validate_config_seed_list,
)

__all__ = [
    # Exit codes and thresholds
    "EXIT_OK",
    "EXIT_VERSION",
    "EXIT_TEST_GATE",
    "EXIT_GUARD",
    "EXIT_VIOLATION",
    "EXIT_ANALYSIS",
    "EXIT_MANIFEST",
    "EXIT_FAILURES",
    "EXIT_GIT",
    "EXIT_D38",
    "D38_STOP_THRESHOLD",
    "WORKER_STOP_THRESHOLD",
    "D18_MIN_FRACTION",
    "D18_MIN_NUMERATOR",
    "D18_MIN_DENOMINATOR",
    "d18_min_required",
    "exact_reference_records",
    "DEFAULT_PER_RUN_TIMEOUT_S",
    # Policy
    "S9_MUST_BE_FEASIBLE",
    "MUST_BE_FEASIBLE",
    "policy_covers_method",
    "assert_method_policy_complete",
    # Data models
    "S9RunSpec",
    "B5SolveRecord",
    "S9WorkerResult",
    "S9RunOutcome",
    "S9CellRun",
    # Failure / run state
    "FailureLog",
    "S9FailureLog",
    "D38Stop",
    "WorkerFailureStop",
    "ConstraintViolationAbort",
    "S9ConstraintViolationAbort",
    "RunStateError",
    "RunIsolationError",
    "RunResumeError",
    "ManifestCompletenessError",
    "IncompleteRunError",
    "DuplicateRawKeyError",
    "RunStitchingError",
    "TestGateError",
    "ReplayMismatchAbort",
    # Context / writes
    "S9RunContext",
    "RunContext",
    "create_run_context",
    "generate_run_id",
    "write_s9_csv",
    "write_csv_with_manifest",
    "build_s9_manifest_extra",
    "build_manifest_extra",
    "write_amendment_snapshot",
    # Scoring / workers
    "score_static_raw",
    "static_worker",
    "dynamic_worker",
    "b5_worker",
    "run_static_worker",
    "run_dynamic_worker",
    "run_b5_solve",
    "run_one_worker",
    # Recovery dispatch/replay
    "replay_recovery_run",
    "frozen_game_replay",
    "effective_replay",
    "recovery_identity_row",
    "recovery_donor_event_rows",
    "recovery_donor_audit_rows",
    # Recovery analysis/reliability (task 14)
    "family_for_config",
    "evidence_for_config",
    "row_family_for_spec",
    "capture_recovery_evidence",
    "verify_recovery_event_streams",
    "verify_recovery_donor_audit",
    "write_recovery_outputs",
    "EventStreamMismatchError",
    "DonorAuditError",
    # Method metadata
    "method_version_for",
    "method_code_sha256",
    "method_code_sha256_map",
    "resolved_method_id_for",
    "dynamic_rule_for",
    "method_role_for",
    "experiment_for_run_type",
    "family_for_run_type",
    # Raw rows / aggregates
    "build_s9_raw_row",
    "build_aggregate_rows",
    "assert_unique_raw_keys",
    "assert_single_run_rows",
    "assert_no_seed_stitching",
    # Run completion / resume
    "verify_manifest_completeness",
    "assert_run_complete",
    "load_run_json",
    "is_run_complete",
    "validate_same_freeze_resume",
    "create_resumed_context",
    "claim_allowed",
    # High-level entry points
    "S9Runner",
    "run_s9_config",
    "run_config",
    "run_experiment",
    "main",
    # Schemas re-exported for convenience
    "S9_RAW_COLUMNS",
    "S9_FAILURE_COLUMNS",
    "S9_AGG_COLUMNS",
    "V3_RAW_COLUMNS",
]

# ---------------------------------------------------------------------------
# Exit codes (design "Error Handling") and inherited limits
# ---------------------------------------------------------------------------
EXIT_OK = 0
EXIT_VERSION = 2
EXIT_TEST_GATE = 3
EXIT_GUARD = 4
EXIT_VIOLATION = 5
EXIT_ANALYSIS = 6
EXIT_MANIFEST = 7
EXIT_FAILURES = 8
EXIT_GIT = 9
EXIT_D38 = 10

#: D38 stop threshold: consecutive timeout/worker-error exclusions only.
D38_STOP_THRESHOLD = 20
WORKER_STOP_THRESHOLD = D38_STOP_THRESHOLD

#: D18 exact-grid keep fraction.  ``min_required = ceil(0.9 * n_seeds)``.
D18_MIN_FRACTION = 0.9
D18_MIN_NUMERATOR = 9
D18_MIN_DENOMINATOR = 10


def d18_min_required(n_seeds: int) -> int:
    """Return D18's minimum OPTIMAL seed count for a configured cell.

    The rule is ``ceil(0.9 * n_seeds)``.  The integer arithmetic
    ``(9 * n + 9) // 10`` is exactly that ceiling for non-negative integer
    seed counts and avoids any binary floating-point boundary ambiguity.
    """
    n = int(n_seeds)
    if n < 0:
        raise ValueError("n_seeds must be non-negative")
    return (D18_MIN_NUMERATOR * n + D18_MIN_DENOMINATOR - 1) // D18_MIN_DENOMINATOR


def exact_reference_records(
    records: Any,
    *,
    config_id: str | None = None,
) -> dict[tuple[str, int], "B5SolveRecord"]:
    """Return the exact-reference subset of one-solve B5 records.

    ``records`` may be the runner's ``(config_id, seed)`` mapping or any
    iterable of :class:`B5SolveRecord`.  A record is a reference only when it
    produced a raw assignment, its solve-time status is OPTIMAL, and its
    solve-time label is ``exact``.  The original record is returned, so the
    same timed solve supplies the raw row, D18 accounting, status event, and
    derived exact reference without a second solve.
    """
    if isinstance(records, Mapping):
        values = records.values()
    else:
        values = records
    result: dict[tuple[str, int], B5SolveRecord] = {}
    for record in values:
        if not isinstance(record, B5SolveRecord):
            continue
        if config_id is not None and record.config_id != str(config_id):
            continue
        if record.is_exact:
            result[(record.config_id, int(record.seed))] = record
    return result


#: Inherited from v3 non-scalability runs.  Imported from the authority.
try:  # pragma: no cover - import is environment independent
    from evaluation.run_all import DEFAULT_PER_RUN_TIMEOUT_S
except Exception:  # pragma: no cover - defensive fallback only
    DEFAULT_PER_RUN_TIMEOUT_S = 300.0

#: S9 policy: every non-B5 registry id must be feasible.  This deliberately
#: includes B3-repair, all S9 diagnostics/candidate/fallback ids, stable
#: aliases, controls, and recovery variants.
S9_MUST_BE_FEASIBLE: frozenset[str] = frozenset(
    method_id for method_id in ALL_METHOD_IDS if method_id != "B5"
)
MUST_BE_FEASIBLE = S9_MUST_BE_FEASIBLE

DEFAULT_FAMILY_DEFINITIONS: dict[str, str] = {
    "development": "S9_DEVELOPMENT",
    "static_primary": "S9_PRIMARY_STATIC",
    "static_fallback": "S9_FALLBACK_STATIC",
    "recovery_primary": "S9_RECOVERY_PRIMARY",
    "recovery_exploratory": "S9_RECOVERY_EXPLORATORY",
    "secondary_descriptive": "S9_SECONDARY_DESCRIPTIVE",
}

_VIOLATION_KEYS = ("ineligible", "over_capacity", "overlap", "duplicate")


def policy_covers_method(method_id: str) -> bool:
    """True when ``method_id`` is covered by the S9 abort policy.

    B5 is covered by exact/non-exact/failed handling rather than the ordinary
    must-be-feasible set, but exact and non-exact B5 results still must be
    feasible.  Unknown ids are not silently accepted.
    """
    if method_id == "B5":
        return True
    return method_id in S9_MUST_BE_FEASIBLE


def assert_method_policy_complete() -> bool:
    """Assert every non-B5 id in ``ALL_METHOD_IDS`` is covered."""
    missing = [
        method_id
        for method_id in ALL_METHOD_IDS
        if method_id != "B5" and method_id not in S9_MUST_BE_FEASIBLE
    ]
    if missing:
        raise AssertionError(f"S9 must-be-feasible policy misses: {missing}")
    return True


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class RunStateError(RuntimeError):
    """An invalid run-state transition or missing run artifact."""
    exit_code = EXIT_GUARD


class RunIsolationError(RuntimeError):
    """A run directory would be overwritten or used by another run."""
    exit_code = EXIT_GUARD


class RunResumeError(RuntimeError):
    """A same-freeze resume is not independent or does not match the freeze."""
    exit_code = EXIT_GUARD


class ManifestCompletenessError(RuntimeError):
    """A result file has no Manifest or a required output is missing."""

    exit_code = EXIT_MANIFEST

    def __init__(self, missing: Sequence[str], *, run_dir: Path | None = None) -> None:
        self.missing = tuple(str(item) for item in missing)
        self.run_dir = Path(run_dir) if run_dir is not None else None
        super().__init__(
            "run is incomplete; missing/invalid result Manifests or files: "
            + ", ".join(self.missing)
        )


class IncompleteRunError(RuntimeError):
    """A claim was requested from a run that is not complete."""
    exit_code = EXIT_MANIFEST


class DuplicateRawKeyError(RuntimeError):
    """Duplicate ``(config_id, method, seed)`` raw keys."""
    exit_code = EXIT_ANALYSIS


class RunStitchingError(RuntimeError):
    """Rows from multiple run ids were combined, which is never allowed."""
    exit_code = EXIT_ANALYSIS


class TestGateError(RuntimeError):
    """The mandatory startup test gate failed or is unavailable."""
    exit_code = EXIT_TEST_GATE


class SolverTraceMissingError(RuntimeError):
    """A completed CP-SAT/rolling replication returned no solver trace."""


class ReplayMismatchAbort(RuntimeError):
    """Effective event replay did not reproduce the SimRun final assignment.

    This is an S9 measurement failure: the staging row is not publishable and
    the run aborts before a recovery raw row is written.
    """

    exit_code = EXIT_ANALYSIS

    def __init__(
        self,
        config_id: str,
        method: str,
        seed: int,
        description: str = "",
    ) -> None:
        self.config_id = str(config_id)
        self.method = str(method)
        self.seed = int(seed)
        self.description = str(description)
        super().__init__(
            f"event replay mismatch for {config_id}/{method}/{seed}: "
            f"{description or 'reverse/forward effective replay is inconsistent'}"
        )


class EventStreamMismatchError(RuntimeError):
    """Pre-sampled event streams differ across methods for one seed."""

    exit_code = EXIT_ANALYSIS

    def __init__(self, config_id: str, seed: int, description: str = "") -> None:
        self.config_id = str(config_id)
        self.seed = int(seed)
        self.description = str(description)
        super().__init__(
            f"event-stream mismatch for {config_id} seed {seed}: "
            f"{description or 'methods did not share one pre-sampled stream'}"
        )


class DonorAuditError(RuntimeError):
    """Donor event/detail reconciliation failed; publication is refused."""

    exit_code = EXIT_ANALYSIS

    def __init__(self, description: str = "") -> None:
        self.description = str(description)
        super().__init__(
            f"donor audit reconciliation failed: {description}"
        )


class D38Stop(RuntimeError):
    """Twenty consecutive timeout/worker-error exclusions (D38)."""

    exit_code = EXIT_D38

    def __init__(
        self, count: int, run_id: str, config_id: str, method: str, seed: int
    ) -> None:
        self.count = int(count)
        self.run_id = run_id
        self.config_id = config_id
        self.method = method
        self.seed = int(seed)
        super().__init__(
            f"{self.count} consecutive timeout/worker-error exclusions; "
            f"last={run_id}/{config_id}/{method}/{seed}"
        )


# v3-compatible name used by shared run orchestration.
WorkerFailureStop = D38Stop


class ConstraintViolationAbort(RuntimeError):
    """A must-be-feasible method produced a nonzero Evaluator violation."""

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
        self.seed = int(seed)
        self.violations = {key: int(violations.get(key, 0)) for key in _VIOLATION_KEYS}
        self.exit_code = EXIT_VIOLATION
        super().__init__(
            f"must-be-feasible method {method!r} produced constraint "
            f"violations {self.violations} ({experiment}/{config_id}, seed {seed})"
        )


S9ConstraintViolationAbort = ConstraintViolationAbort


# ---------------------------------------------------------------------------
# Small data models
# ---------------------------------------------------------------------------
def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


@dataclass
class S9WorkerResult:
    """One worker's result (duck-compatible with v3 ``_ReplResult``).

    ``raw`` and ``evaluation`` are retained in-process for B5/regression uses;
    the main process writes only Evaluator-derived values into the raw CSV.
    """

    metrics: dict[str, tuple[float, bool]]
    info: dict[str, Any]
    violations: dict[str, int]
    error: Optional[str] = None
    raw: Optional[tuple[tuple[str, str], ...]] = None
    evaluation: Any = None
    solver_info: Mapping[str, Any] = field(default_factory=dict)
    #: Worker-local per-solve trace of a CP-SAT/rolling replication (design
    #: "Solver trace and failure evidence").  Returned in the picklable result;
    #: the main process never reads worker memory.  ``None`` for methods with
    #: no solver trace channel (everything except CPSAT/Rolling/grid ids).
    solver_trace: Optional[tuple[Mapping[str, Any], ...]] = None

    @property
    def raw_assignment(self) -> Any:
        return self.raw

    @property
    def evaluation_result(self) -> Any:
        return self.evaluation

    @property
    def solver_status(self) -> Any:
        return self.info.get("solver_status")

    @property
    def exact_label(self) -> Any:
        return self.info.get("exact_label")

    @property
    def solver_bound(self) -> Any:
        return self.info.get("solver_bound")


@dataclass(init=False)
class B5SolveRecord:
    """The single timed B5 solve for one configured seed.

    The same record supplies the B5 raw row, D18 accounting, status event, and
    exact reference.  It is created in the worker and never reconstructed by
    parsing a failure description or by calling B5 a second time.

    The constructor accepts both the canonical field names (``raw``,
    ``evaluation``, ``status``, ``bound``, ``label``) and the descriptive
    aliases used by analysis callers (``raw_assignment``,
    ``evaluation_result``, ``solver_status``, ``solver_bound``,
    ``exact_label``, ``runtime``).
    """

    config_id: str
    seed: int
    raw: Any = None
    evaluation: Any = None
    solver_info: Mapping[str, Any] = field(default_factory=dict)
    metrics: Mapping[str, tuple[float, bool]] = field(default_factory=dict)
    info: Mapping[str, Any] = field(default_factory=dict)
    violations: Mapping[str, int] = field(default_factory=dict)
    runtime_s: float = 0.0
    graph_build_s: float = 0.0
    peak_rss_mb: float = 0.0
    error: Optional[str] = None
    failure_type: Optional[str] = None
    status: Optional[str] = None
    bound: Any = None
    label: Optional[str] = None

    def __init__(
        self,
        config_id: str,
        seed: int,
        raw: Any = None,
        evaluation: Any = None,
        solver_info: Mapping[str, Any] | None = None,
        metrics: Mapping[str, tuple[float, bool]] | None = None,
        info: Mapping[str, Any] | None = None,
        violations: Mapping[str, int] | None = None,
        runtime_s: float = 0.0,
        graph_build_s: float = 0.0,
        peak_rss_mb: float = 0.0,
        error: Optional[str] = None,
        failure_type: Optional[str] = None,
        status: Optional[str] = None,
        bound: Any = None,
        label: Optional[str] = None,
        **aliases: Any,
    ) -> None:
        def take(alias: str, current: Any) -> Any:
            if alias not in aliases:
                return current
            if current is not None:
                raise TypeError(
                    f"B5SolveRecord got both {alias!r} and its canonical field"
                )
            return aliases.pop(alias)

        raw = take("raw_assignment", raw)
        evaluation = take("evaluation_result", evaluation)
        status = take("solver_status", status)
        bound = take("solver_bound", bound)
        label = take("exact_label", label)
        if "runtime" in aliases:
            if float(runtime_s) != 0.0:
                raise TypeError(
                    "B5SolveRecord got both 'runtime' and 'runtime_s'"
                )
            runtime_s = aliases.pop("runtime")
        if aliases:
            unexpected = ", ".join(sorted(aliases))
            raise TypeError(f"unexpected B5SolveRecord field(s): {unexpected}")
        self.config_id = str(config_id)
        self.seed = int(seed)
        self.raw = raw
        self.evaluation = evaluation
        self.solver_info = dict(solver_info or {})
        self.metrics = dict(metrics or {})
        self.info = dict(info or {})
        self.violations = dict(violations or {})
        self.runtime_s = float(runtime_s)
        self.graph_build_s = float(graph_build_s)
        self.peak_rss_mb = float(peak_rss_mb)
        self.error = error
        self.failure_type = failure_type
        self.status = status
        self.bound = bound
        self.label = label
        self.__post_init__()

    def __post_init__(self) -> None:
        info = self.solver_info or {}
        if self.status is None:
            self.status = info.get("status")
        if self.bound is None:
            self.bound = info.get("bound")
        if self.label is None:
            self.label = info.get("label")

    # Aliases used by analysis/tests.
    @property
    def raw_assignment(self) -> Any:
        return self.raw

    @property
    def evaluation_result(self) -> Any:
        return self.evaluation

    @property
    def exact_result(self) -> Any:
        return self.evaluation

    @property
    def solver_status(self) -> Any:
        return self.status

    @property
    def exact_label(self) -> Any:
        return self.label

    @property
    def solver_bound(self) -> Any:
        return self.bound

    @property
    def runtime(self) -> float:
        return self.runtime_s

    @property
    def produced_raw(self) -> bool:
        return self.raw is not None and self.failure_type is None

    @property
    def is_failed(self) -> bool:
        if self.failure_type in {"error", "timeout", "solver_failed"}:
            return True
        if self.label == "failed":
            return True
        return self.status in {"INFEASIBLE", "UNKNOWN", "MODEL_INVALID"}

    @property
    def is_exact(self) -> bool:
        return bool(
            self.produced_raw
            and self.status == "OPTIMAL"
            and self.label == "exact"
        )

    @property
    def is_non_exact(self) -> bool:
        return bool(self.produced_raw and not self.is_failed and not self.is_exact)

    @property
    def stage_status(self) -> str:
        return self.failure_type or "completed"

    @property
    def exact_status(self) -> str:
        """Exact/non-exact/failed classification used by D18 and analysis."""
        if self.is_failed:
            return "failed"
        if self.is_exact:
            return "exact"
        return "non_exact"

    @property
    def is_solver_failed(self) -> bool:
        return self.is_failed and self.failure_type not in {"timeout", "error"}

    @classmethod
    def from_worker_result(
        cls,
        worker: S9WorkerResult,
        *,
        config_id: str,
        seed: int,
        runtime_s: float = 0.0,
        graph_build_s: float = 0.0,
        peak_rss_mb: float = 0.0,
        failure_type: Optional[str] = None,
        error: Optional[str] = None,
    ) -> "B5SolveRecord":
        info = dict(worker.solver_info)
        return cls(
            config_id=config_id,
            seed=seed,
            raw=worker.raw,
            evaluation=worker.evaluation,
            solver_info=info,
            metrics=worker.metrics,
            info=worker.info,
            violations=worker.violations,
            runtime_s=runtime_s,
            graph_build_s=graph_build_s,
            peak_rss_mb=peak_rss_mb,
            failure_type=failure_type,
            error=error,
            status=info.get("status"),
            bound=info.get("bound"),
            label=info.get("label"),
        )

    def to_worker_result(self) -> S9WorkerResult:
        return S9WorkerResult(
            metrics=dict(self.metrics),
            info=dict(self.info),
            violations=dict(self.violations),
            error=self.error,
            raw=self.raw,
            evaluation=self.evaluation,
            solver_info=dict(self.solver_info),
        )


#: String provenance fields that a competitor-inclusive run records (task 20).
COMPETITOR_PROVENANCE_STRING_FIELDS: tuple[str, ...] = (
    "recovery_addendum_path",
    "recovery_addendum_sha256",
    "development_selection_record_path",
    "development_selection_record_sha256",
    "rolling_selection_path",
    "rolling_selection_sha256",
)


@dataclass(frozen=True)
class S9RunSpec:
    """Immutable description of one isolated S9 execution."""

    run_id: str
    run_type: str
    experiment: str = ""
    config_ids: tuple[str, ...] = ()
    method_ids: tuple[str, ...] = ()
    method_roles: Mapping[str, str] = field(default_factory=dict)
    seed_role: str = "development"
    family_id: str = "S9_DEVELOPMENT"
    seeds: tuple[int, ...] = ()
    parent_config_hashes: Mapping[str, str] = field(default_factory=dict)
    source_diagnostic_run_id: Optional[str] = None
    amendment_sha256: str = ""
    amendment_ancestor_sha256: str = ""
    amendment_path: str = ""
    output_root: Optional[Path] = None
    family_definitions: Mapping[str, str] = field(default_factory=dict)
    method_versions: Mapping[str, str] = field(default_factory=dict)
    method_code_sha256: Mapping[str, str] = field(default_factory=dict)
    resolved_method_ids: Mapping[str, str] = field(default_factory=dict)
    evidence_status: str = "development-only"
    freeze_record_sha256: str = ""
    code_git_commit: str = ""
    resume_of: Optional[str] = None
    # Task 20: competitor-run provenance. Blank/empty for historical runs.
    recovery_addendum_path: str = ""
    recovery_addendum_sha256: str = ""
    development_selection_record_path: str = ""
    development_selection_record_sha256: str = ""
    rolling_selection_path: str = ""
    rolling_selection_sha256: str = ""
    competitor_method_code_hashes: Mapping[str, Mapping[str, str]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if not self.run_id:
            raise RunIsolationError("run_id is required")
        derived_role = _seed_role_for_run_type(self.run_type)
        if self.seed_role == "development" and derived_role != "development":
            object.__setattr__(self, "seed_role", derived_role)
        if not self.experiment:
            if self.run_type == "recovery":
                derived_experiment = "S9R"
            elif self.run_type in s9_paths.CONFIRMATORY_ROLES:
                derived_experiment = "S9C"
            else:
                derived_experiment = "S9D"
            object.__setattr__(self, "experiment", derived_experiment)
        if self.family_id == "S9_DEVELOPMENT" and self.seed_role != "development":
            object.__setattr__(
                self,
                "family_id",
                family_for_run_type(self.run_type, self.config_ids),
            )
        if (
            self.evidence_status == "development-only"
            and self.seed_role != "development"
        ):
            object.__setattr__(
                self,
                "evidence_status",
                evidence_for_run_type(self.run_type, self.config_ids),
            )
        if self.seed_role not in {"development", "confirmatory", "recovery"}:
            raise ValueError(f"invalid seed_role: {self.seed_role!r}")
        if self.family_id not in FAMILY_IDS:
            raise ValueError(f"invalid family_id: {self.family_id!r}")
        if self.evidence_status not in EVIDENCE_STATUSES:
            raise ValueError(f"invalid evidence_status: {self.evidence_status!r}")
        if not self.method_roles and self.method_ids:
            object.__setattr__(
                self,
                "method_roles",
                {
                    method_id: method_role_for(method_id, run_type=self.run_type)
                    for method_id in self.method_ids
                },
            )
        if self.method_ids and not self.method_versions:
            object.__setattr__(
                self,
                "method_versions",
                method_version_map(self.method_ids),
            )
        if self.method_ids and not self.method_code_sha256:
            object.__setattr__(
                self,
                "method_code_sha256",
                method_code_sha256_map(self.method_ids),
            )
        if self.method_ids and not self.resolved_method_ids:
            object.__setattr__(
                self,
                "resolved_method_ids",
                {
                    method_id: resolved_method_id_for(method_id)
                    for method_id in self.method_ids
                },
            )
        if not self.family_definitions:
            object.__setattr__(
                self,
                "family_definitions",
                dict(DEFAULT_FAMILY_DEFINITIONS),
            )

    @property
    def config_id(self) -> str:
        return self.config_ids[0] if self.config_ids else ""

    @property
    def seed_range(self) -> tuple[int, int]:
        if not self.seeds:
            return ()
        return (min(self.seeds), max(self.seeds))

    @property
    def diagnostic_run_id(self) -> Optional[str]:
        return self.source_diagnostic_run_id

    @property
    def config_hashes(self) -> Mapping[str, str]:
        return self.parent_config_hashes

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_type": self.run_type,
            "experiment": self.experiment,
            "config_ids": list(self.config_ids),
            "method_ids": list(self.method_ids),
            "method_roles": dict(self.method_roles),
            "seed_role": self.seed_role,
            "family_id": self.family_id,
            "seeds": list(self.seeds),
            "parent_config_hashes": dict(self.parent_config_hashes),
            "source_diagnostic_run_id": self.source_diagnostic_run_id,
            "amendment_sha256": self.amendment_sha256,
            "amendment_ancestor_sha256": self.amendment_ancestor_sha256,
            "amendment_path": self.amendment_path,
            "output_root": str(self.output_root) if self.output_root else "",
            "family_definitions": dict(self.family_definitions),
            "method_versions": dict(self.method_versions),
            "method_code_sha256": dict(self.method_code_sha256),
            "resolved_method_ids": dict(self.resolved_method_ids),
            "evidence_status": self.evidence_status,
            "freeze_record_sha256": self.freeze_record_sha256,
            "code_git_commit": self.code_git_commit,
            "resume_of": self.resume_of,
            **self.competitor_provenance(),
        }

    def competitor_provenance(self) -> dict[str, Any]:
        """Task-20 provenance fields, present only when they are set."""
        payload: dict[str, Any] = {}
        for name in COMPETITOR_PROVENANCE_STRING_FIELDS:
            value = getattr(self, name)
            if value:
                payload[name] = value
        if self.competitor_method_code_hashes:
            payload["competitor_method_code_hashes"] = {
                key: dict(value)
                for key, value in self.competitor_method_code_hashes.items()
            }
        return payload


@dataclass(frozen=True)
class S9CellRun:
    """One resolved config cell ready for execution."""

    config_id: str
    scenario: gen.ScenarioParams
    config: Config
    methods: tuple[str, ...]
    seeds: tuple[int, ...]
    simulate: bool = False
    sim_params: Optional[sim.SimParams] = None


@dataclass
class S9RunOutcome:
    """Result of an S9 run; the CLI returns ``exit_code``."""

    run_id: str
    run_dir: Optional[Path]
    status: str
    exit_code: int
    rows: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    written_files: list[Path] = field(default_factory=list)
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.exit_code == EXIT_OK


# ---------------------------------------------------------------------------
# Method metadata and code hashes
# ---------------------------------------------------------------------------
def _registry_module():
    return importlib.import_module("engine.methods.registry")


def _registry_target(method_id: str) -> str:
    registry = _registry_module()
    targets = getattr(registry, "_METHOD_TARGETS", {})
    try:
        return str(targets[method_id])
    except KeyError:
        return ""


def _module_file(module_name: str) -> Optional[Path]:
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return None
    file_name = getattr(module, "__file__", None)
    return Path(file_name) if file_name else None


def _module_sha256(module_name: str) -> Optional[str]:
    file_path = _module_file(module_name)
    if file_path is None or not file_path.is_file():
        return None
    return sha256_file(file_path)


def method_version_for(method_id: str) -> str:
    """Return the method-code version label used in raw rows/Manifests."""
    if method_id in S9_METHOD_IDS:
        return "s9-v1"
    return "v3"


def _reused_modules_for(method_id: str) -> tuple[str, ...]:
    """Modules whose behaviour is part of the method's code identity."""
    modules: list[str] = []
    if method_id.startswith("S9-Diag-Add-"):
        modules.extend(
            ["engine.methods.proposed_static", "engine.methods.s9_sources"]
        )
    elif method_id.startswith("S9-Diag-Sub-"):
        modules.extend(
            [
                "engine.methods.b3_repair",
                "engine.methods.b3_flow",
                "engine.methods.s9_sources",
            ]
        )
    elif method_id == "S9-B3-repair":
        modules.append("engine.methods.b3_repair")
    elif method_id == "S9-Static-Main" or method_id.startswith("S9-Recovery-"):
        modules.extend(
            [
                "engine.methods.s9_pending_freeze",
                "engine.methods.s9_sources",
                "engine.methods.proposed_static",
                "engine.methods.b3_repair",
            ]
        )
        if method_id.startswith("S9-Recovery-"):
            # The combined ids also execute the S9 call-time adapter and the
            # unchanged Proposed dynamic handler, so both are part of the
            # method-code identity.
            modules.extend(
                [
                    "engine.methods.s9_recovery",
                    "engine.methods.s9_recovery_dispatch",
                    "engine.methods.proposed_dynamic",
                ]
            )
    elif method_id.startswith("S9-V4-LS"):
        modules.extend(
            [
                "engine.methods.s9_sources",
                "engine.methods.proposed_static",
                "engine.methods.b3_repair",
            ]
        )
    elif method_id.startswith("S9D-Recovery-"):
        # Development combined ids: the registry target (the task-12 candidate)
        # plus the static-phase helpers it calls and the dynamic-phase modules.
        modules.extend(
            [
                "engine.methods.s9_sources",
                "engine.methods.proposed_static",
                "engine.methods.b3_repair",
                "engine.methods.s9_recovery",
                "engine.methods.s9_recovery_dispatch",
                "engine.methods.proposed_dynamic",
            ]
        )
    if is_recovery_competitor_method_id(method_id):
        # The handler is built by s9_recovery_competitors, which calls the B5
        # builders and the shared dynamic state.  The final ids already list
        # the dispatch modules above; both spellings are covered here.
        modules.extend(
            [
                "engine.methods.s9_recovery",
                "engine.methods.s9_recovery_dispatch",
                "engine.methods.s9_recovery_competitors",
                "engine.methods.b5_exact",
                "engine.methods.dynamic_base",
            ]
        )
    elif method_id.startswith(("S9D-Recovery-", "S9-Recovery-")):
        # Proposed-based combined ids run the unchanged v3 dynamic handler on
        # top of the shared dynamic state.
        modules.append("engine.methods.dynamic_base")
    # Preserve order, remove duplicates.
    return tuple(dict.fromkeys(modules))


#: Method-id tails (after ``S9-Recovery-`` / ``S9D-Recovery-``) that run a
#: mechanism competitor handler from ``s9_recovery_competitors``.
_COMPETITOR_TAILS = ("LQ-Greedy", "CPSAT", "Rolling")


def is_recovery_competitor_method_id(method_id: str) -> bool:
    """True for final/development LQ-Greedy, CPSAT, Rolling and grid ids."""
    for prefix in ("S9-Recovery-", "S9D-Recovery-"):
        if method_id.startswith(prefix):
            tail = method_id[len(prefix):]
            return tail in _COMPETITOR_TAILS or tail.startswith("Rolling-H")
    return False


def competitor_method_code_hashes(
    method_ids: Iterable[str],
) -> dict[str, dict[str, str]]:
    """Per-competitor-id ``module -> sha256`` map recorded in run metadata.

    Covers the competitor module and every reused callable module, so the
    run record names exactly which files the composite hash covers.  A missing
    module is the literal ``missing``, never a fabricated hash.
    """
    result: dict[str, dict[str, str]] = {}
    for method_id in method_ids:
        if not is_recovery_competitor_method_id(method_id):
            continue
        target = _registry_target(method_id).partition(":")[0]
        names = list(dict.fromkeys([target, *_reused_modules_for(method_id)]))
        result[method_id] = {
            name: (_module_sha256(name) or "missing") for name in names if name
        }
    return result


def method_code_sha256(method_id: str) -> str:
    """Composite SHA-256 over the method module and reused v3 modules.

    The target module and any reused callable modules are hashed in a stable
    order, so the fallback wrapper and ``b3_repair.py`` are both covered.  A
    missing module contributes an explicit ``missing`` marker rather than a
    fabricated hash; callers that require a runnable method will fail earlier
    in ``get_method``.
    """
    target = _registry_target(method_id)
    target_module = target.partition(":")[0] if target else ""
    module_names: list[str] = []
    if target_module:
        module_names.append(target_module)
    module_names.extend(_reused_modules_for(method_id))
    # Preserve order, remove duplicates.
    module_names = list(dict.fromkeys(module_names))

    digest = hashlib.sha256()
    for module_name in module_names:
        module_hash = _module_sha256(module_name)
        digest.update(module_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update((module_hash or "missing").encode("ascii"))
        digest.update(b"\n")
    if not module_names:
        digest.update(b"unresolved\0")
        digest.update(method_id.encode("utf-8"))
    return digest.hexdigest()


def method_code_sha256_map(method_ids: Iterable[str]) -> dict[str, str]:
    return {method_id: method_code_sha256(method_id) for method_id in method_ids}


def method_version_map(method_ids: Iterable[str]) -> dict[str, str]:
    return {method_id: method_version_for(method_id) for method_id in method_ids}


def resolved_method_id_for(
    method_id: str, resolved_method_ids: Mapping[str, str] | None = None
) -> str:
    """Map stable S9 aliases to the underlying resolved method id."""
    if resolved_method_ids and method_id in resolved_method_ids:
        return str(resolved_method_ids[method_id])
    if method_id == "S9-B3-repair":
        return "B3-repair"
    if method_id == "S9-Static-Main":
        target = _registry_target(method_id)
        if target == "engine.methods.s9_pending_freeze:match":
            return "s9_pending_freeze"
        module = target.partition(":")[0]
        if module.endswith("s9_b3_repair_fallback"):
            return "B3-repair"
        if module.endswith("s9_v4_local_search"):
            return "S9-V4-LS"
        return module.rsplit(".", 1)[-1] or method_id
    if method_id.startswith("S9D-Recovery-"):
        # Development ids start from the task-12 selected static target, never
        # from the pending-freeze alias.
        target = _registry_target(method_id)
        module = target.partition(":")[0]
        if module.endswith("s9_v4_local_search"):
            return "S9-V4-LS"
        if module.endswith("s9_b3_repair_fallback"):
            return "B3-repair"
        return module.rsplit(".", 1)[-1] or method_id
    if method_id.startswith("S9-Recovery-"):
        return resolved_method_id_for("S9-Static-Main", resolved_method_ids)
    return method_id


def dynamic_rule_for(method_id: str) -> str:
    """Unchanged dynamic rule name for a combined/baseline id.

    A development ``S9D-Recovery-*`` main/control/variant id keeps the dynamic
    rule of its final counterpart; competitors and every rolling grid id use
    the canonical competitor labels.
    """
    method_id = _final_equivalent(method_id)
    if method_id in {"B1", "B2", "B3", "B4"}:
        return method_id
    if method_id == "S9-Recovery-Main":
        return "Proposed"
    if method_id == "S9-Recovery-no_recovery":
        return "Proposed-no_recovery"
    if method_id == "S9-Recovery-no_arrival_repair":
        return "Proposed-no_arrival_repair"
    if method_id == "S9-Recovery-NER":
        return "Proposed-NER"
    if method_id == "S9-Recovery-GR":
        return "Proposed-GR"
    if method_id == "S9-Recovery-BLR":
        return "Proposed-BLR"
    if method_id.startswith("Proposed"):
        return method_id
    label = _competitor_dynamic_rule(method_id)
    if label is not None:
        return label
    return "not_applicable"


def _competitor_module() -> Any:
    """Competitor module, resolved at runtime (v3 architecture test forbids a
    static ``evaluation`` import of an engine submodule)."""
    return importlib.import_module("engine.methods.s9_recovery_competitors")


def competitor_mechanism_for(method_id: str) -> Optional[str]:
    """``LQ-Greedy``/``CPSAT``/``Rolling`` for a competitor or grid id."""
    for prefix in ("S9D-Recovery-", "S9-Recovery-"):
        if method_id.startswith(prefix):
            try:
                mechanism, _ = _competitor_module().parse_competitor_spec(
                    method_id[len(prefix):]
                )
            except ValueError:
                return None
            return mechanism
    return None


def _competitor_dynamic_rule(method_id: str) -> Optional[str]:
    mechanism = competitor_mechanism_for(method_id)
    if mechanism is None:
        return None
    return _competitor_module().DYNAMIC_RULE_LABELS[mechanism]


def _final_equivalent(method_id: str) -> str:
    """``S9D-Recovery-X`` -> ``S9-Recovery-X`` (grid ids stay development-only)."""
    if method_id.startswith("S9D-Recovery-") and not is_development_only_grid(
        method_id
    ):
        return "S9-Recovery-" + method_id[len("S9D-Recovery-"):]
    return method_id


def is_development_only_grid(method_id: str) -> bool:
    return method_id in ROLLING_GRID_METHOD_IDS


def method_role_for(
    method_id: str,
    *,
    run_type: str = "development",
    resolved_method_ids: Mapping[str, str] | None = None,
) -> str:
    """Default method role; an explicit config/spec mapping takes precedence."""
    if competitor_mechanism_for(method_id) is not None:
        return "mechanism_competitor"
    method_id = _final_equivalent(method_id)
    if method_id == "B5":
        return "exact_benchmark"
    if method_id in {"B1", "B2", "B3", "B4"}:
        return "baseline"
    if method_id == "B3-repair":
        return (
            "primary_comparator"
            if run_type
            in {"candidate", "candidate_development", "candidate_ablation"}
            else "reference"
        )
    if method_id == "Proposed":
        return "reference"
    if method_id.startswith("S9-Diag-"):
        return "variant"
    if method_id == "S9-B3-repair":
        return "fallback"
    if method_id.startswith("S9-V4-LS"):
        return "candidate"
    if method_id == "S9-Static-Main":
        resolved = resolved_method_id_for(method_id, resolved_method_ids)
        return "fallback" if resolved == "B3-repair" else "candidate"
    if method_id in {
        "S9-Recovery-no_recovery",
        "S9-Recovery-no_arrival_repair",
    }:
        return "control"
    if method_id in {"S9-Recovery-NER", "S9-Recovery-GR", "S9-Recovery-BLR"}:
        return "variant"
    if method_id == "S9-Recovery-Main":
        resolved = resolved_method_id_for(method_id, resolved_method_ids)
        return "fallback" if resolved == "B3-repair" else "candidate"
    return "reference"


def _seed_role_for_run_type(run_type: str) -> str:
    """Map any S9 run-type spelling to development/confirmatory/recovery."""
    if run_type in s9_paths.DEVELOPMENT_ROLES:
        return "development"
    if run_type == "recovery":
        return "recovery"
    if run_type in s9_paths.CONFIRMATORY_ROLES:
        return "confirmatory"
    # Fall back to the seed guard's aliases for unknown/legacy spellings.
    return canonical_role(run_type)


def experiment_for_run_type(run_type: str) -> str:
    role = _seed_role_for_run_type(run_type)
    return {"development": "S9D", "confirmatory": "S9C", "recovery": "S9R"}[role]


def family_for_run_type(
    run_type: str,
    config_ids: Sequence[str] = (),
    *,
    selection_path: str = "candidate",
) -> str:
    role = _seed_role_for_run_type(run_type)
    if role == "development":
        return "S9_DEVELOPMENT"
    if role == "recovery":
        # Run-level label is conservative when a config contains the
        # exploratory probability.  Raw rows and analysis use
        # ``family_for_config`` so p=0.30 remains the only possible
        # confirmatory family and p=0.20 never enters it.
        if any(str(config_id).endswith("p020") for config_id in config_ids):
            return "S9_RECOVERY_EXPLORATORY"
        return "S9_RECOVERY_PRIMARY"
    if any(is_exact_config_id(config_id) for config_id in config_ids):
        return "S9_SECONDARY_DESCRIPTIVE"
    return (
        "S9_FALLBACK_STATIC"
        if selection_path == "fallback"
        else "S9_PRIMARY_STATIC"
    )


def family_for_config(
    config_id: str,
    run_type: str,
    *,
    selection_path: str = "candidate",
) -> str:
    """Per-row family id, so p=0.20 and p=0.30 never share a family label."""

    role = _seed_role_for_run_type(run_type)
    if role == "recovery":
        if str(config_id).endswith("p020"):
            return "S9_RECOVERY_EXPLORATORY"
        if str(config_id).endswith("p030"):
            return "S9_RECOVERY_PRIMARY"
        return "S9_SECONDARY_DESCRIPTIVE"
    return family_for_run_type(
        run_type, (config_id,), selection_path=selection_path
    )


def evidence_for_config(config_id: str, run_type: str) -> str:
    """Per-row evidence status; p=0.20 is always exploratory."""

    role = _seed_role_for_run_type(run_type)
    if role == "development":
        return "development-only"
    if role == "recovery":
        if str(config_id).endswith("p020"):
            return "exploratory"
        if str(config_id).endswith("p030"):
            return "confirmatory"
        return "exploratory"
    return "confirmatory"


def row_family_for_spec(spec: S9RunSpec, config_id: str) -> str:
    """Family label for one raw row without losing the fallback family."""

    if spec.seed_role == "recovery":
        return family_for_config(config_id, spec.run_type)
    return spec.family_id


def evidence_for_run_type(run_type: str, config_ids: Sequence[str] = ()) -> str:
    role = _seed_role_for_run_type(run_type)
    if role == "development":
        return "development-only"
    if role == "recovery":
        if any(str(config_id).endswith("p020") for config_id in config_ids):
            return "exploratory"
        return "confirmatory"
    return "confirmatory"


def _path_role_for_run_type(run_type: str) -> str:
    role = _seed_role_for_run_type(run_type)
    if role == "development":
        return run_type if run_type in s9_paths.DEVELOPMENT_ROLES else "development"
    if role == "recovery":
        return "recovery"
    if "exact" in run_type:
        return "confirmatory_exact"
    return "confirmatory_static"


# ---------------------------------------------------------------------------
# Scoring path and fresh workers
# ---------------------------------------------------------------------------
def score_static_raw(
    inst: Instance,
    graph: Any,
    raw: Sequence[tuple[str, str]],
    runtime_s: float,
    exact: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Regression fixture: score one raw assignment through the unchanged path.

    The S9 runner never accepts a method's self-reported objective.  It calls
    public :func:`engine.evaluate` and :func:`engine.static_metrics`, the same
    functions used by the v3 harness, and returns both results.
    """
    evaluation = evaluate(inst, graph, tuple(tuple(pair) for pair in raw))
    metrics = static_metrics(inst, graph, evaluation, float(runtime_s), exact)
    return evaluation, metrics


def _build_exp_instance(inst: Instance, config: Config) -> Instance:
    return Instance(
        players=inst.players,
        games=inst.games,
        config=config,
        metadata=inst.metadata,
    )


def static_worker(payload: Mapping[str, Any]) -> S9WorkerResult:
    """One fresh static replication: generate -> match -> evaluate -> metrics."""
    scenario = payload["scenario"]
    config = payload["config"]
    seed = int(payload["seed"])
    method = str(payload["method"])

    inst = gen.generate(seed, scenario)
    run_config = config
    flag = _STATIC_ABLATION_FLAG.get(method)
    if flag is not None:
        run_config = dataclasses.replace(run_config, ablation=frozenset({flag}))
    exp_inst = _build_exp_instance(inst, run_config)

    import time as _time

    t_graph = _time.perf_counter()
    graph = build_graph(exp_inst)
    graph_build_s = _time.perf_counter() - t_graph

    match = get_method(method)
    result = match(exp_inst.players, exp_inst.games, exp_inst.config)
    raw = tuple((str(pid), str(gid)) for pid, gid in result.raw)
    runtime_s = float(result.runtime_s)
    solver_info = dict(getattr(result, "solver_info", {}) or {})

    # The Evaluator is the single scoring source; do not use result.evaluation
    # for the reported values.
    ev, metric_values = score_static_raw(
        exp_inst, graph, raw, runtime_s, exact=None
    )
    metrics = _metric_pairs(metric_values)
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
        "beta": None,
        "weighted_obj": ev.weighted_obj,
        "graph_build_s": graph_build_s,
        "runtime_total_s": runtime_s + graph_build_s,
        "peak_rss_mb": _peak_rss_mb(),
    }
    for key in S9_SEARCH_COUNTER_COLUMNS:
        if key in solver_info:
            info[key] = solver_info[key]
    info["search_stop_reason"] = solver_info.get(
        "search_stop_reason", SEARCH_STOP_REASON_COMPLETED
    )
    return S9WorkerResult(
        metrics=metrics,
        info=info,
        violations={key: int(ev.violations[key]) for key in _VIOLATION_KEYS},
        raw=raw,
        evaluation=ev,
        solver_info=solver_info,
    )


def dynamic_worker(payload: Mapping[str, Any]) -> S9WorkerResult:
    """One fresh dynamic replication through the unchanged Simulator."""
    scenario = payload["scenario"]
    config = payload["config"]
    seed = int(payload["seed"])
    method = str(payload["method"])
    sim_params = payload["sim_params"]

    inst = gen.generate(seed, scenario)
    exp_inst = _build_exp_instance(inst, config)

    import time as _time

    # Worker-local solver trace (design "Solver trace and failure evidence"):
    # reset before simulation, returned in the picklable result.  Only a
    # CP-SAT/rolling replication has a trace channel.
    mechanism = competitor_mechanism_for(method)
    traced = mechanism in ("CPSAT", "Rolling")
    competitors = _competitor_module()
    competitors.reset_solver_trace(
        config_id=str(payload.get("config_id", "")), method=method, seed=seed
    )

    t_sim = _time.perf_counter()
    sim_run = sim.run(exp_inst, sim_params, seed, method)
    sim_run_s = _time.perf_counter() - t_sim
    trace_rows: Optional[tuple[Mapping[str, Any], ...]] = None
    if traced:
        h_minutes, delta_minutes = _rolling_parameters_for(method, competitors)
        trace_rows = tuple(
            competitors.finalize_solver_trace(
                method, h_minutes=h_minutes, delta_minutes=delta_minutes
            )
        )
    if sim_run.failure is not None:
        return S9WorkerResult(
            metrics={},
            info={
                "n_players": len(exp_inst.players),
                "n_games": len(exp_inst.games),
            },
            violations={},
            error=sim_run.failure.error,
            solver_trace=trace_rows,
        )

    games_by_id = {game.id: game for game in exp_inst.games}
    dyn = dynamic_metrics(
        sim_run.event_log,
        sim_run.kickoff_formed,
        games_by_id,
        viability_instants_by_game=sim_run.viability_instants_by_game,
    )

    sim_players = list(exp_inst.players) + list(sim_run.arriving_players)
    sim_inst = Instance(
        players=tuple(sim_players),
        games=exp_inst.games,
        config=exp_inst.config,
        metadata=exp_inst.metadata,
    )
    t_graph = _time.perf_counter()
    graph = build_graph(sim_inst)
    graph_build_s = _time.perf_counter() - t_graph
    scorable = tuple(sim_run.final_assignment)
    ev = evaluate(sim_inst, graph, scorable)

    # R11.13: frozen-game-aware effective replay.  The audit uses only the
    # production SimRun and the Instance's frozen Game facts; it never performs
    # a second static solve.  Its scalar counters feed the raw publication
    # invariants, while the full audit is retained for donor/identity evidence.
    audit = recovery_audit.audit_sim_run(exp_inst, sim_run)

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
        **audit.raw_fields(),
        "recovery_audit": audit,
    }
    if traced and trace_rows is not None:
        # Deterministic multi-solve aggregation (design).  A failed solve
        # excludes the replication under ``solver_failed``; ``solver_bound``
        # is blank for every competitor row (per-solve bounds are in the trace).
        aggregate = competitors.aggregate_solver_trace(trace_rows)
        info["solver_status"] = aggregate["solver_status"] or None
        info["exact_label"] = aggregate["exact_label"]
        info["solver_bound"] = None
        info["solver_failed"] = bool(aggregate["excluded"])
        info["solver_n_solves"] = int(aggregate["n_solves"])
        info["solver_n_failed"] = int(aggregate["n_failed"])
    metrics = _metric_pairs(dyn)
    for key in _VIOLATION_KEYS:
        metrics[f"violations_{key}"] = (float(ev.violations[key]), False)
    metrics["runtime_s"] = (float(sim_run_s), False)
    return S9WorkerResult(
        metrics=metrics,
        info=info,
        violations={key: int(ev.violations[key]) for key in _VIOLATION_KEYS},
        raw=scorable,
        evaluation=ev,
        solver_trace=trace_rows,
    )


def _rolling_parameters_for(
    method: str, competitors: Any
) -> tuple[Optional[int], Optional[int]]:
    """``(H, Delta)`` recorded on a trace marker; ``(None, None)`` for CPSAT."""
    mechanism = competitor_mechanism_for(method)
    if mechanism != "Rolling":
        return None, None
    for prefix in ("S9D-Recovery-", "S9-Recovery-"):
        if method.startswith(prefix):
            _, grid = competitors.parse_competitor_spec(method[len(prefix):])
            if grid is not None:
                return grid
    return competitors.SELECTED_H_MINUTES, competitors.SELECTED_DELTA_MINUTES


# ---------------------------------------------------------------------------
# Recovery dispatch/replay entry points (R11.13)
# ---------------------------------------------------------------------------
def replay_recovery_run(inst: Instance, sim_run: Any, **kwargs: Any):
    """Frozen-game-aware effective replay for one production ``SimRun``."""
    return recovery_audit.audit_sim_run(inst, sim_run, **kwargs)


def frozen_game_replay(inst: Instance, sim_run: Any, **kwargs: Any):
    """Compatibility spelling for :func:`replay_recovery_run`."""
    return recovery_audit.audit_sim_run(inst, sim_run, **kwargs)


def effective_replay(inst: Instance, sim_run: Any, **kwargs: Any):
    """Compatibility spelling for :func:`replay_recovery_run`."""
    return recovery_audit.audit_sim_run(inst, sim_run, **kwargs)


def recovery_identity_row(result: Any, **kwargs: Any) -> dict[str, Any]:
    """Build the design's per-seed replay/identity evidence row."""
    return recovery_audit.recovery_identity_row(result, **kwargs)


def recovery_donor_event_rows(result: Any, **kwargs: Any) -> list[dict[str, Any]]:
    return recovery_audit.donor_event_rows(result, **kwargs)


def recovery_donor_audit_rows(result: Any, **kwargs: Any) -> list[dict[str, Any]]:
    return recovery_audit.donor_audit_rows(result, **kwargs)


# ---------------------------------------------------------------------------
# Recovery evidence capture, event-stream and donor verification (task 14)
# ---------------------------------------------------------------------------
def _worker_metric_value(
    worker: S9WorkerResult, metric: str
) -> Optional[float]:
    """Return a defined worker metric value, or None when undefined."""

    pair = worker.metrics.get(metric)
    if pair is None:
        return None
    value, undefined = pair
    if undefined:
        return None
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return None
    return as_float if math.isfinite(as_float) else None


def capture_recovery_evidence(
    context: "S9RunContext",
    cell: S9CellRun,
    method: str,
    seed: int,
    worker: S9WorkerResult,
) -> None:
    """Capture the worker's frozen-game-aware audit for later publication.

    The audit was computed inside the worker from the production SimRun.  No
    second static solve or replay is performed here.
    """

    audit = worker.info.get("recovery_audit")
    if audit is None:
        return
    lost_games = _worker_metric_value(worker, "lost_games")
    restored_games = _worker_metric_value(worker, "restored_games")
    recovery_rate = _worker_metric_value(worker, "recovery_rate")
    detail = recovery_audit.recovery_identity_row(
        audit,
        config_id=cell.config_id,
        method=method,
        seed=int(seed),
        lost_games=lost_games,
        restored_games=restored_games,
        recovery_rate=recovery_rate,
    )
    applicable = bool(detail["identity_applicable"])
    context.recovery_identity_rows.append(
        {
            "config_id": cell.config_id,
            "method": method,
            "seed": int(seed),
            "identity_checked": applicable,
            "recovery_identity_ok": (
                detail["identity_passed"]
                if applicable
                else "not_applicable"
            ),
            "replay_consistent": bool(
                audit.replay_final_equal and audit.reverse_consistent
            ),
            "event_replay_mismatch": bool(audit.event_replay_mismatch),
            "time_zero_raw_sha256": audit.time_zero_raw_sha256,
            "failure_reason": detail["failure_reason"],
        }
    )
    context.recovery_donor_event_rows.extend(
        recovery_audit.donor_event_rows(
            audit,
            config_id=cell.config_id,
            method=method,
            seed=int(seed),
        )
    )
    context.recovery_donor_audit_rows.extend(
        recovery_audit.donor_audit_rows(
            audit,
            config_id=cell.config_id,
            method=method,
            seed=int(seed),
        )
    )
    context.recovery_event_stream_hashes.append(
        {
            "config_id": cell.config_id,
            "seed": int(seed),
            "method": method,
            "event_stream_sha256": audit.event_stream_sha256,
        }
    )


def verify_recovery_event_streams(
    context: "S9RunContext",
    cells: Sequence[S9CellRun],
    *,
    expected_hashes: Mapping[tuple[str, int], str] | None = None,
) -> pd.DataFrame:
    """Require one pre-sampled event-stream hash per seed across methods.

    The reference is recomputed once per cell/seed from the unchanged
    ``sample_event_stream`` (not taken from a method), so a shared-but-wrong
    stream cannot pass.  Every method's hash must equal that reference and
    therefore every other method's hash for the seed.
    """

    recovery_config_ids = {
        cell.config_id for cell in cells if cell.simulate
    }
    if expected_hashes is None:
        expected_hashes = {}
        for cell in cells:
            if not cell.simulate or cell.sim_params is None:
                continue
            for seed in cell.seeds:
                generated = gen.generate(int(seed), cell.scenario)
                exp_inst = _build_exp_instance(generated, cell.config)
                stream = sim.sample_event_stream(
                    exp_inst, cell.sim_params, int(seed)
                )
                expected_hashes[(cell.config_id, int(seed))] = (
                    recovery_audit.event_stream_sha256(stream.events)
                )
    records = [
        row
        for row in context.recovery_event_stream_hashes
        if str(row.get("config_id", "")) in recovery_config_ids
    ]
    verified = verify_event_stream_hashes(
        records, expected_hashes=expected_hashes
    )
    context.recovery_event_stream_rows = verified.to_dict(orient="records")
    if not verified.empty and not bool(
        verified["matches_seed_reference"].all()
    ):
        # Retain the evidence before aborting; no recovery raw row is written.
        context.write_result_csv(
            "recovery/s9r_recovery_event_streams.csv",
            context.recovery_event_stream_rows,
            S9_RECOVERY_EVENT_STREAM_COLUMNS,
            config_id=context.spec.config_id,
            method_ids=tuple(context.spec.method_ids),
            sources=(),
            derivation="pre-sampled event-stream hash verification",
        )
        bad = verified.loc[~verified["matches_seed_reference"]].iloc[0]
        context.failures.add(
            experiment=context.spec.experiment,
            config_id=str(bad["config_id"]),
            method=str(bad["method"]),
            seed=int(bad["seed"]),
            failure_type="error",
            description=(
                "pre-sampled event-stream hash differs across methods for "
                f"seed {int(bad['seed'])}"
            ),
            stage=context.spec.run_type,
        )
        context.flush_failures()
        context.transition("incomplete", exit_code=EXIT_ANALYSIS)
        raise EventStreamMismatchError(
            str(bad["config_id"]),
            int(bad["seed"]),
            "methods did not share one pre-sampled event stream",
        )
    return verified


def verify_recovery_donor_audit(
    context: "S9RunContext",
    cells: Sequence[S9CellRun],
    raw_rows: Sequence[Mapping[str, Any]],
) -> Any:
    """Reconcile event/donor detail before any recovery row is published."""

    reconciliation = reconcile_donor_audit(
        context.recovery_donor_event_rows,
        context.recovery_donor_audit_rows,
        raw=pd.DataFrame(list(raw_rows)),
        source_csv="recovery/s9r_recovery_raw.csv",
    )
    context.recovery_reconciliation = reconciliation
    if not reconciliation.ok:
        if not reconciliation.summary.empty:
            context.write_result_csv(
                "recovery/s9r_recovery_donor_summary.csv",
                reconciliation.summary.to_dict(orient="records"),
                S9_DONOR_SUMMARY_COLUMNS,
                config_id=context.spec.config_id,
                method_ids=tuple(context.spec.method_ids),
                sources=(),
                derivation="donor event/detail reconciliation",
            )
        if not reconciliation.checks.empty:
            context.write_result_csv(
                "recovery/s9r_recovery_donor_reconciliation.csv",
                reconciliation.checks.to_dict(orient="records"),
                S9_DONOR_RECONCILIATION_COLUMNS,
                config_id=context.spec.config_id,
                method_ids=tuple(context.spec.method_ids),
                sources=(),
                derivation="donor event/detail reconciliation",
            )
        context.failures.add(
            experiment=context.spec.experiment,
            config_id=context.spec.config_id,
            method=context.spec.method_ids[0] if context.spec.method_ids else "",
            seed=context.spec.seeds[0] if context.spec.seeds else 0,
            failure_type="error",
            description="; ".join(reconciliation.issues),
            stage=context.spec.run_type,
        )
        context.flush_failures()
        context.transition("incomplete", exit_code=EXIT_ANALYSIS)
        raise DonorAuditError("; ".join(reconciliation.issues))
    return reconciliation


def b5_worker(payload: Mapping[str, Any]) -> B5SolveRecord:
    """Perform exactly one B5 solve for one configured seed.

    The raw gap columns are intentionally left undefined: this record is the
    exact reference for later analysis, not a source of a raw gap value.
    """
    scenario = payload["scenario"]
    config = payload["config"]
    seed = int(payload["seed"])
    config_id = str(payload["config_id"])

    inst = gen.generate(seed, scenario)
    exp_inst = _build_exp_instance(inst, config)

    import time as _time

    t_graph = _time.perf_counter()
    graph = build_graph(exp_inst)
    graph_build_s = _time.perf_counter() - t_graph

    match = get_method("B5")
    result = match(exp_inst.players, exp_inst.games, exp_inst.config)
    raw = tuple((str(pid), str(gid)) for pid, gid in result.raw)
    runtime_s = float(result.runtime_s)
    solver_info = dict(getattr(result, "solver_info", {}) or {})
    ev, metric_values = score_static_raw(
        exp_inst, graph, raw, runtime_s, exact=None
    )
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
        "beta": None,
        "weighted_obj": ev.weighted_obj,
        "graph_build_s": graph_build_s,
        "runtime_total_s": runtime_s + graph_build_s,
        "peak_rss_mb": _peak_rss_mb(),
        "search_stop_reason": SEARCH_STOP_REASON_COMPLETED,
    }
    return B5SolveRecord(
        config_id=config_id,
        seed=seed,
        raw=raw,
        evaluation=ev,
        solver_info=solver_info,
        metrics=_metric_pairs(metric_values),
        info=info,
        violations={key: int(ev.violations[key]) for key in _VIOLATION_KEYS},
        runtime_s=runtime_s,
        graph_build_s=graph_build_s,
        peak_rss_mb=float(info["peak_rss_mb"]),
        status=solver_info.get("status"),
        bound=solver_info.get("bound"),
        label=solver_info.get("label"),
    )


@dataclass(frozen=True)
class _WorkerOutcome:
    result: Any = None
    failure_type: Optional[str] = None
    description: str = ""


def run_one_worker(
    fn: Callable[[Mapping[str, Any]], Any],
    payload: Mapping[str, Any],
    *,
    timeout_s: float = DEFAULT_PER_RUN_TIMEOUT_S,
    in_process: bool = False,
) -> _WorkerOutcome:
    """Run one payload in a fresh single-replication worker.

    A timeout or worker exception is an ordinary failure outcome.  The caller
    writes the failures row and applies D38's timeout/worker-error counter.
    """
    if in_process:
        try:
            return _WorkerOutcome(result=fn(payload))
        except (concurrent.futures.TimeoutError, TimeoutError) as exc:
            return _WorkerOutcome(
                failure_type="timeout",
                description=f"{type(exc).__name__}: {exc}",
            )
        except Exception as exc:
            return _WorkerOutcome(
                failure_type="error",
                description=f"{type(exc).__name__}: {exc}",
            )

    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, payload)
        try:
            return _WorkerOutcome(result=future.result(timeout=timeout_s))
        except concurrent.futures.TimeoutError:
            for proc in list(getattr(pool, "_processes", {}).values()):
                try:
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=5)
                except Exception:
                    pass
            pool.shutdown(wait=False, cancel_futures=True)
            return _WorkerOutcome(
                failure_type="timeout",
                description=f"exceeded per-run time limit of {timeout_s}s",
            )
        except Exception as exc:
            return _WorkerOutcome(
                failure_type="error",
                description=f"{type(exc).__name__}: {exc}",
            )


def run_static_worker(
    scenario: gen.ScenarioParams,
    config: Config,
    seed: int,
    method: str,
    *,
    timeout_s: float = DEFAULT_PER_RUN_TIMEOUT_S,
    in_process: bool = False,
) -> _WorkerOutcome:
    return run_one_worker(
        static_worker,
        {"scenario": scenario, "config": config, "seed": seed, "method": method},
        timeout_s=timeout_s,
        in_process=in_process,
    )


def run_dynamic_worker(
    scenario: gen.ScenarioParams,
    config: Config,
    seed: int,
    method: str,
    sim_params: sim.SimParams,
    *,
    timeout_s: float = DEFAULT_PER_RUN_TIMEOUT_S,
    in_process: bool = False,
    config_id: str = "",
) -> _WorkerOutcome:
    return run_one_worker(
        dynamic_worker,
        {
            "scenario": scenario,
            "config": config,
            "seed": seed,
            "method": method,
            "sim_params": sim_params,
            "config_id": config_id,
        },
        timeout_s=timeout_s,
        in_process=in_process,
    )


def run_b5_solve(
    scenario: gen.ScenarioParams,
    config: Config,
    seed: int,
    config_id: str,
    *,
    timeout_s: float = DEFAULT_PER_RUN_TIMEOUT_S,
    in_process: bool = False,
) -> B5SolveRecord:
    """Run one B5 solve; the only B5 solve for this configured seed."""
    outcome = run_one_worker(
        b5_worker,
        {
            "scenario": scenario,
            "config": config,
            "seed": seed,
            "config_id": config_id,
        },
        timeout_s=timeout_s,
        in_process=in_process,
    )
    if outcome.failure_type is not None:
        return B5SolveRecord(
            config_id=config_id,
            seed=seed,
            error=outcome.description,
            failure_type=outcome.failure_type,
            status=None,
            label=None,
        )
    return outcome.result


# ---------------------------------------------------------------------------
# FailureLog (S9 schema, per-run D38 counter)
# ---------------------------------------------------------------------------
class FailureLog:
    """S9 failure rows with per-run deduplication and D38 counting.

    ``consecutive_excluded`` resets on a non-excluded replication.  Only a
    timeout or worker-error exclusion increments it.  A B5 ``solver_failed``
    row does not increment; a B5 timeout is a timeout and does.
    """

    def __init__(
        self,
        run_id: str = "",
        stage: str = "",
        *,
        clock: Callable[[], str] = _utc_now_iso,
    ) -> None:
        self.run_id = run_id
        self.stage = stage
        self._rows: list[dict[str, Any]] = []
        self._dedupe: set[tuple[str, str, int, str]] = set()
        self.consecutive_excluded: int = 0
        self._clock = clock

    @property
    def rows(self) -> list[dict[str, Any]]:
        return list(self._rows)

    @property
    def row_count(self) -> int:
        return len(self._rows)

    @property
    def stop_required(self) -> bool:
        return self.consecutive_excluded >= D38_STOP_THRESHOLD

    @property
    def should_stop(self) -> bool:
        return self.stop_required

    @property
    def d38_stop_required(self) -> bool:
        return self.stop_required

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
        stage: Optional[str] = None,
        timestamp_utc: Optional[str] = None,
    ) -> bool:
        """Append one failure row; return False when deduplicated.

        Deduplication is on ``(config_id, method, seed, failure_type)`` as the
        design requires.  A duplicate does not increment the D38 counter.
        """
        if failure_type not in {"error", "timeout", "constraint_violation", "solver_failed"}:
            raise ValueError(f"unknown failure_type: {failure_type!r}")
        key = (str(config_id), str(method), int(seed), str(failure_type))
        if key in self._dedupe:
            return False
        self._dedupe.add(key)

        if failure_type in {"timeout", "error"}:
            self.consecutive_excluded += 1
        # solver_failed and constraint_violation do not increment D38.
        v = violations or {}
        row = {
            "experiment": experiment,
            "config_id": config_id,
            "method": method,
            "seed": int(seed),
            "failure_type": failure_type,
            "description": description,
            "viol_ineligible": int(v.get("ineligible", 0)),
            "viol_over_capacity": int(v.get("over_capacity", 0)),
            "viol_overlap": int(v.get("overlap", 0)),
            "viol_duplicate": int(v.get("duplicate", 0)),
            "run_id": self.run_id,
            "stage": self.stage if stage is None else stage,
            "timestamp_utc": timestamp_utc or self._clock(),
            "consecutive_excluded": self.consecutive_excluded,
        }
        self._rows.append(row)
        return True

    def add_failure(self, **kwargs: Any) -> bool:
        return self.add(**kwargs)

    def note_non_excluded(self) -> None:
        """Reset the per-run consecutive exclusion counter."""
        self.consecutive_excluded = 0

    # Common aliases used by callers/tests.
    mark_success = note_non_excluded
    record_success = note_non_excluded
    reset_consecutive = note_non_excluded

    def write(
        self,
        run_dir: str | os.PathLike[str],
        *,
        role: str = "development",
        config: Any = None,
        seeds: Sequence[int] | None = None,
        sources: Sequence[Any] = (),
        extra: Optional[Mapping[str, Any]] = None,
        development_root: str | os.PathLike[str] | None = None,
        confirmatory_root: str | os.PathLike[str] | None = None,
        stats: Mapping[str, Any] | None = None,
        region: str | None = None,
        overwrite: bool = False,
    ) -> Path:
        path = Path(run_dir) / "failures.csv"
        if development_root is None:
            development_root = path.parent
        if confirmatory_root is None:
            confirmatory_root = path.parent
        return write_s9_csv(
            path,
            self._rows,
            S9_FAILURE_COLUMNS,
            role=role,
            config=config,
            seeds=seeds,
            sources=sources,
            stats=stats,
            extra=extra,
            development_root=development_root,
            confirmatory_root=confirmatory_root,
            region=region,
            overwrite=overwrite,
        )


S9FailureLog = FailureLog


def _all_violations(violations: Mapping[str, int] | None) -> dict[str, int]:
    source = violations or {}
    return {key: int(source.get(key, 0)) for key in _VIOLATION_KEYS}


# ---------------------------------------------------------------------------
# Manifest extras and atomic CSV-then-Manifest writes
# ---------------------------------------------------------------------------
def _config_attr(config: Any, name: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _stats_for_config(config: Any) -> dict[str, Any] | None:
    """Load the S9 frozen statistics settings for a Manifest."""
    stats_path = _config_attr(config, "stats_path", None)
    try:
        if stats_path is not None:
            return load_stats(stats_path)
        return load_stats()
    except Exception:
        return None


def _region_for_config(config: Any) -> str | None:
    raw = _config_attr(config, "raw", None)
    if isinstance(raw, Mapping):
        scenario = raw.get("scenario")
        if isinstance(scenario, Mapping):
            region = scenario.get("region")
            if region is not None:
                return str(region)
    return None


def _analysis_script_hashes() -> dict[str, str]:
    base = Path(__file__).resolve().parent
    hashes: dict[str, str] = {}
    for file_path in sorted(base.glob("*.py")):
        try:
            rel = file_path.relative_to(s9_paths.REPO_ROOT).as_posix()
        except ValueError:
            rel = str(file_path)
        hashes[rel] = sha256_file(file_path)
    return hashes


def build_s9_manifest_extra(
    spec: S9RunSpec,
    config: Any = None,
    *,
    config_id: Optional[str] = None,
    method_ids: Sequence[str] | None = None,
    source_csv: Sequence[str] | str = (),
    row_filter: str = "",
    derivation: str = "",
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build the S9 ``extra`` block required on every result Manifest."""
    methods = tuple(method_ids) if method_ids is not None else tuple(spec.method_ids)
    versions = dict(spec.method_versions) or method_version_map(methods)
    code_hashes = dict(spec.method_code_sha256) or method_code_sha256_map(methods)
    for method_id in methods:
        versions.setdefault(method_id, method_version_for(method_id))
        code_hashes.setdefault(method_id, method_code_sha256(method_id))

    config_sha = _config_attr(config, "config_sha256", "") or ""
    parent_paths = _config_attr(config, "parent_config_paths", ())
    parent_hashes = _config_attr(config, "parent_config_sha256s", ())
    if not parent_paths:
        parent = _config_attr(config, "parent_path", None)
        parent_paths = (parent,) if parent is not None else ()
    if not parent_hashes:
        parent_sha = _config_attr(config, "parent_sha256", "")
        parent_hashes = (parent_sha,) if parent_sha else ()

    family_definitions = dict(spec.family_definitions)
    if not family_definitions:
        family_definitions = dict(DEFAULT_FAMILY_DEFINITIONS)

    source_list = [source_csv] if isinstance(source_csv, str) else list(source_csv)
    result: dict[str, Any] = {
        "experiment": spec.experiment,
        "config_id": config_id or spec.config_id,
        "config_ids": list(spec.config_ids),
        "method_ids": list(methods),
        "method_roles": {
            method_id: spec.method_roles.get(
                method_id, method_role_for(method_id, run_type=spec.run_type)
            )
            for method_id in methods
        },
        "method_versions": versions,
        "method_code_sha256": code_hashes,
        "config_sha256": config_sha,
        "parent_config_paths": [str(path) for path in parent_paths],
        "parent_config_sha256": list(parent_hashes),
        "run_id": spec.run_id,
        "amendment_path": spec.amendment_path,
        "amendment_sha256": spec.amendment_sha256,
        "amendment_ancestor_sha256": spec.amendment_ancestor_sha256,
        "code_git_commit": spec.code_git_commit,
        "freeze_record_sha256": spec.freeze_record_sha256,
        "seed_role": spec.seed_role,
        "seed_range": list(spec.seed_range),
        "family_id": spec.family_id,
        "family_definitions": family_definitions,
        "analysis_script_sha256": _analysis_script_hashes(),
        "worker_model": "fresh_process_per_replication",
        "command_line": shlex.join(sys.argv),
        "evidence_status": spec.evidence_status,
        "source_csv": source_list,
        "row_filter": row_filter,
        "derivation": derivation,
        "derivation_lineage": {
            "source_csv": source_list,
            "row_filter": row_filter,
            "derivation": derivation,
            "analysis_version": "s9-v1",
        },
        "config_hashes": _config_attr(config, "config_hashes", {}),
        "diagnostic_run_id": spec.source_diagnostic_run_id or "",
        "resume_of": spec.resume_of or "",
    }
    result.update(spec.competitor_provenance())
    missing_required = [
        key for key in S9_MANIFEST_EXTRA_KEYS if key not in result
    ]
    if missing_required:  # pragma: no cover - defensive schema assertion
        raise AssertionError(
            f"S9 Manifest extra missing design keys: {missing_required}"
        )
    if extra:
        for key, value in extra.items():
            result[str(key)] = value
    return result


build_manifest_extra = build_s9_manifest_extra


def write_s9_csv(
    path: str | os.PathLike[str],
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    *,
    role: str = "development",
    config: Any = None,
    seeds: Sequence[int] | None = None,
    sources: Sequence[Any] = (),
    solver: Mapping[str, Any] | None = None,
    stats: Mapping[str, Any] | None = None,
    extra: Optional[Mapping[str, Any]] = None,
    development_root: str | os.PathLike[str] = s9_paths.S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = s9_paths.RESULTS_V4_DIR,
    repo_dir: str | os.PathLike[str] | None = None,
    region: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Atomically write a CSV, then its sibling Manifest.

    The CSV rename always precedes the Manifest rename.  With ``overwrite``
    false an existing result or Manifest is never replaced, which is the
    append-only rule for S9 run outputs.  ``overwrite=True`` is reserved for
    the mutable status/failure files of one run.
    """
    result_path = Path(path)
    columns_t = tuple(columns)
    frame = pd.DataFrame(list(rows), columns=list(columns_t))
    if columns_t == tuple(S9_RECOVERY_SOLVER_EVENT_COLUMNS):
        # Blank event fields (markers) must not turn integer columns into floats.
        for column in ("seed", "event_index", "event_time_s", "H", "Delta"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(
                "Int64"
            )
    csv_text = frame.to_csv(index=False)

    written = s9_paths.atomic_write_text(
        result_path,
        csv_text,
        role=role,
        overwrite=overwrite,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
    )
    manifest_payload = build_manifest(
        written,
        config=config,
        seeds=seeds,
        sources=sources,
        solver=solver,
        stats=stats,
        extra=extra,
        repo_dir=repo_dir,
        region=region,
    )
    manifest_path = manifest_path_for(written)
    s9_paths.atomic_write_json(
        manifest_path,
        manifest_payload,
        role=role,
        overwrite=overwrite,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
    )
    return written


write_csv_with_manifest = write_s9_csv


def write_amendment_snapshot(
    run_dir: str | os.PathLike[str],
    *,
    role: str,
    amendment: Amendment | Mapping[str, Any] | None = None,
    bundle: AmendmentBundle | None = None,
    development_root: str | os.PathLike[str] = s9_paths.S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = s9_paths.RESULTS_V4_DIR,
) -> Path:
    """Write the exact amendment artifact(s) used by a run."""
    if bundle is not None:
        # The exact v1/v2 artifacts used by a protected run, plus their hashes.
        payload: dict[str, Any] = {
            "amendment_version": 2,
            "v1": dict(bundle.v1.data),
            "v1_sha256": bundle.v1_sha256,
            "v2": dict(bundle.v2.data),
            "v2_sha256": bundle.v2_sha256,
            "amendment_ancestor_sha256": bundle.amendment_ancestor_sha256,
            "freeze_record": dict(bundle.freeze_record),
            "freeze_record_sha256": bundle.freeze_record_sha256,
        }
    else:
        if amendment is None:
            raise RunStateError("an amendment or bundle is required for a snapshot")
        data = amendment.data if isinstance(amendment, Amendment) else amendment
        # For development the file is the exact approved v1 artifact, not a
        # wrapper.  Its hash is recorded in run.json and the Manifest.
        payload = dict(data)
    return s9_paths.atomic_write_json(
        Path(run_dir) / "amendment_snapshot.json",
        payload,
        role=role,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
        overwrite=False,
    )


# ---------------------------------------------------------------------------
# Run context: run.json, snapshots, outputs, completion
# ---------------------------------------------------------------------------
class S9RunContext:
    """One isolated S9 run directory and its mutable status files."""

    def __init__(
        self,
        spec: S9RunSpec,
        *,
        role: str,
        config: Any = None,
        amendment: Amendment | Mapping[str, Any] | None = None,
        bundle: AmendmentBundle | None = None,
        output_root: str | os.PathLike[str] | None = None,
        development_root: str | os.PathLike[str] = s9_paths.S9_DEVELOPMENT_DIR,
        confirmatory_root: str | os.PathLike[str] = s9_paths.RESULTS_V4_DIR,
        in_process: bool = False,
        per_run_timeout_s: float = DEFAULT_PER_RUN_TIMEOUT_S,
        clock: Callable[[], str] = _utc_now_iso,
    ) -> None:
        self.spec = spec
        self.role = role
        self.seed_role = canonical_role(spec.seed_role)
        self.config = config
        self.amendment = amendment
        self.bundle = bundle
        self.output_root = Path(output_root) if output_root is not None else spec.output_root
        self.development_root = Path(development_root)
        self.confirmatory_root = Path(confirmatory_root)
        self.in_process = in_process
        self.per_run_timeout_s = float(per_run_timeout_s)
        self._clock = clock
        self.stats = _stats_for_config(config)
        self.region = _region_for_config(config)
        self.run_dir: Optional[Path] = None
        self.started_utc = clock()
        self.ended_utc: Optional[str] = None
        self.status = "pending"
        self.exit_code: Optional[int] = None
        self.failures = FailureLog(spec.run_id, spec.run_type, clock=clock)
        self.row_counts: dict[str, int] = {}
        self.written_files: list[Path] = []
        self.raw_rows: list[dict[str, Any]] = []
        self.b5_records: dict[tuple[str, int], B5SolveRecord] = {}
        self.b5_status_events: list[dict[str, Any]] = []
        self._b5_status_event_keys: set[tuple[str, int, str]] = set()
        self._b5_processed_keys: set[tuple[str, int]] = set()
        self._failure_written = False
        # Task-14 recovery evidence.  These are collected from the worker's
        # frozen-game-aware audit and are written only after all publication
        # gates pass.
        self.recovery_identity_rows: list[dict[str, Any]] = []
        self.recovery_donor_event_rows: list[dict[str, Any]] = []
        self.recovery_donor_audit_rows: list[dict[str, Any]] = []
        self.recovery_event_stream_hashes: list[dict[str, Any]] = []
        self.recovery_event_stream_rows: list[dict[str, Any]] = []
        self.recovery_reconciliation: Any = None
        self.solver_event_rows: list[dict[str, Any]] = []
        self._recovery_abort_evidence_written = False

    # -- paths ---------------------------------------------------------
    @property
    def root(self) -> Path:
        if self.output_root is not None:
            return Path(self.output_root)
        if self.seed_role == "development":
            return self.development_root
        return self.confirmatory_root

    def _roots_for_role(self) -> tuple[Path, Path]:
        """Return development/confirmatory roots with ``root`` substituted."""
        if self.seed_role == "development":
            return self.root, self.confirmatory_root
        return self.development_root, self.root

    def create(self) -> "S9RunContext":
        if self.run_dir is not None:
            raise RunIsolationError("run context already created")
        dev_root, conf_root = self._roots_for_role()
        self.run_dir = s9_paths.create_run_dir(
            self.spec.run_id,
            role=self.role,
            development_root=dev_root,
            confirmatory_root=conf_root,
        )
        for subdir in ("static", "exact", "recovery", "reports"):
            (self.run_dir / subdir).mkdir(parents=True, exist_ok=True)
        if self.amendment is not None or self.bundle is not None:
            snapshot = write_amendment_snapshot(
                self.run_dir,
                role=self.role,
                amendment=self.amendment,
                bundle=self.bundle,
                development_root=dev_root,
                confirmatory_root=conf_root,
            )
            self.written_files.append(snapshot)
        self.transition("running")
        return self

    def _run_json_payload(self) -> dict[str, Any]:
        return {
            "run_id": self.spec.run_id,
            "run_type": self.spec.run_type,
            "experiment": self.spec.experiment,
            "config_ids": list(self.spec.config_ids),
            "diagnostic_run_id": self.spec.source_diagnostic_run_id,
            "amendment_sha256": self.spec.amendment_sha256,
            "amendment_ancestor_sha256": self.spec.amendment_ancestor_sha256,
            "amendment_path": self.spec.amendment_path,
            "freeze_record_sha256": self.spec.freeze_record_sha256,
            "code_git_commit": self.spec.code_git_commit,
            "config_sha256": _config_attr(self.config, "config_sha256", ""),
            "parent_config_hashes": dict(self.spec.parent_config_hashes),
            "status": self.status,
            "started_utc": self.started_utc,
            "ended_utc": self.ended_utc,
            "row_counts": dict(sorted(self.row_counts.items())),
            "exit_code": self.exit_code,
            "seed_role": self.spec.seed_role,
            "seed_range": list(self.spec.seed_range),
            "seeds": list(self.spec.seeds),
            "family_id": self.spec.family_id,
            "family_definitions": dict(self.spec.family_definitions),
            "method_ids": list(self.spec.method_ids),
            "method_roles": dict(self.spec.method_roles),
            "method_versions": dict(self.spec.method_versions),
            "method_code_sha256": dict(self.spec.method_code_sha256),
            "worker_model": "fresh_process_per_replication",
            "command_line": shlex.join(sys.argv),
            "evidence_status": self.spec.evidence_status,
            "resume_of": self.spec.resume_of,
            **self.spec.competitor_provenance(),
        }

    def transition(
        self, status: str, *, exit_code: Optional[int] = None
    ) -> Path:
        if status not in S9_RUN_STATUSES:
            raise RunStateError(f"unknown run status: {status!r}")
        if self.run_dir is None:
            raise RunStateError("run directory has not been created")
        if self.status == "complete" and status != "complete":
            raise RunStateError("a complete run is immutable")
        if self.status == "incomplete" and status == "complete":
            raise RunStateError(
                "an incomplete run cannot be completed; "
                "same-freeze resume requires a new run_id"
            )
        if self.status == "incomplete" and status == "running":
            raise RunStateError(
                "an incomplete run cannot be resumed in place; "
                "same-freeze resume requires a new run_id"
            )
        self.status = status
        self.exit_code = exit_code
        if status in {"complete", "incomplete"}:
            self.ended_utc = self._clock()
        payload = self._run_json_payload()
        dev_root, conf_root = self._roots_for_role()
        path = s9_paths.atomic_write_json(
            self.run_dir / "run.json",
            payload,
            role=self.role,
            development_root=dev_root,
            confirmatory_root=conf_root,
            overwrite=True,
        )
        if path not in self.written_files:
            self.written_files.append(path)
        return path

    def write_result_csv(
        self,
        relative_path: str | os.PathLike[str],
        rows: Sequence[Mapping[str, Any]],
        columns: Sequence[str],
        *,
        config_id: Optional[str] = None,
        method_ids: Sequence[str] | None = None,
        sources: Sequence[Any] = (),
        solver: Mapping[str, Any] | None = None,
        stats: Mapping[str, Any] | None = None,
        row_filter: str = "",
        derivation: str = "",
        extra: Optional[Mapping[str, Any]] = None,
        region: str | None = None,
        overwrite: bool = False,
    ) -> Path:
        if self.run_dir is None:
            raise RunStateError("run directory has not been created")
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise RunIsolationError(f"unsafe run-relative output path: {relative}")
        path = self.run_dir / relative
        extra_payload = build_s9_manifest_extra(
            self.spec,
            self.config,
            config_id=config_id,
            method_ids=method_ids,
            source_csv=sources,
            row_filter=row_filter,
            derivation=derivation,
            extra=extra,
        )
        dev_root, conf_root = self._roots_for_role()
        written = write_s9_csv(
            path,
            rows,
            columns,
            role=self.role,
            config=_config_attr(self.config, "raw", self.config),
            seeds=self.spec.seeds,
            sources=sources,
            solver=solver,
            stats=self.stats if stats is None else stats,
            extra=extra_payload,
            development_root=dev_root,
            confirmatory_root=conf_root,
            region=self.region if region is None else region,
            overwrite=overwrite,
        )
        rel = written.relative_to(self.run_dir).as_posix()
        self.row_counts[rel] = len(rows)
        self.written_files.append(written)
        manifest = manifest_path_for(written)
        self.written_files.append(manifest)
        return written

    def flush_failures(self) -> Path:
        if self.run_dir is None:
            raise RunStateError("run directory has not been created")
        if self._failure_written:
            return self.run_dir / "failures.csv"
        extra = build_s9_manifest_extra(
            self.spec,
            self.config,
            source_csv=(),
            row_filter="failure rows for this run_id",
            derivation="S9 FailureLog",
        )
        dev_root, conf_root = self._roots_for_role()
        path = self.failures.write(
            self.run_dir,
            role=self.role,
            config=_config_attr(self.config, "raw", self.config),
            seeds=self.spec.seeds,
            sources=(),
            extra=extra,
            development_root=dev_root,
            confirmatory_root=conf_root,
            stats=self.stats,
            region=self.region,
            overwrite=False,
        )
        rel = path.relative_to(self.run_dir).as_posix()
        self.row_counts[rel] = self.failures.row_count
        if path not in self.written_files:
            self.written_files.append(path)
        manifest = manifest_path_for(path)
        if manifest not in self.written_files:
            self.written_files.append(manifest)
        self._failure_written = True
        return path

    # -- failure/abort helpers ----------------------------------------
    def _check_d38(self, config_id: str, method: str, seed: int) -> None:
        if self.failures.stop_required:
            self.flush_failures()
            self.transition("incomplete", exit_code=EXIT_D38)
            raise D38Stop(
                self.failures.consecutive_excluded,
                self.spec.run_id,
                config_id,
                method,
                seed,
            )

    def add_solver_trace(
        self,
        cell: S9CellRun,
        method: str,
        seed: int,
        worker: S9WorkerResult,
    ) -> None:
        """Append the worker-returned trace rows for one replication.

        A CP-SAT/rolling replication whose worker result carries no trace is a
        measurement failure that prevents publication; it is never imputed.
        """
        trace = worker.solver_trace
        if not trace:
            self.failures.add(
                experiment=self.spec.experiment,
                config_id=cell.config_id,
                method=method,
                seed=seed,
                failure_type="error",
                description="CP-SAT/rolling replication returned no solver trace",
                stage=self.spec.run_type,
            )
            self.flush_failures()
            self.transition("incomplete", exit_code=EXIT_ANALYSIS)
            raise SolverTraceMissingError(
                f"{cell.config_id}/{method}/{seed} has no solver trace"
            )
        for record in trace:
            row = {column: record.get(column) for column in S9_RECOVERY_SOLVER_EVENT_COLUMNS}
            row["run_id"] = self.spec.run_id
            row["config_id"] = cell.config_id
            row["method"] = method
            row["seed"] = int(seed)
            self.solver_event_rows.append(row)

    def add_solver_marker(
        self, cell: S9CellRun, method: str, seed: int, *, reason: str
    ) -> None:
        """Main-process ``timeout``/``worker_error`` marker (no worker memory)."""
        row = {column: None for column in S9_RECOVERY_SOLVER_EVENT_COLUMNS}
        row.update(
            {
                "run_id": self.spec.run_id,
                "config_id": cell.config_id,
                "method": method,
                "seed": int(seed),
                "applied": False,
                "reason": reason,
            }
        )
        self.solver_event_rows.append(row)

    def record_excluded(
        self,
        *,
        config_id: str,
        method: str,
        seed: int,
        failure_type: str,
        description: str,
        stage: Optional[str] = None,
    ) -> bool:
        added = self.failures.add(
            experiment=self.spec.experiment,
            config_id=config_id,
            method=method,
            seed=seed,
            failure_type=failure_type,
            description=description,
            stage=stage or self.spec.run_type,
        )
        if self.failures.stop_required:
            self._check_d38(config_id, method, seed)
        return added

    def note_non_excluded(self) -> None:
        self.failures.note_non_excluded()

    def flush_recovery_evidence_on_abort(self) -> None:
        """Write captured recovery audit evidence before an abort.

        A donor-viability or replay failure must leave evidence behind even
        though the affected raw row is never published.
        """

        if self.run_dir is None or self._recovery_abort_evidence_written:
            return
        self._recovery_abort_evidence_written = True
        outputs: list[
            tuple[str, Sequence[Mapping[str, Any]], Sequence[str], str]
        ] = []
        if self.recovery_donor_event_rows:
            outputs.append(
                (
                    "recovery/s9r_recovery_donor_events.csv",
                    self.recovery_donor_event_rows,
                    S9_DONOR_EVENT_COLUMNS,
                    "event-level donor evidence retained on abort",
                )
            )
        if self.recovery_donor_audit_rows:
            outputs.append(
                (
                    "recovery/s9r_recovery_donor_audit.csv",
                    self.recovery_donor_audit_rows,
                    S9_DONOR_AUDIT_COLUMNS,
                    "per-donor evidence retained on abort",
                )
            )
        if self.solver_event_rows:
            outputs.append(
                (
                    "recovery/s9r_recovery_solver_events.csv",
                    self.solver_event_rows,
                    S9_RECOVERY_SOLVER_EVENT_COLUMNS,
                    "solver trace retained on abort",
                )
            )
        if self.recovery_identity_rows:
            outputs.append(
                (
                    "recovery/s9r_recovery_identity_checks.csv",
                    self.recovery_identity_rows,
                    S9_RECOVERY_IDENTITY_CHECK_COLUMNS,
                    "identity/replay evidence retained on abort",
                )
            )
        for relative, rows, columns, derivation in outputs:
            self.write_result_csv(
                relative,
                rows,
                columns,
                config_id=self.spec.config_id,
                method_ids=tuple(self.spec.method_ids),
                sources=(),
                derivation=derivation,
            )

    def abort_for_violations(
        self,
        *,
        config_id: str,
        method: str,
        seed: int,
        violations: Mapping[str, int],
        description: Optional[str] = None,
    ) -> None:
        counts = _all_violations(violations)
        self.flush_recovery_evidence_on_abort()
        self.failures.add(
            experiment=self.spec.experiment,
            config_id=config_id,
            method=method,
            seed=seed,
            failure_type="constraint_violation",
            description=description
            or (
                f"must-be-feasible method {method!r} produced "
                f"{sum(counts.values())} constraint violation(s)"
            ),
            violations=counts,
            stage=self.spec.run_type,
        )
        self.flush_failures()
        self.transition("incomplete", exit_code=EXIT_VIOLATION)
        raise ConstraintViolationAbort(
            self.spec.experiment, config_id, method, seed, counts
        )

    def abort_for_replay_mismatch(
        self,
        *,
        config_id: str,
        method: str,
        seed: int,
        description: str = "",
    ) -> None:
        """Abort before publication when effective replay is inconsistent."""
        self.flush_recovery_evidence_on_abort()
        self.failures.add(
            experiment=self.spec.experiment,
            config_id=config_id,
            method=method,
            seed=seed,
            failure_type="error",
            description=description
            or (
                "effective event replay did not reproduce the SimRun final "
                "assignment; recovery row is not publishable"
            ),
            stage=self.spec.run_type,
        )
        self.flush_failures()
        self.transition("incomplete", exit_code=EXIT_ANALYSIS)
        raise ReplayMismatchAbort(config_id, method, seed, description)

    def abort_for_donor_viability(
        self,
        *,
        config_id: str,
        method: str,
        seed: int,
        violations: Mapping[str, int],
        donor_failures: int,
    ) -> None:
        """Abort a donor game below L_j after an accepted recovery move."""
        self.abort_for_violations(
            config_id=config_id,
            method=method,
            seed=seed,
            violations=violations,
            description=(
                f"donor viability failure: {int(donor_failures)} donor game(s) "
                "fell below L_j after recovery; a donor failure is a "
                "constraint failure, not a recovery trade-off"
            ),
        )

    # -- completion ----------------------------------------------------
    def complete(
        self,
        *,
        required_files: Sequence[str | os.PathLike[str]] = (),
        write_failures: bool = True,
    ) -> S9RunOutcome:
        if self.run_dir is None:
            raise RunStateError("run directory has not been created")
        if write_failures and not self._failure_written:
            self.flush_failures()
        missing = verify_manifest_completeness(
            self.run_dir, required_files=required_files
        )
        if missing:
            self.transition("incomplete", exit_code=EXIT_MANIFEST)
            raise ManifestCompletenessError(missing, run_dir=self.run_dir)
        exit_code = EXIT_FAILURES if self.failures.row_count else EXIT_OK
        self.transition("complete", exit_code=exit_code)
        return S9RunOutcome(
            run_id=self.spec.run_id,
            run_dir=self.run_dir,
            status=self.status,
            exit_code=exit_code,
            rows=list(self.raw_rows),
            failures=self.failures.rows,
            written_files=list(self.written_files),
        )


RunContext = S9RunContext


def generate_run_id(prefix: str = "s9", *, now: _dt.datetime | None = None) -> str:
    """Generate a unique, path-safe run id (UTC timestamp + random suffix)."""
    moment = now or _dt.datetime.now(_dt.timezone.utc)
    stamp = moment.strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:10]}"


def create_run_context(
    spec: S9RunSpec,
    *,
    role: str,
    config: Any = None,
    amendment: Amendment | Mapping[str, Any] | None = None,
    bundle: AmendmentBundle | None = None,
    output_root: str | os.PathLike[str] | None = None,
    development_root: str | os.PathLike[str] = s9_paths.S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = s9_paths.RESULTS_V4_DIR,
    in_process: bool = False,
    per_run_timeout_s: float = DEFAULT_PER_RUN_TIMEOUT_S,
    clock: Callable[[], str] = _utc_now_iso,
) -> S9RunContext:
    """Create a unique run directory and return its context."""
    context = S9RunContext(
        spec,
        role=role,
        config=config,
        amendment=amendment,
        bundle=bundle,
        output_root=output_root,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
        in_process=in_process,
        per_run_timeout_s=per_run_timeout_s,
        clock=clock,
    )
    return context.create()


# ---------------------------------------------------------------------------
# Raw rows, uniqueness, aggregation
# ---------------------------------------------------------------------------
def build_s9_raw_row(
    worker: S9WorkerResult,
    *,
    experiment: str,
    config_id: str,
    method: str,
    seed: int,
    run_id: str,
    method_role: str,
    family_id: str,
    method_version: str,
    method_code_sha256: str,
    resolved_method_id: str,
    dynamic_rule: str,
    wallclock_utc: Optional[str] = None,
) -> dict[str, Any]:
    """Build one full S9 raw row from a worker result.

    Scoring values come from the worker's unchanged Evaluator/Metrics path.
    ``n_edges`` remains the graph edge count; method search counters are copied
    into their own appended columns and are never used as graph size.
    """
    row = _fill_row(_blank_row(experiment, config_id, method, seed), worker)
    if wallclock_utc is not None:
        row["wallclock_utc"] = wallclock_utc

    info = worker.info
    row["run_id"] = run_id
    row["method_role"] = method_role
    row["family_id"] = family_id
    row["method_version"] = method_version
    row["method_code_sha256"] = method_code_sha256
    row["resolved_method_id"] = resolved_method_id
    row["dynamic_rule"] = dynamic_rule
    for key in S9_SEARCH_COUNTER_COLUMNS:
        row[key] = info.get(key, "")
    row["search_stop_reason"] = info.get(
        "search_stop_reason", SEARCH_STOP_REASON_COMPLETED
    )
    row["time_zero_raw_sha256"] = info.get("time_zero_raw_sha256", "")
    row["donor_games_used"] = info.get("donor_games_used", "")
    row["donor_players_displaced"] = info.get("donor_players_displaced", "")
    row["donor_viability_failures"] = info.get("donor_viability_failures", "")
    row["event_replay_mismatch"] = info.get("event_replay_mismatch", "")

    if is_exact_config_id(config_id):
        # Exact raw gaps are always derived later, never read from the method.
        row["formation_gap"] = math.nan
        row["quality_gap"] = math.nan
        for flag in S9_EXACT_UNDEFINED_FLAGS:
            row[flag] = True

    assert_raw_row_invariants(row, config_id=config_id)
    return row


def assert_unique_raw_keys(
    rows: Sequence[Mapping[str, Any]],
    *,
    key: Sequence[str] = ("config_id", "method", "seed"),
) -> bool:
    """Reject duplicate raw keys rather than averaging them."""
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        values = tuple(row.get(column) for column in key)
        if values in seen:
            raise DuplicateRawKeyError(f"duplicate raw key: {values!r}")
        seen.add(values)
    return True


def assert_single_run_rows(
    rows: Sequence[Mapping[str, Any]], *, run_id: Optional[str] = None
) -> str:
    """Require all rows to belong to one run id (never stitch runs)."""
    ids = {str(row.get("run_id", "")) for row in rows}
    if not ids:
        if run_id is None:
            raise RunStitchingError("no rows and no run_id supplied")
        return run_id
    if len(ids) != 1:
        raise RunStitchingError(f"rows combine multiple run ids: {sorted(ids)}")
    observed = next(iter(ids))
    if run_id is not None and observed != run_id:
        raise RunStitchingError(
            f"rows belong to run {observed!r}, not {run_id!r}"
        )
    return observed


def assert_no_seed_stitching(
    *row_groups: Sequence[Mapping[str, Any]], run_id: Optional[str] = None
) -> str:
    """Refuse to combine seeds from different runs into one analysis frame."""
    combined: list[Mapping[str, Any]] = []
    for group in row_groups:
        combined.extend(group)
    return assert_single_run_rows(combined, run_id=run_id)


_AGG_METRICS: tuple[str, ...] = (
    "formation_rate",
    "fill_rate",
    "min_roster_margin",
    "mean_distance_mi",
    "mean_temporal",
    "formed_count",
    "quality",
    "runtime_s",
    "graph_build_s",
    "runtime_total_s",
    "peak_rss_mb",
    *S9_SEARCH_COUNTER_COLUMNS,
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


def build_aggregate_rows(
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    source_csv: str,
    n_excluded_by_method: Mapping[tuple[str, str], int] | None = None,
) -> list[dict[str, Any]]:
    """Build the S9 long aggregate table from one run's raw rows."""
    excluded = n_excluded_by_method or {}
    groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
    for row in raw_rows:
        key = (
            str(row.get("config_id", "")),
            str(row.get("method", "")),
            str(row.get("method_role", "")),
            str(row.get("family_id", "")),
        )
        groups.setdefault(key, []).append(row)

    output: list[dict[str, Any]] = []
    for (config_id, method, method_role, family_id), rows in groups.items():
        for metric in _AGG_METRICS:
            if metric not in rows[0]:
                continue
            values: list[float] = []
            n_undefined = 0
            flag = f"{metric}_undefined"
            for row in rows:
                value = row.get(metric)
                undefined = bool(row.get(flag, False)) if flag in row else is_blank(value)
                if undefined or is_blank(value):
                    n_undefined += 1
                    continue
                values.append(float(value))
            series = pd.Series(values, dtype="float64")
            defined = len(values)
            output.append(
                {
                    "config_id": config_id,
                    "method": method,
                    "method_role": method_role,
                    "family_id": family_id,
                    "metric": metric,
                    "mean": float(series.mean()) if defined else math.nan,
                    "median": float(series.median()) if defined else math.nan,
                    "sd": float(series.std(ddof=1)) if defined > 1 else math.nan,
                    "n_replications": defined,
                    "n_excluded_failures": int(
                        excluded.get((config_id, method), 0)
                    ),
                    "n_total": len(rows),
                    "n_undefined": n_undefined,
                    "defined_count": defined,
                    "source_csv": source_csv,
                }
            )
    return output


# ---------------------------------------------------------------------------
# Completion checks, claims, and same-freeze resume
# ---------------------------------------------------------------------------
def load_run_json(run_dir: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(run_dir) / "run.json"
    if not path.is_file():
        raise RunStateError(f"run.json is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise RunStateError(f"run.json is not an object: {path}")
    return dict(payload)


def _result_files(run_dir: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in ("*.csv", "*.png"):
        files.extend(run_dir.rglob(pattern))
    return sorted(path for path in files if path.is_file())


def verify_manifest_completeness(
    run_dir: str | os.PathLike[str],
    *,
    required_files: Sequence[str | os.PathLike[str]] = (),
) -> list[str]:
    """Return missing required files and every result file lacking a Manifest.

    When ``run.json`` exists, its ``row_counts`` also acts as a manifest of
    expected outputs: a file listed there cannot disappear without making the
    run incomplete.
    """
    root = Path(run_dir)
    missing: list[str] = []
    for required in required_files:
        candidate = Path(required)
        if not candidate.is_absolute():
            candidate = root / candidate
        if not candidate.is_file():
            missing.append(str(required))

    run_json = root / "run.json"
    if run_json.is_file():
        try:
            payload = json.loads(run_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        row_counts = payload.get("row_counts", {})
        if isinstance(row_counts, Mapping):
            for relative in row_counts:
                candidate = root / str(relative)
                if not candidate.is_file():
                    missing.append(str(relative))

    for result_path in _result_files(root):
        if not manifest_path_for(result_path).is_file():
            missing.append(result_path.relative_to(root).as_posix())
    return list(dict.fromkeys(missing))


def is_run_complete(run_dir: str | os.PathLike[str]) -> bool:
    try:
        payload = load_run_json(run_dir)
    except (RunStateError, json.JSONDecodeError):
        return False
    if payload.get("status") != "complete":
        return False
    return not verify_manifest_completeness(run_dir)


def assert_run_complete(
    run_dir: str | os.PathLike[str],
    *,
    required_files: Sequence[str | os.PathLike[str]] = (),
) -> dict[str, Any]:
    """Require a complete run and return its run.json payload.

    Claims must use this function; a running/incomplete directory, a missing
    required output, or a result file without a sibling Manifest is refused.
    """
    payload = load_run_json(run_dir)
    if payload.get("status") != "complete":
        raise IncompleteRunError(
            f"run {payload.get('run_id')!r} is {payload.get('status')!r}, not complete"
        )
    missing = verify_manifest_completeness(
        run_dir, required_files=required_files
    )
    if missing:
        raise ManifestCompletenessError(missing, run_dir=Path(run_dir))
    return payload


def claim_allowed(
    run_dir: str | os.PathLike[str],
    *,
    required_files: Sequence[str | os.PathLike[str]] = (),
) -> dict[str, Any]:
    """Alias used by claims-ledger code: only a complete run may be claimed."""
    return assert_run_complete(run_dir, required_files=required_files)


def validate_same_freeze_resume(
    previous_run_dir: str | os.PathLike[str],
    *,
    new_run_id: str,
    freeze_record_sha256: str,
    seeds: Sequence[int],
    seed_role: str,
) -> dict[str, Any]:
    """Validate an infrastructure resume under the same freeze.

    The resumed run must have a new run id, the same freeze hash, and the same
    configured seed list.  It must satisfy the full cell rule independently;
    this function never copies rows or seeds from the earlier run.
    """
    previous = load_run_json(previous_run_dir)
    if previous.get("run_id") == new_run_id:
        raise RunResumeError(
            "same-freeze resume requires a new run_id, not the prior one"
        )
    previous_freeze = str(previous.get("freeze_record_sha256", ""))
    if previous_freeze != str(freeze_record_sha256):
        raise RunResumeError(
            "resume freeze hash differs from the previous run; "
            "a method/config/analysis change needs a new amendment and seeds"
        )
    if previous.get("seed_role") != canonical_role(seed_role):
        raise RunResumeError("resume seed role differs from the previous run")
    previous_seeds = tuple(int(seed) for seed in previous.get("seeds", ()))
    if previous_seeds and previous_seeds != tuple(int(seed) for seed in seeds):
        raise RunResumeError(
            "resume must use the same full configured seed list; "
            "seeds may not be stitched across runs"
        )
    previous_range = previous.get("seed_range")
    if not previous_seeds and previous_range:
        expected_range = [min(seeds), max(seeds)] if seeds else []
        if list(previous_range) != expected_range:
            raise RunResumeError(
                "resume seed range differs from the previous run; "
                "seeds may not be stitched across runs"
            )
    return previous


def create_resumed_context(
    previous_run_dir: str | os.PathLike[str],
    spec: S9RunSpec,
    *,
    role: str,
    config: Any = None,
    amendment: Amendment | Mapping[str, Any] | None = None,
    bundle: AmendmentBundle | None = None,
    output_root: str | os.PathLike[str] | None = None,
    development_root: str | os.PathLike[str] = s9_paths.S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = s9_paths.RESULTS_V4_DIR,
    in_process: bool = False,
) -> S9RunContext:
    """Create a new-run-id resume; no result rows are copied."""
    previous = validate_same_freeze_resume(
        previous_run_dir,
        new_run_id=spec.run_id,
        freeze_record_sha256=spec.freeze_record_sha256,
        seeds=spec.seeds,
        seed_role=spec.seed_role,
    )
    if spec.resume_of is None:
        spec = dataclasses.replace(
            spec, resume_of=str(previous.get("run_id", ""))
        )
    return create_run_context(
        spec,
        role=role,
        config=config,
        amendment=amendment,
        bundle=bundle,
        output_root=output_root,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
        in_process=in_process,
    )


# ---------------------------------------------------------------------------
# Cell resolution and high-level run orchestration
# ---------------------------------------------------------------------------
def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _cell_mapping(config: S9Config, config_id: str) -> Mapping[str, Any]:
    """Find a per-cell table that names ``config_id`` (if any)."""

    def walk(value: Any) -> Iterable[Mapping[str, Any]]:
        if isinstance(value, Mapping):
            yield value
            for child in value.values():
                yield from walk(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                yield from walk(child)

    for mapping in walk(config.raw):
        if mapping.get("config_id") == config_id or mapping.get("id") == config_id:
            return mapping
    return {}


def resolve_cells(
    config: S9Config,
    *,
    run_type: str,
    method_roles: Mapping[str, str] | None = None,
) -> list[S9CellRun]:
    """Resolve each canonical config id into a runnable cell."""
    role = _seed_role_for_run_type(run_type)
    cells: list[S9CellRun] = []
    for config_id in config.config_ids:
        cell = _cell_mapping(config, config_id)
        scenario_table = _deep_merge(
            _deep_merge(
                config.base.get("scenario", {}),
                config.raw.get("scenario", {}),
            ),
            cell.get("scenario", {}),
        )
        config_table = _deep_merge(
            _deep_merge(
                config.base.get("config", {}),
                config.raw.get("config", {}),
            ),
            cell.get("config", {}),
        )
        # Compact cell form: n_players/n_games directly on the cell table.
        if "n_players" in cell:
            scenario_table["n_players"] = int(cell["n_players"])
        if "n_games" in cell:
            scenario_table["n_games"] = int(cell["n_games"])
        scenario = _scenario_from(scenario_table)
        engine_config = _config_from(config_table, config.seeds[0])

        methods = tuple(
            cell.get("methods")
            or config.raw.get("methods")
            or config.raw.get("method_ids")
            or config.methods
        )
        if isinstance(methods, str):
            methods = (methods,)
        seeds = tuple(config.seeds)
        # Competitor development/tuning configs carry the development seed role
        # but are dynamic recovery cells, so they simulate as well.
        simulate = role == "recovery" or config_id in S9R_COMPETITOR_CONFIG_IDS
        sim_params = None
        if simulate:
            sim_table = _deep_merge(
                _deep_merge(
                    config.base.get("sim", {}),
                    config.raw.get("sim", {}),
                ),
                cell.get("sim", {}),
            )
            if not sim_table:
                raise S9ConfigError(
                    f"{config_id}: recovery config needs a [sim] table"
                )
            if "cancel_prob" in cell:
                sim_table["cancel_prob"] = float(cell["cancel_prob"])
            sim_params = _sim_from(sim_table)
        cells.append(
            S9CellRun(
                config_id=config_id,
                scenario=scenario,
                config=engine_config,
                methods=tuple(str(method) for method in methods),
                seeds=seeds,
                simulate=simulate,
                sim_params=sim_params,
            )
        )
    return cells


def _status_event(
    record: B5SolveRecord,
    *,
    event_type: str,
    reason: str,
    source_csv: str,
) -> dict[str, Any]:
    return {
        "config_id": record.config_id,
        "seed": record.seed,
        "solver_status": record.status if record.status is not None else "",
        "exact_label": record.label if record.label is not None else "",
        "stage_status": record.stage_status,
        "bound": record.bound if record.bound is not None else "",
        "event_type": event_type,
        "gaps_defined": False,
        "reason": reason,
        "source_csv": source_csv,
    }


def _append_b5_status_event(
    context: S9RunContext, event: Mapping[str, Any]
) -> bool:
    """Append one status event, deduplicated on config/seed/event_type."""
    key = (
        str(event.get("config_id", "")),
        int(event.get("seed", 0)),
        str(event.get("event_type", "")),
    )
    if key in context._b5_status_event_keys:
        return False
    context._b5_status_event_keys.add(key)
    context.b5_status_events.append(dict(event))
    return True


def _b5_failure_type(record: B5SolveRecord) -> str:
    if record.failure_type in {"timeout", "error"}:
        return str(record.failure_type)
    return "solver_failed"


def process_b5_record(
    context: S9RunContext,
    record: B5SolveRecord,
    *,
    source_csv: str,
) -> bool:
    """Apply B5 exact/non-exact/failed handling; return raw-row eligibility.

    A failed B5 writes a ``solver_failed`` failure (no D38 increment) and a
    status event, but no raw row.  A timeout/error writes the corresponding
    failure and status event; a timeout increments D38.  Exact and non-exact
    B5 results must be feasible; a violation aborts the run.
    """
    context.b5_records[(record.config_id, record.seed)] = record

    key = (record.config_id, int(record.seed))
    if key in context._b5_processed_keys:
        # The one solve has already supplied its raw row, failure/status
        # evidence, and exact-reference role.  Reprocessing would double-count
        # D38 resets or duplicate a failure; the record remains the only source.
        return bool(record.produced_raw) and not record.is_failed
    context._b5_processed_keys.add(key)

    if record.failure_type is None and not record.produced_raw:
        # A solve that returned neither a raw assignment nor a failure status
        # is a failed/missing solve, not a successful non-excluded replication.
        record.failure_type = "solver_failed"
        if record.error is None:
            record.error = "B5 produced no raw assignment"

    if record.failure_type in {"timeout", "error"}:
        context.record_excluded(
            config_id=record.config_id,
            method="B5",
            seed=record.seed,
            failure_type=record.failure_type,
            description=record.error or record.failure_type,
            stage=context.spec.run_type,
        )
        event_type = record.failure_type
        _append_b5_status_event(
            context,
            _status_event(
                record,
                event_type=event_type,
                reason=record.error or record.failure_type,
                source_csv=source_csv,
            ),
        )
        return False

    if record.is_failed:
        # B5 solver_failed does not increment the D38 counter.
        context.failures.add(
            experiment=context.spec.experiment,
            config_id=record.config_id,
            method="B5",
            seed=record.seed,
            failure_type="solver_failed",
            description=(
                f"B5 CP-SAT status {record.status!r} marked failed"
            ),
            stage=context.spec.run_type,
        )
        _append_b5_status_event(
            context,
            _status_event(
                record,
                event_type="solver_failed",
                reason=f"solver status {record.status!r} marked failed",
                source_csv=source_csv,
            ),
        )
        return False

    if any(int(value) > 0 for value in record.violations.values()):
        context.abort_for_violations(
            config_id=record.config_id,
            method="B5",
            seed=record.seed,
            violations=record.violations,
            description=(
                "exact/non-exact B5 result must be feasible; "
                f"status={record.status!r} label={record.label!r}"
            ),
        )

    context.note_non_excluded()
    if record.is_non_exact:
        _append_b5_status_event(
            context,
            _status_event(
                record,
                event_type="non_exact",
                reason=f"B5 status {record.status!r} is not exact",
                source_csv=source_csv,
            ),
        )
    return bool(record.produced_raw)


def run_heuristic_replication(
    context: S9RunContext,
    cell: S9CellRun,
    method: str,
    seed: int,
    *,
    method_role: str,
    resolved_method_id: str,
) -> Optional[dict[str, Any]]:
    """Run and policy-check one non-B5 replication, returning its raw row."""
    if cell.simulate:
        assert cell.sim_params is not None
        outcome = run_dynamic_worker(
            cell.scenario,
            cell.config,
            seed,
            method,
            cell.sim_params,
            timeout_s=context.per_run_timeout_s,
            in_process=context.in_process,
            config_id=cell.config_id,
        )
    else:
        outcome = run_static_worker(
            cell.scenario,
            cell.config,
            seed,
            method,
            timeout_s=context.per_run_timeout_s,
            in_process=context.in_process,
        )

    traced = competitor_mechanism_for(method) in ("CPSAT", "Rolling")
    if outcome.failure_type is not None:
        if traced:
            # The main process cannot recover worker memory; it writes a
            # timeout/worker_error marker from the worker outcome instead.
            context.add_solver_marker(
                cell,
                method,
                seed,
                reason="timeout" if outcome.failure_type == "timeout" else "worker_error",
            )
        context.record_excluded(
            config_id=cell.config_id,
            method=method,
            seed=seed,
            failure_type=outcome.failure_type,
            description=outcome.description,
            stage=context.spec.run_type,
        )
        return None

    worker = outcome.result
    if traced:
        context.add_solver_trace(cell, method, seed, worker)
    if worker.error is not None:
        if traced and not worker.solver_trace:
            context.add_solver_marker(cell, method, seed, reason="worker_error")
        context.record_excluded(
            config_id=cell.config_id,
            method=method,
            seed=seed,
            failure_type="error",
            description=str(worker.error),
            stage=context.spec.run_type,
        )
        return None

    if traced and bool(worker.info.get("solver_failed", False)):
        # Any failed solve excludes the replication under ``solver_failed``:
        # no raw row, evidence retained, and no D38 increment (a solver-failed
        # status is not a timeout or worker error).  This is reported, never
        # hidden or retried.
        context.failures.add(
            experiment=context.spec.experiment,
            config_id=cell.config_id,
            method=method,
            seed=seed,
            failure_type="solver_failed",
            description=(
                f"{int(worker.info.get('solver_n_failed', 0))} of "
                f"{int(worker.info.get('solver_n_solves', 0))} attempted solves "
                "failed (INFEASIBLE, UNKNOWN, MODEL_INVALID or construction "
                "error); post-direct-effect assignment retained in the trace"
            ),
            stage=context.spec.run_type,
        )
        return None

    context.note_non_excluded()
    if any(int(value) > 0 for value in worker.violations.values()):
        context.abort_for_violations(
            config_id=cell.config_id,
            method=method,
            seed=seed,
            violations=worker.violations,
        )
    if cell.simulate:
        # R11.13 publication gate: a real effective-replay inconsistency or
        # donor viability failure must never publish a recovery row.  Capture
        # the audit evidence first so an abort retains it.
        capture_recovery_evidence(context, cell, method, seed, worker)
        if bool(worker.info.get("event_replay_mismatch", False)):
            context.abort_for_replay_mismatch(
                config_id=cell.config_id,
                method=method,
                seed=seed,
            )
        donor_failures = int(worker.info.get("donor_viability_failures", 0) or 0)
        if donor_failures:
            context.abort_for_donor_viability(
                config_id=cell.config_id,
                method=method,
                seed=seed,
                violations=worker.violations,
                donor_failures=donor_failures,
            )
    row = build_s9_raw_row(
        worker,
        experiment=context.spec.experiment,
        config_id=cell.config_id,
        method=method,
        seed=seed,
        run_id=context.spec.run_id,
        method_role=method_role,
        family_id=row_family_for_spec(context.spec, cell.config_id),
        method_version=method_version_for(method),
        method_code_sha256=context.spec.method_code_sha256.get(
            method, method_code_sha256(method)
        ),
        resolved_method_id=resolved_method_id,
        dynamic_rule=dynamic_rule_for(method),
    )
    return row


def _method_order(cell: S9CellRun, method_roles: Mapping[str, str]) -> list[str]:
    return list(cell.methods)


def run_cells(
    context: S9RunContext,
    cells: Sequence[S9CellRun],
    *,
    method_roles: Mapping[str, str] | None = None,
    write_outputs: bool = True,
) -> list[dict[str, Any]]:
    """Execute all cells, writing raw and (when applicable) exact status CSVs.

    B5 is solved at most once per exact ``(config_id, seed)``.  The solve is
    performed before the method loop for that seed, then reused for the B5 raw
    row and all exact views.  Heuristic workers never receive an exact-result
    map or a second B5 solve.
    """
    roles = dict(method_roles or context.spec.method_roles)
    rows: list[dict[str, Any]] = []
    status_events: list[dict[str, Any]] = []

    for cell in cells:
        exact_cell = is_exact_config_id(cell.config_id)
        cell_records: dict[int, B5SolveRecord] = {}
        if exact_cell and "B5" in cell.methods:
            source_csv = _raw_relative_path(context, cell.config_id)
            for seed in cell.seeds:
                key = (cell.config_id, int(seed))
                record = context.b5_records.get(key)
                if record is None:
                    # Exactly one timed worker solve for this configured seed.
                    record = run_b5_solve(
                        cell.scenario,
                        cell.config,
                        seed,
                        cell.config_id,
                        timeout_s=context.per_run_timeout_s,
                        in_process=context.in_process,
                    )
                cell_records[seed] = record
                # The same record supplies raw row, D18, status event, and
                # exact reference.  process_b5_record is idempotent per seed.
                process_b5_record(context, record, source_csv=source_csv)

        for method in _method_order(cell, roles):
            role = roles.get(
                method, method_role_for(method, run_type=context.spec.run_type)
            )
            resolved = resolved_method_id_for(
                method, context.spec.resolved_method_ids
            )
            for seed in cell.seeds:
                if method == "B5" and exact_cell:
                    record = cell_records.get(seed)
                    if record is None:
                        record = context.b5_records.get(
                            (cell.config_id, int(seed))
                        )
                    if record is None:
                        # The exact pre-solve above always creates one record
                        # per configured seed.  A missing record is therefore a
                        # run-state defect, never a reason to solve B5 twice.
                        raise RunStateError(
                            "missing one-solve B5 record for "
                            f"{cell.config_id}/{seed}"
                        )
                    if record.is_failed or not record.produced_raw:
                        continue
                    worker = record.to_worker_result()
                    row = build_s9_raw_row(
                        worker,
                        experiment=context.spec.experiment,
                        config_id=cell.config_id,
                        method="B5",
                        seed=seed,
                        run_id=context.spec.run_id,
                        method_role=role,
                        family_id=row_family_for_spec(
                            context.spec, cell.config_id
                        ),
                        method_version=method_version_for("B5"),
                        method_code_sha256=context.spec.method_code_sha256.get(
                            "B5", method_code_sha256("B5")
                        ),
                        resolved_method_id="B5",
                        dynamic_rule="not_applicable",
                    )
                    rows.append(row)
                    continue
                row = run_heuristic_replication(
                    context,
                    cell,
                    method,
                    seed,
                    method_role=role,
                    resolved_method_id=resolved,
                )
                if row is not None:
                    rows.append(row)

    status_events.extend(context.b5_status_events)
    if any(cell.simulate for cell in cells):
        # Task 14 publication gates: one pre-sampled event-stream hash per
        # seed and donor event/detail reconciliation.  Both abort before the
        # recovery raw CSV is written when inconsistent.
        verify_recovery_event_streams(context, cells)
        verify_recovery_donor_audit(context, cells, rows)
    if write_outputs:
        _write_cell_outputs(context, cells, rows, status_events)
    context.raw_rows = list(rows)
    return rows


def _raw_relative_path(context: S9RunContext, config_id: str) -> str:
    if is_exact_config_id(config_id):
        prefix = "s9d" if context.spec.experiment == "S9D" else "s9c"
        return f"exact/{prefix}_exact_raw.csv"
    if context.spec.experiment == "S9R":
        return "recovery/s9r_recovery_raw.csv"
    prefix = "s9d" if context.spec.experiment == "S9D" else "s9c"
    return f"static/{prefix}_static_raw.csv"


def _write_cell_outputs(
    context: S9RunContext,
    cells: Sequence[S9CellRun],
    rows: Sequence[Mapping[str, Any]],
    status_events: Sequence[Mapping[str, Any]],
) -> list[Path]:
    """Write one raw/aggregate file per kind present in this run."""
    written: list[Path] = []
    kinds = []
    for cell in cells:
        if is_exact_config_id(cell.config_id):
            kind = "exact"
        elif cell.simulate:
            kind = "recovery"
        else:
            kind = "static"
        if kind not in kinds:
            kinds.append(kind)

    solver_block = None
    for cell in cells:
        if "B5" in cell.methods:
            solver_block = _solver_block_for(cell.config)
            break

    excluded_counts: dict[tuple[str, str], int] = {}
    for failure in context.failures.rows:
        key = (str(failure.get("config_id", "")), str(failure.get("method", "")))
        excluded_counts[key] = excluded_counts.get(key, 0) + 1

    for kind in kinds:
        kind_rows = [
            row
            for row in rows
            if (
                (kind == "exact" and is_exact_config_id(str(row["config_id"])))
                or (kind == "recovery" and str(row["config_id"]).startswith("S9R"))
                or (
                    kind == "static"
                    and not is_exact_config_id(str(row["config_id"]))
                    and not str(row["config_id"]).startswith("S9R")
                )
            )
        ]
        if kind == "exact":
            prefix = "s9d" if context.spec.experiment == "S9D" else "s9c"
            raw_rel = f"exact/{prefix}_exact_raw.csv"
            agg_rel = f"exact/{prefix}_exact_agg.csv"
            status_rel = f"exact/{prefix}_exact_status_events.csv"
        elif kind == "recovery":
            raw_rel = "recovery/s9r_recovery_raw.csv"
            agg_rel = "recovery/s9r_recovery_agg.csv"
            status_rel = ""
        else:
            prefix = "s9d" if context.spec.experiment == "S9D" else "s9c"
            raw_rel = f"static/{prefix}_static_raw.csv"
            agg_rel = f"static/{prefix}_static_agg.csv"
            status_rel = ""

        assert_unique_raw_keys(kind_rows)
        assert_single_run_rows(kind_rows, run_id=context.spec.run_id)
        for row in kind_rows:
            assert_raw_row_invariants(row)
        raw_path = context.write_result_csv(
            raw_rel,
            kind_rows,
            S9_RAW_COLUMNS,
            config_id=kind_rows[0]["config_id"] if kind_rows else context.spec.config_id,
            method_ids=tuple(dict.fromkeys(row["method"] for row in kind_rows)),
            sources=(),
            solver=solver_block,
            derivation="unchanged Evaluator and metrics",
        )
        written.append(raw_path)
        agg_rows = build_aggregate_rows(
            kind_rows,
            source_csv=raw_rel,
            n_excluded_by_method=excluded_counts,
        )
        agg_path = context.write_result_csv(
            agg_rel,
            agg_rows,
            S9_AGG_COLUMNS,
            config_id=kind_rows[0]["config_id"] if kind_rows else context.spec.config_id,
            method_ids=tuple(dict.fromkeys(row["method"] for row in kind_rows)),
            sources=(raw_rel,),
            solver=solver_block,
            derivation="per config/method/metric aggregation of this run's raw rows",
        )
        written.append(agg_path)
        if status_rel:
            status_path = context.write_result_csv(
                status_rel,
                status_events,
                S9_EXACT_STATUS_EVENT_COLUMNS,
                config_id=context.spec.config_id,
                method_ids=("B5",),
                sources=(raw_rel,),
                solver=solver_block,
                derivation="solve-time B5 solver_info from one B5SolveRecord per seed",
            )
            written.append(status_path)
        if kind == "recovery":
            written.extend(
                write_recovery_outputs(
                    context,
                    kind_rows,
                    source_csv=raw_rel,
                )
            )
    return written


def write_recovery_outputs(
    context: S9RunContext,
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    source_csv: str,
) -> list[Path]:
    """Write reliability, summary, lost-game, matched-pair, and donor tables.

    Every table is derived from this run's independent raw rows and failures;
    p=0.20 stays exploratory and p=0.30 is the only possible primary family.
    """

    written: list[Path] = []
    raw_frame = pd.DataFrame(list(raw_rows))
    config_ids = tuple(
        dict.fromkeys(
            config_id
            for config_id in context.spec.config_ids
            if str(config_id).startswith("S9R")
        )
    )
    methods = tuple(context.spec.method_ids)
    planned = tuple(context.spec.seeds)
    failures = context.failures.rows

    reliability = build_recovery_reliability(
        raw_frame,
        planned_seeds=planned,
        config_ids=config_ids,
        methods=methods,
        failures=failures,
    )
    summary = build_recovery_summary(
        raw_frame,
        planned_seeds=planned,
        config_ids=config_ids,
        methods=methods,
        failures=failures,
        reliability=reliability,
        source_csv=source_csv,
    )
    lost_games = build_lost_game_rows(
        raw_frame,
        planned_seeds=planned,
        config_ids=config_ids,
        methods=methods,
        source_csv=source_csv,
    )
    if raw_frame.empty:
        matched_pairs = pd.DataFrame(
            [], columns=list(S9_RECOVERY_MATCHED_PAIR_COLUMNS)
        )
        pair_summary = pd.DataFrame(
            [], columns=list(S9_RECOVERY_PAIR_SUMMARY_COLUMNS)
        )
    else:
        matched_pairs, pair_summary = build_matched_pair_outputs(raw_frame)

    reconciliation = context.recovery_reconciliation
    if reconciliation is None:
        reconciliation = reconcile_donor_audit(
            context.recovery_donor_event_rows,
            context.recovery_donor_audit_rows,
            raw=raw_frame,
            source_csv=source_csv,
        )
        context.recovery_reconciliation = reconciliation
    donor_events = [
        row
        for row in context.recovery_donor_event_rows
        if str(row.get("config_id", "")) in config_ids
    ]
    donor_audit = [
        row
        for row in context.recovery_donor_audit_rows
        if str(row.get("config_id", "")) in config_ids
    ]
    donor_summary = reconciliation.summary
    donor_checks = reconciliation.checks
    event_streams = context.recovery_event_stream_rows

    extra: dict[str, Any] = {
        "d31_comparator": D31_COMPARATOR,
        "recovery_reliability_gate": dict(RECOVERY_GATE_BY_PLANNED),
        "p_roles": {
            "p0.30": "S9_RECOVERY_PRIMARY (only possible confirmatory)",
            "p0.20": "S9_RECOVERY_EXPLORATORY (always exploratory)",
        },
    }
    for config_id in config_ids:
        try:
            applicability = recovery_applicability(
                reliability, config_id=config_id
            )
        except Exception:
            continue
        extra[f"{config_id}_candidate_recovery_applicable"] = (
            applicability.candidate_recovery_applicable
        )
        extra[f"{config_id}_confirmatory_claim_applicable"] = (
            applicability.confirmatory_claim_applicable
        )
        extra[f"{config_id}_evidence_status"] = applicability.evidence_status

    outputs: list[tuple[str, Sequence[Mapping[str, Any]], Sequence[str], str]] = [
        (
            "recovery/s9r_recovery_reliability.csv",
            reliability.to_dict(orient="records"),
            S9_RECOVERY_RELIABILITY_COLUMNS,
            "D17 planned-cell reliability from independent raw rows",
        ),
        (
            "recovery/s9r_recovery_summary.csv",
            summary.to_dict(orient="records"),
            S9_RECOVERY_SUMMARY_COLUMNS,
            "per-seed and pooled recovery summaries",
        ),
        (
            "recovery/s9r_recovery_lost_games.csv",
            lost_games.to_dict(orient="records"),
            S9_RECOVERY_LOST_GAME_COLUMNS,
            "per-seed lost/restored/rate identity evidence",
        ),
        (
            "recovery/s9r_recovery_matched_pairs.csv",
            matched_pairs.to_dict(orient="records"),
            S9_RECOVERY_MATCHED_PAIR_COLUMNS,
            "per-seed matched pairs on mutually defined recovery rates",
        ),
        (
            "recovery/s9r_recovery_pair_summary.csv",
            pair_summary.to_dict(orient="records"),
            S9_RECOVERY_PAIR_SUMMARY_COLUMNS,
            "matched-pair summary (main minus each baseline)",
        ),
        (
            "recovery/s9r_recovery_donor_events.csv",
            donor_events,
            S9_DONOR_EVENT_COLUMNS,
            "event-level donor outcomes",
        ),
        (
            "recovery/s9r_recovery_donor_audit.csv",
            donor_audit,
            S9_DONOR_AUDIT_COLUMNS,
            "per-donor detail (not a summation source)",
        ),
        (
            "recovery/s9r_recovery_donor_summary.csv",
            donor_summary.to_dict(orient="records"),
            S9_DONOR_SUMMARY_COLUMNS,
            "distinct event/game/player donor diagnostics",
        ),
        (
            "recovery/s9r_recovery_donor_reconciliation.csv",
            donor_checks.to_dict(orient="records"),
            S9_DONOR_RECONCILIATION_COLUMNS,
            "event-level donor reconciliation checks",
        ),
        (
            "recovery/s9r_recovery_identity_checks.csv",
            context.recovery_identity_rows,
            S9_RECOVERY_IDENTITY_CHECK_COLUMNS,
            "recovery identity, replay, and time-zero checks",
        ),
        (
            "recovery/s9r_recovery_event_streams.csv",
            event_streams,
            S9_RECOVERY_EVENT_STREAM_COLUMNS,
            "pre-sampled event-stream hash verification",
        ),
        (
            "recovery/s9r_recovery_solver_events.csv",
            [
                row
                for row in context.solver_event_rows
                if str(row.get("config_id", "")) in config_ids
            ],
            S9_RECOVERY_SOLVER_EVENT_COLUMNS,
            "worker-returned per-solve trace (header-only without a solver competitor)",
        ),
    ]
    for relative, rows, columns, derivation in outputs:
        written.append(
            context.write_result_csv(
                relative,
                rows,
                columns,
                config_id=context.spec.config_id,
                method_ids=methods,
                sources=(source_csv,),
                derivation=derivation,
                extra=extra,
            )
        )
    return written


def _run_type_role(run_type: str) -> str:
    role = _seed_role_for_run_type(run_type)
    if role == "development":
        return run_type if run_type in s9_paths.DEVELOPMENT_ROLES else "development"
    if role == "recovery":
        return "recovery"
    return "confirmatory_exact" if "exact" in run_type else "confirmatory_static"


class S9Runner:
    """Convenience wrapper around :func:`run_s9_config`."""

    def __init__(
        self,
        config: S9Config | str | os.PathLike[str],
        *,
        run_type: str,
        run_id: Optional[str] = None,
        amendment: Amendment | Mapping[str, Any] | None = None,
        bundle: AmendmentBundle | None = None,
        output_root: str | os.PathLike[str] | None = None,
        method_roles: Mapping[str, str] | None = None,
        startup_gate: Callable[[], Any] | None = None,
        in_process: bool = False,
        per_run_timeout_s: float = DEFAULT_PER_RUN_TIMEOUT_S,
        **kwargs: Any,
    ) -> None:
        self.config = config
        self.run_type = run_type
        self.run_id = run_id
        self.amendment = amendment
        self.bundle = bundle
        self.output_root = output_root
        self.method_roles = method_roles
        self.startup_gate = startup_gate
        self.in_process = in_process
        self.per_run_timeout_s = per_run_timeout_s
        self.kwargs = kwargs
        self.outcome: S9RunOutcome | None = None
        self.exit_code: int | None = None
        self.run_dir: Path | None = None

    def run(self) -> S9RunOutcome:
        outcome = run_s9_config(
            self.config,
            run_type=self.run_type,
            run_id=self.run_id,
            amendment=self.amendment,
            bundle=self.bundle,
            output_root=self.output_root,
            method_roles=self.method_roles,
            startup_gate=self.startup_gate,
            in_process=self.in_process,
            per_run_timeout_s=self.per_run_timeout_s,
            **self.kwargs,
        )
        self.outcome = outcome
        self.exit_code = outcome.exit_code
        self.run_dir = outcome.run_dir
        return outcome


def _config_addendum_refs(config: S9Config) -> list[tuple[str, str]]:
    """Addendum (path, sha256) pairs a config file declares for itself."""
    raw = config.raw if isinstance(config.raw, Mapping) else {}
    path = raw.get("recovery_addendum_path")
    digest = raw.get("recovery_addendum_sha256")
    if path is None and digest is None:
        return []
    return [(str(path or ""), str(digest or ""))]


def _competitor_provenance_for_run(
    addendum: Any,
    *,
    config: Any,
    method_ids: Sequence[str],
    development_root: Path,
) -> dict[str, Any]:
    """S9RunSpec provenance kwargs for a competitor-inclusive run.

    Returns an empty mapping for a historical v1-only run, so its run.json and
    Manifests keep their previous shape.
    """
    if addendum is None:
        return {}
    data = addendum.data if hasattr(addendum, "data") else addendum
    result: dict[str, Any] = {
        "recovery_addendum_path": str(getattr(addendum, "path", "") or ""),
        "recovery_addendum_sha256": str(getattr(addendum, "sha256", "") or ""),
    }
    record = data.get("development_selection_record") if isinstance(data, Mapping) else None
    if isinstance(record, Mapping):
        result["development_selection_record_path"] = str(record.get("path", ""))
        result["development_selection_record_sha256"] = str(record.get("sha256", ""))
    selection_file = development_root / ROLLING_SELECTION_FILENAME
    if (
        set(getattr(config, "config_ids", ())) & set(S9R_COMPETITOR_DEV_CONFIG_IDS)
        and selection_file.is_file()
    ):
        result["rolling_selection_path"] = str(selection_file)
        result["rolling_selection_sha256"] = sha256_file(selection_file)
    hashes = competitor_method_code_hashes(method_ids)
    if hashes:
        result["competitor_method_code_hashes"] = hashes
    families = data.get("families") if isinstance(data, Mapping) else None
    if isinstance(families, Mapping) and isinstance(
        data.get("development_to_final_id_map"), Mapping
    ):
        inverse = {
            final: dev for dev, final in data["development_to_final_id_map"].items()
        }
        development = str(getattr(config, "config_ids", ("",))[0]).startswith(
            ("S9R_COMP", "S9R_TUNE")
        )
        definitions = dict(DEFAULT_FAMILY_DEFINITIONS)
        for family_id in ("S9_RECOVERY_MECHANISM", "S9_RECOVERY_RUNTIME"):
            family = families.get(family_id)
            if not isinstance(family, Mapping):
                continue
            pairs = [list(pair) for pair in family.get("ordered_pairs", ())]
            if development:
                pairs = [[inverse.get(m, m) for m in pair] for pair in pairs]
            definitions[family_id] = {
                "ordered_pairs": pairs,
                "metric": family.get("metric"),
                "pair_success_rule": family.get("pair_success_rule"),
            }
        result["family_definitions"] = definitions
    return result


def _rolling_module_constants() -> Mapping[str, Any] | None:
    """Selected rolling constants from the competitor module, if it exists.

    Task 17 creates the module. Until then this returns None and the
    rolling-selection guard fails closed.
    """
    try:
        module = importlib.import_module("engine.methods.s9_recovery_competitors")
    except ImportError:
        return None
    return {
        "SELECTED_H_MINUTES": getattr(module, "SELECTED_H_MINUTES", None),
        "SELECTED_DELTA_MINUTES": getattr(module, "SELECTED_DELTA_MINUTES", None),
    }


def _load_amendment_for_run(
    run_type: str,
    *,
    spec_dir: Path,
    development_dir: Path,
    results_dir: Path,
    run_id: str,
    recovery_addendum_refs: Sequence[tuple[str, str]] | None = None,
) -> tuple[Any, Any]:
    role = _seed_role_for_run_type(run_type)
    if role == "development":
        return (
            require_development_amendment(
                spec_dir=spec_dir,
                development_dir=development_dir,
                run_id=run_id,
            ),
            None,
        )
    return None, require_confirmatory_amendment(
        spec_dir=spec_dir,
        results_dir=results_dir,
        recovery_addendum_refs=recovery_addendum_refs,
    )


def _invoke_startup_gate(
    gate: Callable[..., Any], run_type: str, config: S9Config
) -> Any:
    """Call a zero-argument test gate or a ``(run_type, config)`` gate."""
    import inspect

    try:
        signature = inspect.signature(gate)
        positional = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        if len(positional) >= 2:
            return gate(run_type, config)
    except (TypeError, ValueError):
        pass
    return gate()


def enforce_protected_access(
    bundle: AmendmentBundle,
    *,
    seed_role: str,
    seeds: Sequence[int],
    results_dir: str | os.PathLike[str],
) -> dict[str, Any]:
    """Verify the frozen study and record/verify first seed access.

    Runs after every guard has passed and before any run directory or result
    file exists.  ``verify_frozen_code`` receives approved v2 so the competitor
    module hash is bound at freeze (task 20).  ``register_seed_access`` records
    first access, or accepts an identical same-freeze resume; any other freeze,
    range or study fingerprint is refused.  ``assert_post_access_unchanged``
    then re-checks the recorded access against the freeze record, v2 file and
    frozen code.
    """
    from evaluation.s9 import freeze_guard

    results = Path(results_dir)
    freeze_path = Path(bundle.freeze_record_path)
    freeze_guard.verify_frozen_code(
        bundle.freeze_record,
        repo_root=s9_paths.REPO_ROOT,
        v2_data=bundle.v2.data,
    )
    payload = freeze_guard.register_seed_access(
        role=seed_role,
        seeds=seeds,
        results_dir=results,
        freeze_record_path=freeze_path,
    )
    freeze_guard.assert_post_access_unchanged(
        role=seed_role,
        seeds=seeds,
        results_dir=results,
        freeze_record_path=freeze_path,
        v2_path=bundle.v2.path,
        repo_root=s9_paths.REPO_ROOT,
    )
    return payload
def run_s9_config(
    config: S9Config | str | os.PathLike[str],
    *,
    run_type: str,
    run_id: Optional[str] = None,
    amendment: Amendment | Mapping[str, Any] | None = None,
    bundle: AmendmentBundle | None = None,
    output_root: str | os.PathLike[str] | None = None,
    method_roles: Mapping[str, str] | None = None,
    startup_gate: Callable[[], Any] | None = None,
    in_process: bool = False,
    per_run_timeout_s: float = DEFAULT_PER_RUN_TIMEOUT_S,
    spec_dir: str | os.PathLike[str] = SPEC_DIR,
    development_root: str | os.PathLike[str] = s9_paths.S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = s9_paths.RESULTS_V4_DIR,
    selection_path: str = "candidate",
    source_diagnostic_run_id: Optional[str] = None,
    code_git_commit: str = "",
    freeze_record_sha256: str = "",
    recovery_addendum_path: str | os.PathLike[str] | None = None,
    recovery_addendum_sha256: str | None = None,
    method_filter: Sequence[str] | None = None,
) -> S9RunOutcome:
    """Run one S9 config under the applicable guards.

    ``method_filter`` restricts the run to a subset of the config's methods
    (for example one rolling grid id per run).  Every guard still validates
    the full, unfiltered config; the filter is applied afterwards and must be
    a non-empty, duplicate-free subset of the configured methods.

    Guard failures happen before any run directory is created.  The mandatory
    startup test gate is supplied by task 8's ``test_gates`` module; callers
    may inject the callable for fixed-fixture tests.  There is no force/skip
    flag.
    """
    if isinstance(config, (str, os.PathLike)):
        config = load_s9_config(config, enforce_method_roles=True)
    if not isinstance(config, S9Config):
        raise S9ConfigError("config must be an S9Config or a path to one")

    # Apply the same run-type method separation to an already-loaded config.
    from evaluation.s9.config import _validate_methods_for_role

    _validate_methods_for_role(
        config.config_ids,
        config.methods,
        getattr(config, "path", "<in-memory S9Config>"),
    )

    role = _run_type_role(run_type)
    seed_role = _seed_role_for_run_type(run_type)
    run_id = run_id or generate_run_id("s9d" if seed_role == "development" else "s9c")

    # Guards first: no run directory or result file exists before this point.
    # The mandatory test gate runs before even the v1 lock is written.
    assert_disjoint_seed_sets()
    if startup_gate is None:
        try:
            gate_module = importlib.import_module("evaluation.s9.test_gates")
        except Exception as exc:
            return S9RunOutcome(
                run_id=run_id,
                run_dir=None,
                status="incomplete",
                exit_code=EXIT_TEST_GATE,
                message=(
                    "the mandatory S9 startup test gate is unavailable "
                    f"(evaluation.s9.test_gates); there is no bypass: {exc}"
                ),
            )
        gate_callable = getattr(gate_module, "run_startup_gate", None)
        if gate_callable is None:
            return S9RunOutcome(
                run_id=run_id,
                run_dir=None,
                status="incomplete",
                exit_code=EXIT_TEST_GATE,
                message="evaluation.s9.test_gates.run_startup_gate is missing",
            )
        startup_gate = lambda: gate_callable(run_type, config)
    try:
        gate_result = _invoke_startup_gate(startup_gate, run_type, config)
    except Exception as exc:
        return S9RunOutcome(
            run_id=run_id,
            run_dir=None,
            status="incomplete",
            exit_code=EXIT_TEST_GATE,
            message=f"S9 startup test gate failed: {type(exc).__name__}: {exc}",
        )
    if gate_result not in (None, True, 0):
        return S9RunOutcome(
            run_id=run_id,
            run_dir=None,
            status="incomplete",
            exit_code=EXIT_TEST_GATE,
            message=f"S9 startup test gate failed: {gate_result!r}",
        )

    # Recovery-addendum guards run before any amendment lock or run write.
    # Historical v1-only configs are unaffected; a competitor-inclusive config
    # needs approved v1 plus exactly one approved, terminal addendum.
    recovery_addendum = None
    config_refs = _config_addendum_refs(config)
    if seed_role != "development":
        assert_no_development_only_ids(config.methods)
    elif config_requires_recovery_addendum(config.config_ids, config.methods):
        if recovery_addendum_path is not None or recovery_addendum_sha256 is not None:
            config_refs = [
                (str(recovery_addendum_path or ""), str(recovery_addendum_sha256 or "")),
                *config_refs,
            ]
        if not config_refs:
            raise AmendmentMissingError(
                "a competitor-inclusive config must name exactly one recovery "
                "addendum path and SHA-256"
            )
        first_path, first_sha = config_refs[0]
        assert_single_addendum(config_refs)
        recovery_addendum = require_recovery_addendum(
            v1_sha256=load_v1(spec_dir=Path(spec_dir)).sha256,
            addendum_path=first_path,
            addendum_sha256=first_sha,
            spec_dir=Path(spec_dir),
        )
        assert_recovery_config_matches_addendum(
            recovery_addendum,
            config_ids=config.config_ids,
            method_ids=config.methods,
            config_path=str(config.path),
            config_sha256=config.config_sha256,
        )
        assert_development_selection_matches(recovery_addendum)
        if set(config.config_ids) & set(S9R_COMPETITOR_DEV_CONFIG_IDS):
            assert_rolling_selection_ready(
                recovery_addendum,
                selection_path=Path(development_root) / ROLLING_SELECTION_FILENAME,
                module_constants=_rolling_module_constants(),
            )
    elif config_refs:
        raise AmendmentError(
            "a historical v1-only config may not name a recovery addendum"
        )

    if amendment is None and bundle is None:
        effective_dev_dir = (
            Path(output_root)
            if output_root is not None and seed_role == "development"
            else Path(development_root)
        )
        effective_results_dir = (
            Path(output_root)
            if output_root is not None and seed_role != "development"
            else Path(confirmatory_root)
        )
        amendment, bundle = _load_amendment_for_run(
            run_type,
            spec_dir=Path(spec_dir),
            development_dir=effective_dev_dir,
            results_dir=effective_results_dir,
            run_id=run_id,
            recovery_addendum_refs=config_refs,
        )
        if bundle is not None and set(config.config_ids) & set(
            S9R_COMPETITOR_FINAL_CONFIG_IDS
        ):
            assert_recovery_config_matches_addendum(
                bundle.recovery_addendum,
                config_ids=config.config_ids,
                method_ids=config.methods,
                config_path=str(config.path),
                config_sha256=config.config_sha256,
            )
    amendment_data = (
        bundle.v2.data
        if bundle is not None
        else amendment.data
        if isinstance(amendment, Amendment)
        else amendment
    )
    if amendment_data is None:
        raise AmendmentError("an approved amendment is required")
    if bundle is not None and seed_role == "confirmatory":
        # Approved v2 is authoritative for the selected path (candidate or
        # fallback); the caller-supplied default never overrides it.
        selection_path = str(amendment_data.get("selection_path", selection_path))
    validate_config_seed_list(
        config,
        role=seed_role,
        amendment=amendment_data if seed_role == "development" else None,
    )
    if seed_role == "development":
        from evaluation.s9.amendment_guard import assert_config_matches_amendment

        assert_config_matches_amendment(
            config,
            amendment if amendment is not None else amendment_data,
            role=seed_role,
            output_dir=config.raw.get("output_dir")
            or config.raw.get("output_root")
            or config.raw.get("output_directory"),
        )

    if method_filter is not None:
        wanted = tuple(method_filter)
        unknown = [m for m in wanted if m not in config.methods]
        if not wanted or unknown or len(set(wanted)) != len(wanted):
            raise S9ConfigError(
                "method_filter must be a non-empty, duplicate-free subset of "
                f"the configured methods (refused: {wanted!r}, "
                f"not configured: {unknown})"
            )
        config = dataclasses.replace(config, methods=wanted)

    method_ids = tuple(config.methods)
    roles = {
        method_id: (method_roles or {}).get(
            method_id,
            method_role_for(
                method_id,
                run_type=run_type,
                resolved_method_ids=None,
            ),
        )
        for method_id in method_ids
    }
    versions = method_version_map(method_ids)
    code_hashes = method_code_sha256_map(method_ids)
    resolved = {
        method_id: resolved_method_id_for(method_id) for method_id in method_ids
    }

    if bundle is not None:
        amendment_sha = bundle.v2_sha256
        ancestor_sha = bundle.amendment_ancestor_sha256
        freeze_sha = bundle.freeze_record_sha256
        freeze_record = bundle.freeze_record
        amendment_path = str(bundle.v2.path)
        code_git_commit = code_git_commit or str(
            freeze_record.get("code_git_commit", "")
        )
        amendment_snapshot_arg: Any = None
        bundle_arg: Any = bundle
    else:
        if isinstance(amendment, Amendment):
            amendment_sha = amendment.sha256
            amendment_path = str(amendment.path)
        else:
            amendment_sha = hashlib.sha256(
                _canonical_json(amendment).encode("utf-8")
            ).hexdigest()
            amendment_path = ""
        ancestor_sha = amendment_sha
        freeze_sha = freeze_record_sha256
        amendment_snapshot_arg = amendment
        bundle_arg = None

    spec = S9RunSpec(
        run_id=run_id,
        run_type=run_type,
        experiment=experiment_for_run_type(run_type),
        config_ids=tuple(config.config_ids),
        method_ids=method_ids,
        method_roles=roles,
        seed_role=seed_role,
        family_id=family_for_run_type(
            run_type, config.config_ids, selection_path=selection_path
        ),
        seeds=tuple(config.seeds),
        parent_config_hashes=config.config_hashes,
        source_diagnostic_run_id=source_diagnostic_run_id,
        amendment_sha256=amendment_sha,
        amendment_ancestor_sha256=ancestor_sha,
        amendment_path=amendment_path,
        output_root=Path(output_root) if output_root is not None else None,
        method_versions=versions,
        method_code_sha256=code_hashes,
        resolved_method_ids=resolved,
        evidence_status=evidence_for_run_type(run_type, config.config_ids),
        freeze_record_sha256=freeze_sha,
        code_git_commit=code_git_commit,
        **{
            "family_definitions": {},
            **_competitor_provenance_for_run(
            recovery_addendum
            if recovery_addendum is not None
            else (bundle.recovery_addendum if bundle is not None else None),
            config=config,
            method_ids=method_ids,
            development_root=Path(development_root),
            ),
        },
    )
    try:
        cells = resolve_cells(config, run_type=run_type, method_roles=roles)
    except Exception as exc:
        return S9RunOutcome(
            run_id=run_id,
            run_dir=None,
            status="incomplete",
            exit_code=EXIT_GUARD,
            message=f"config resolution failed: {type(exc).__name__}: {exc}",
        )
    if bundle is not None and seed_role in {"confirmatory", "recovery"}:
        try:
            enforce_protected_access(
                bundle,
                seed_role=seed_role,
                seeds=tuple(config.seeds),
                results_dir=(
                    Path(output_root)
                    if output_root is not None
                    else Path(confirmatory_root)
                ),
            )
        except Exception as exc:
            return S9RunOutcome(
                run_id=run_id,
                run_dir=None,
                status="incomplete",
                exit_code=EXIT_GUARD,
                message=(
                    "protected seed access refused before any write: "
                    f"{type(exc).__name__}: {exc}"
                ),
            )
    context = create_run_context(
        spec,
        role=role,
        config=config,
        amendment=amendment_snapshot_arg,
        bundle=bundle_arg,
        output_root=output_root,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
        in_process=in_process,
        per_run_timeout_s=per_run_timeout_s,
    )
    try:
        run_cells(context, cells, method_roles=roles, write_outputs=True)
        required = _required_outputs_for(spec)
        return context.complete(required_files=required)
    except D38Stop as exc:
        return S9RunOutcome(
            run_id=run_id,
            run_dir=context.run_dir,
            status="incomplete",
            exit_code=EXIT_D38,
            rows=list(context.raw_rows),
            failures=context.failures.rows,
            written_files=list(context.written_files),
            message=str(exc),
        )
    except ConstraintViolationAbort as exc:
        return S9RunOutcome(
            run_id=run_id,
            run_dir=context.run_dir,
            status="incomplete",
            exit_code=EXIT_VIOLATION,
            rows=list(context.raw_rows),
            failures=context.failures.rows,
            written_files=list(context.written_files),
            message=str(exc),
        )
    except (ManifestCompletenessError, IncompleteRunError) as exc:
        return S9RunOutcome(
            run_id=run_id,
            run_dir=context.run_dir,
            status="incomplete",
            exit_code=EXIT_MANIFEST,
            rows=list(context.raw_rows),
            failures=context.failures.rows,
            written_files=list(context.written_files),
            message=str(exc),
        )
    except (RunIsolationError, RunResumeError) as exc:
        return S9RunOutcome(
            run_id=run_id,
            run_dir=context.run_dir,
            status="incomplete",
            exit_code=EXIT_GUARD,
            rows=list(context.raw_rows),
            failures=context.failures.rows,
            written_files=list(context.written_files),
            message=str(exc),
        )
    except Exception as exc:
        context.flush_failures()
        if context.status != "complete":
            context.transition("incomplete", exit_code=EXIT_ANALYSIS)
        return S9RunOutcome(
            run_id=run_id,
            run_dir=context.run_dir,
            status=context.status,
            exit_code=EXIT_ANALYSIS,
            rows=list(context.raw_rows),
            failures=context.failures.rows,
            written_files=list(context.written_files),
            message=f"{type(exc).__name__}: {exc}",
        )


def _required_outputs_for(spec: S9RunSpec) -> tuple[str, ...]:
    required: list[str] = ["run.json", "amendment_snapshot.json", "failures.csv"]
    for config_id in spec.config_ids:
        if is_exact_config_id(config_id):
            prefix = "s9d" if spec.experiment == "S9D" else "s9c"
            required.extend(
                [
                    f"exact/{prefix}_exact_raw.csv",
                    f"exact/{prefix}_exact_agg.csv",
                    f"exact/{prefix}_exact_status_events.csv",
                ]
            )
        elif spec.experiment == "S9R" or str(config_id).startswith("S9R"):
            required.extend(
                [
                    "recovery/s9r_recovery_solver_events.csv",
                    "recovery/s9r_recovery_raw.csv",
                    "recovery/s9r_recovery_agg.csv",
                    "recovery/s9r_recovery_reliability.csv",
                    "recovery/s9r_recovery_summary.csv",
                    "recovery/s9r_recovery_lost_games.csv",
                    "recovery/s9r_recovery_matched_pairs.csv",
                    "recovery/s9r_recovery_pair_summary.csv",
                    "recovery/s9r_recovery_donor_events.csv",
                    "recovery/s9r_recovery_donor_audit.csv",
                    "recovery/s9r_recovery_donor_summary.csv",
                    "recovery/s9r_recovery_donor_reconciliation.csv",
                    "recovery/s9r_recovery_identity_checks.csv",
                    "recovery/s9r_recovery_event_streams.csv",
                ]
            )
        else:
            prefix = "s9d" if spec.experiment == "S9D" else "s9c"
            required.extend(
                [
                    f"static/{prefix}_static_raw.csv",
                    f"static/{prefix}_static_agg.csv",
                ]
            )
    # Preserve order, remove duplicates.
    return tuple(dict.fromkeys(required))


# Short aliases used by callers/tests.
run_config = run_s9_config
run_experiment = run_s9_config


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the S9 exit code."""
    import argparse

    parser = argparse.ArgumentParser(description="S9 experiment runner")
    parser.add_argument("--config", required=True, help="S9 TOML config path")
    parser.add_argument("--run-type", required=True, help="S9 run type")
    parser.add_argument("--run-id", default=None, help="unique run id")
    parser.add_argument("--output-root", default=None, help="S9 output root")
    parser.add_argument(
        "--diagnostic-run-id", default=None, help="source diagnostic run id"
    )
    parser.add_argument(
        "--recovery-addendum-path",
        default=None,
        help="approved recovery addendum path (competitor configs only)",
    )
    parser.add_argument(
        "--recovery-addendum-sha256",
        default=None,
        help="SHA-256 of the approved recovery addendum",
    )
    parser.add_argument(
        "--method-filter",
        default=None,
        help="comma-separated subset of the config's methods to run",
    )
    args = parser.parse_args(argv)
    method_filter = (
        [m.strip() for m in args.method_filter.split(",") if m.strip()]
        if args.method_filter is not None
        else None
    )

    try:
        outcome = run_s9_config(
            args.config,
            run_type=args.run_type,
            run_id=args.run_id,
            output_root=args.output_root,
            source_diagnostic_run_id=args.diagnostic_run_id,
            recovery_addendum_path=args.recovery_addendum_path,
            recovery_addendum_sha256=args.recovery_addendum_sha256,
            method_filter=method_filter,
            in_process=False,
        )
    except TestGateError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_TEST_GATE
    except (
        AmendmentError,
        S9ConfigError,
        ValueError,
        RunIsolationError,
        RunResumeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_GUARD
    if outcome.message:
        print(outcome.message, file=sys.stderr)
    return int(outcome.exit_code)


# ---------------------------------------------------------------------------
# Compatibility aliases used by tests and later analysis modules
# ---------------------------------------------------------------------------
B5Record = B5SolveRecord
S9Run = S9RunContext
run_b5_worker = b5_worker
_run_static_replication = static_worker
_run_dynamic_replication = dynamic_worker

# v3-style constructor aliases for callers that build a record from a worker.
def _b5_record_from_worker(
    worker: S9WorkerResult,
    *,
    config_id: str,
    seed: int,
    **kwargs: Any,
) -> B5SolveRecord:
    return B5SolveRecord.from_worker_result(
        worker, config_id=config_id, seed=seed, **kwargs
    )


B5SolveRecord.from_worker = _b5_record_from_worker  # type: ignore[attr-defined]

__all__.extend(
    [
        "B5Record",
        "S9Run",
        "run_b5_worker",
        "_run_static_replication",
        "_run_dynamic_replication",
        "S9_MANIFEST_EXTRA_KEYS",
        "S9_RUN_JSON_FIELDS",
        "S9_RAW_APPEND_COLUMNS",
        "S9_SEARCH_COUNTER_COLUMNS",
    ]
)

# High-level entry-point aliases used by orchestration scripts.
run_static = run_s9_config
run_exact = run_s9_config
run_recovery = run_s9_config
execute_run = run_s9_config
run_s9 = run_s9_config
S9ExperimentRunner = S9Runner
__all__.extend(
    [
        "run_static",
        "run_exact",
        "run_recovery",
        "execute_run",
        "run_s9",
        "S9ExperimentRunner",
    ]
)


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())

__all__.append("DEFAULT_FAMILY_DEFINITIONS")


# ---------------------------------------------------------------------------
# Candidate development gate (R5.3-R5.6, design "Development gate and fallback")
# ---------------------------------------------------------------------------
CANDIDATE_GATE_CONFIG_IDS: tuple[str, ...] = (
    "S9D_CAND_500x10",
    "S9D_CAND_250x25",
)
CANDIDATE_GATE_DIAGNOSTIC_CONFIG_IDS: tuple[str, ...] = (
    "S9D_STATIC_500x10",
    "S9D_STATIC_250x25",
)
ADDITIVE_NOVELTY_REFERENCE = "S9-Diag-Add-all"
NOVELTY_DECISIONS: tuple[str, ...] = (
    "not_required",
    "pending",
    "proceed",
    "reframe",
    "stop",
)
_CANDIDATE_SIZE_TO_DIAGNOSTIC = {
    "500x10": "S9D_STATIC_500x10",
    "250x25": "S9D_STATIC_250x25",
}


def _candidate_size_token(config_id: str) -> str:
    for token in ("500x10", "250x25"):
        if str(config_id).endswith(token):
            return token
    return ""


def _diagnostic_config_for_candidate(config_id: str) -> str:
    token = _candidate_size_token(config_id)
    return _CANDIDATE_SIZE_TO_DIAGNOSTIC.get(token, str(config_id))


def _gate_frame(data: Any) -> pd.DataFrame:
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return pd.DataFrame(list(data))


def _gate_unique_rows(
    frame: pd.DataFrame, *, config_id: str, method: str
) -> pd.DataFrame:
    if frame.empty:
        return frame
    required = {"config_id", "method", "seed"}
    if not required.issubset(frame.columns):
        return frame.iloc[0:0]
    rows = frame[
        (frame["config_id"].astype(str) == str(config_id))
        & (frame["method"].astype(str) == str(method))
    ]
    if rows.empty:
        return rows
    keys = list(zip(rows["config_id"], rows["method"], rows["seed"]))
    if len(keys) != len(set(keys)):
        raise DuplicateRawKeyError(
            f"duplicate raw key in candidate gate input: {config_id}/{method}"
        )
    return rows


def _gate_metric_value(row: pd.Series, metric: str) -> float:
    value = row.get(metric)
    if is_blank(value):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _gate_paired_metric(
    frame: pd.DataFrame,
    *,
    config_a: str,
    method_a: str,
    config_b: str,
    method_b: str,
    metric: str,
    expected_seeds: Sequence[int],
    frame_b: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Paired metric difference a-b over the exact configured seed set.

    Missing rows/values are not zero.  The mean and strict-improvement count
    are reported only when every expected seed is present and defined; the
    observed counts remain available for the R5.3 completeness checks.
    """
    a = _gate_unique_rows(frame, config_id=config_a, method=method_a)
    b = _gate_unique_rows(
        frame if frame_b is None else frame_b,
        config_id=config_b,
        method=method_b,
    )
    a_by_seed = {int(row["seed"]): _gate_metric_value(row, metric) for _, row in a.iterrows()}
    b_by_seed = {int(row["seed"]): _gate_metric_value(row, metric) for _, row in b.iterrows()}
    expected = tuple(int(seed) for seed in expected_seeds)
    common = sorted(set(a_by_seed).intersection(b_by_seed))
    defined = [
        seed
        for seed in common
        if not math.isnan(a_by_seed[seed]) and not math.isnan(b_by_seed[seed])
    ]
    complete = bool(
        set(expected).issubset(set(defined))
        and len(defined) == len(expected)
    )
    if not complete:
        return {
            "mean": math.nan,
            "n_pairs": len(defined),
            "n_strict_improved": 0,
            "complete": False,
            "seeds": tuple(defined),
        }
    differences = [
        round(a_by_seed[seed] - b_by_seed[seed], 6) for seed in expected
    ]
    return {
        "mean": float(sum(differences) / len(differences)),
        "n_pairs": len(differences),
        "n_strict_improved": int(sum(1 for value in differences if value > 0.0)),
        "complete": True,
        "seeds": expected,
    }


def _gate_failure_counts(
    failures: Any,
    *,
    config_id: str,
    method: str,
) -> tuple[int, int]:
    frame = _gate_frame(failures)
    if frame.empty or not {"method", "failure_type"}.issubset(frame.columns):
        return 0, 0
    rows = frame[frame["method"].astype(str) == str(method)]
    if "config_id" in rows.columns:
        rows = rows[rows["config_id"].astype(str) == str(config_id)]
    n_timeouts = int(
        sum(rows["failure_type"].astype(str) == "timeout")
    )
    n_failures = int(
        sum(rows["failure_type"].astype(str) != "timeout")
    )
    return n_failures, n_timeouts


def _gate_measurements_complete(
    rows: pd.DataFrame,
    *,
    expected_seeds: Sequence[int],
    columns: Sequence[str],
) -> bool:
    if rows.empty:
        return False
    expected = {int(seed) for seed in expected_seeds}
    observed = {int(seed) for seed in rows["seed"]}
    if observed != expected:
        return False
    for column in columns:
        if column not in rows.columns:
            return False
        for value in rows[column]:
            if is_blank(value):
                return False
    return True


def _resolve_all_zero_inputs(
    all_zero: Any,
    *,
    all_zero_source_effect: bool | None,
    all_zero_source_effect_status: str,
    alternative_mechanism_approved: bool,
) -> tuple[bool | None, str, bool]:
    """Accept an AllZeroResult-like object or explicit fields."""
    if all_zero is None:
        return (
            all_zero_source_effect,
            str(all_zero_source_effect_status),
            bool(alternative_mechanism_approved),
        )
    if isinstance(all_zero, Mapping):
        effect = all_zero.get("all_zero_source_effect", all_zero_source_effect)
        status = all_zero.get(
            "all_zero_source_effect_status",
            all_zero.get("status", all_zero_source_effect_status),
        )
        alternative = all_zero.get(
            "alternative_mechanism_approved", alternative_mechanism_approved
        )
    else:
        effect = getattr(
            all_zero, "all_zero_source_effect", all_zero_source_effect
        )
        status = getattr(
            all_zero, "status", all_zero_source_effect_status
        )
        alternative = getattr(
            all_zero,
            "alternative_mechanism_approved",
            alternative_mechanism_approved,
        )
    return effect, str(status), bool(alternative)


def candidate_gate_rows(
    candidate_raw: Any,
    diagnostic_raw: Any = None,
    *,
    run_id: str,
    diagnostic_run_id: str = "",
    method: str,
    selection_path: str = "candidate",
    config_ids: Sequence[str] = CANDIDATE_GATE_CONFIG_IDS,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    failures: Any = None,
    diagnostic_complete: bool = False,
    all_zero: Any = None,
    all_zero_source_effect: bool | None = None,
    all_zero_source_effect_status: str = "undefined_incomplete",
    alternative_mechanism_approved: bool = False,
    exact_gap_available: bool = False,
    exact_gap_undefined_reason: str = "",
    test_gate_passed: bool = False,
    novelty_decision: str | None = None,
    novelty_mechanism_in_prior_work: bool = False,
    fallback_decision_recorded: bool = False,
    fallback_checks_passed: bool = False,
    source_mask_selected: bool = True,
    alternative_mechanism_used: bool = False,
) -> list[dict[str, Any]]:
    """Build the per-primary-size candidate-gate rows (design R5).

    ``selection_path="candidate"`` evaluates the R5.3 per-size gate and the
    study-level gate/confirmatory fields.  ``selection_path="fallback"``
    keeps identity/runtime/measurement fields but marks every R5.3 gate
    field ``not_applicable``: a B3-repair self-comparison is not a gate.
    """
    path = str(selection_path).strip().lower()
    if path not in {"candidate", "fallback"}:
        raise ValueError("selection_path must be 'candidate' or 'fallback'")
    if path == "fallback" and method not in {"S9-B3-repair", "B3-repair"}:
        raise ValueError(
            "fallback gate rows require method S9-B3-repair or B3-repair"
        )

    candidate_df = _gate_frame(candidate_raw)
    diagnostic_df = (
        candidate_df if diagnostic_raw is None else _gate_frame(diagnostic_raw)
    )
    effect, effect_status, alternative = _resolve_all_zero_inputs(
        all_zero,
        all_zero_source_effect=all_zero_source_effect,
        all_zero_source_effect_status=all_zero_source_effect_status,
        alternative_mechanism_approved=alternative_mechanism_approved,
    )
    measured = effect_status == "measured"
    all_zero_value: bool | None = bool(effect) if measured else None
    stop = bool(
        measured and all_zero_value is True and not bool(alternative)
    )

    rows: list[dict[str, Any]] = []
    size_results: list[bool] = []
    for config_id in config_ids:
        diagnostic_config_id = _diagnostic_config_for_candidate(config_id)
        candidate_rows = _gate_unique_rows(
            candidate_df, config_id=config_id, method=method
        )
        n_seeds = int(candidate_rows["seed"].nunique()) if not candidate_rows.empty else 0
        n_failures, n_timeouts = _gate_failure_counts(
            failures, config_id=config_id, method=method
        )

        violations = {
            key: 0 for key in ("ineligible", "over_capacity", "overlap", "duplicate")
        }
        for key in violations:
            column = f"viol_{key}"
            if column in candidate_rows.columns:
                violations[key] = int(
                    pd.to_numeric(candidate_rows[column], errors="coerce")
                    .fillna(0)
                    .sum()
                )

        runtime_complete = _gate_measurements_complete(
            candidate_rows,
            expected_seeds=expected_seeds,
            columns=("runtime_s",),
        )
        if path == "candidate":
            # R10.2: n_edges is the graph size; candidate-edge measurements
            # are the method's own search counters.  Both must be present.
            candidate_edges_complete = _gate_measurements_complete(
                candidate_rows,
                expected_seeds=expected_seeds,
                columns=("n_edges",) + tuple(S9_SEARCH_COUNTER_COLUMNS),
            )
        else:
            # The B3-repair fallback has no S9 search counters; its
            # candidate-edge measurement is the unchanged graph edge count.
            candidate_edges_complete = _gate_measurements_complete(
                candidate_rows,
                expected_seeds=expected_seeds,
                columns=("n_edges",),
            )

        if path == "candidate":
            vs_repair = _gate_paired_metric(
                candidate_df,
                config_a=config_id,
                method_a=method,
                config_b=config_id,
                method_b="B3-repair",
                metric="formation_rate",
                expected_seeds=expected_seeds,
            )
            # S9-Diag-Add-all is the fixed novelty reference.  It normally
            # lives in the diagnostic run at the matching primary size; allow
            # same-config fixtures as a convenience.
            additive_frame = diagnostic_df
            additive_config = diagnostic_config_id
            if _gate_unique_rows(
                additive_frame,
                config_id=additive_config,
                method=ADDITIVE_NOVELTY_REFERENCE,
            ).empty and not _gate_unique_rows(
                candidate_df,
                config_id=config_id,
                method=ADDITIVE_NOVELTY_REFERENCE,
            ).empty:
                additive_frame = candidate_df
                additive_config = config_id
            vs_additive = _gate_paired_metric(
                candidate_df,
                config_a=config_id,
                method_a=method,
                config_b=additive_config,
                method_b=ADDITIVE_NOVELTY_REFERENCE,
                metric="formation_rate",
                expected_seeds=expected_seeds,
                frame_b=additive_frame,
            )
            mean_vs_repair = vs_repair["mean"]
            mean_vs_additive = vs_additive["mean"]
            n_strict = int(vs_repair["n_strict_improved"])
            additive_measured = bool(vs_additive["complete"])
            novelty_required = bool(
                not additive_measured
                or math.isnan(float(mean_vs_additive))
                or float(mean_vs_additive) <= 0.0
                or novelty_mechanism_in_prior_work
            )
            if novelty_decision is None:
                resolved_novelty = (
                    "reframe" if novelty_required else "not_required"
                )
            else:
                resolved_novelty = str(novelty_decision)
                if resolved_novelty not in NOVELTY_DECISIONS:
                    raise ValueError(
                        f"invalid novelty_decision: {novelty_decision!r}"
                    )
            size_gate = bool(
                vs_repair["complete"]
                and n_seeds == len(tuple(expected_seeds))
                and not math.isnan(float(mean_vs_repair))
                and float(mean_vs_repair) > 0.0
                and n_strict >= 3
                and n_failures == 0
                and n_timeouts == 0
                and all(value == 0 for value in violations.values())
                and runtime_complete
                and candidate_edges_complete
            )
            size_results.append(size_gate)
            mean_vs_repair_value: Any = (
                float(mean_vs_repair)
                if not math.isnan(float(mean_vs_repair))
                else math.nan
            )
            mean_vs_additive_value: Any = (
                float(mean_vs_additive)
                if not math.isnan(float(mean_vs_additive))
                else math.nan
            )
            n_strict_value: Any = n_strict
            size_gate_value: Any = size_gate
        else:
            mean_vs_repair_value = "not_applicable"
            mean_vs_additive_value = "not_applicable"
            n_strict_value = "not_applicable"
            size_gate_value = "not_applicable"
            novelty_required = False
            resolved_novelty = "not_required"
            size_results.append(True)

        rows.append(
            {
                "run_id": str(run_id),
                "diagnostic_run_id": str(diagnostic_run_id),
                "config_id": str(config_id),
                "method": str(method),
                "selection_path": path,
                "gate_applicable": path == "candidate",
                "n_seeds": n_seeds,
                "mean_paired_diff_vs_b3repair": mean_vs_repair_value,
                "additive_reference_method": ADDITIVE_NOVELTY_REFERENCE,
                "mean_diff_vs_additive": mean_vs_additive_value,
                "novelty_review_required": bool(novelty_required),
                "novelty_decision": resolved_novelty,
                "diagnostic_complete": bool(diagnostic_complete),
                "all_zero_source_effect": all_zero_value,
                "all_zero_source_effect_status": effect_status,
                "alternative_mechanism_approved": bool(alternative),
                "all_zero_stop_rule_met": stop,
                # Study-level fields are filled after both sizes are known.
                "confirmatory_allowed": False,
                "n_strict_improved": n_strict_value,
                "n_failures": n_failures,
                "n_timeouts": n_timeouts,
                "viol_ineligible": violations["ineligible"],
                "viol_over_capacity": violations["over_capacity"],
                "viol_overlap": violations["overlap"],
                "viol_duplicate": violations["duplicate"],
                "runtime_complete": bool(runtime_complete),
                "candidate_edges_complete": bool(candidate_edges_complete),
                "exact_gap_available": bool(exact_gap_available),
                "exact_gap_undefined_reason": str(exact_gap_undefined_reason or ""),
                "test_gate_passed": bool(test_gate_passed),
                "size_gate_passed": size_gate_value,
                "gate_passed": False,
                "failure_reason": "",
            }
        )

    exact_gap_satisfied = bool(exact_gap_available) or bool(
        str(exact_gap_undefined_reason or "").strip()
    )
    if path == "candidate":
        study_gate: Any = bool(
            all(size_results)
            and bool(test_gate_passed)
            and exact_gap_satisfied
        )
        novelty_ok = all(
            row["novelty_decision"] in {"not_required", "proceed"}
            for row in rows
        )
        confirmatory = bool(
            bool(diagnostic_complete)
            and study_gate
            and not stop
            and novelty_ok
            and bool(source_mask_selected)
            and (
                not alternative_mechanism_used
                or bool(alternative)
            )
        )
    else:
        study_gate = "not_applicable"
        confirmatory = bool(
            bool(diagnostic_complete)
            and not stop
            and bool(fallback_decision_recorded)
            and bool(fallback_checks_passed)
            and bool(test_gate_passed)
        )

    for row in rows:
        row["gate_passed"] = study_gate
        row["confirmatory_allowed"] = confirmatory
        reasons: list[str] = []
        if not diagnostic_complete:
            reasons.append("diagnostic_incomplete")
        if path == "candidate":
            if row["size_gate_passed"] is not True:
                reasons.append("size_gate_failed")
            if not test_gate_passed:
                reasons.append("test_gate_not_passed")
            if not exact_gap_satisfied:
                reasons.append("exact_gap_unavailable")
            if row["novelty_decision"] not in {"not_required", "proceed"}:
                reasons.append("novelty_review_unresolved")
            if not source_mask_selected:
                reasons.append("source_mask_not_selected")
            if alternative_mechanism_used and not alternative:
                reasons.append("alternative_mechanism_not_approved")
        else:
            if not fallback_decision_recorded:
                reasons.append("fallback_decision_not_recorded")
            if not fallback_checks_passed:
                reasons.append("fallback_checks_not_passed")
            if not test_gate_passed:
                reasons.append("test_gate_not_passed")
        if stop:
            reasons.append("all_zero_stop_rule_met")
        # Preserve order while removing duplicates.
        row["failure_reason"] = ";".join(dict.fromkeys(reasons))
    return rows


def build_candidate_gate_rows(
    candidate_raw: Any,
    diagnostic_raw: Any = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Alias returning the candidate-gate row dictionaries."""
    return candidate_gate_rows(candidate_raw, diagnostic_raw, **kwargs)


def build_candidate_gate(
    candidate_raw: Any,
    diagnostic_raw: Any = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Return the candidate-gate rows as a schema-ordered DataFrame."""
    return pd.DataFrame(
        candidate_gate_rows(candidate_raw, diagnostic_raw, **kwargs),
        columns=list(S9_CANDIDATE_GATE_COLUMNS),
    )


def candidate_gate_summary(rows: Any) -> dict[str, Any]:
    """Return the study-level fields shared by both primary-size rows."""
    if isinstance(rows, pd.DataFrame):
        records = rows.to_dict("records")
    else:
        records = list(rows)
    if not records:
        return {
            "diagnostic_complete": False,
            "gate_passed": False,
            "confirmatory_allowed": False,
            "all_zero_source_effect": None,
            "all_zero_source_effect_status": "undefined_incomplete",
            "all_zero_stop_rule_met": False,
        }
    first = records[0]
    keys = (
        "selection_path",
        "gate_applicable",
        "diagnostic_complete",
        "all_zero_source_effect",
        "all_zero_source_effect_status",
        "alternative_mechanism_approved",
        "all_zero_stop_rule_met",
        "gate_passed",
        "confirmatory_allowed",
        "test_gate_passed",
    )
    return {key: first.get(key) for key in keys}


__all__.extend(
    [
        "CANDIDATE_GATE_CONFIG_IDS",
        "CANDIDATE_GATE_DIAGNOSTIC_CONFIG_IDS",
        "ADDITIVE_NOVELTY_REFERENCE",
        "NOVELTY_DECISIONS",
        "candidate_gate_rows",
        "build_candidate_gate_rows",
        "build_candidate_gate",
        "candidate_gate_summary",
    ]
)