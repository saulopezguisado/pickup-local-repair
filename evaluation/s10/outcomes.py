"""S10 per-Replication outcome rules (design "Outcome rules"; mirror of ``evaluation/s9/runner.py``
lines 3767 to 3902; R2.5, R2.8, R2.9, R17.1 to R17.4, R17.9).

``OutcomeRules.apply`` takes the outcome of ``run_one_worker`` for one Replication and either
returns a ``Decision`` (published or excluded) or raises a ``RunStop`` that carries the exit
code. The order of the checks is the order of the S9 function:

1. timeout or worker exception: failure row, excluded, D38 counter +1, solver marker for a traced
   method (runner lines 3790 to 3813);
2. ``worker.error``: failure ``error``, excluded, D38 +1 (3815 to 3825);
3. ``solver_failed``: failure ``solver_failed``, excluded, D38 unchanged (3827 to 3845, R17.9);
4. D38 reset (3847);
5. any Evaluator violation: failure ``constraint_violation`` with the four counts, stop, exit 5
   (3848 to 3853, R17.3);
6. ``event_replay_mismatch`` or ``donor_viability_failures``: ``constraint_violation``, stop,
   exit 5 (design I2; S9 used exit 6 for the replay case, S10 follows the design table);
7. per-seed checks, each a failure row and a stop with exit 6: the method's event-stream hash
   against the reference hash (R2.8) and ``time_zero_raw_sha256`` among LR, LQ-Greedy and Rolling
   (R2.9);
8. the Observer and its must-be-zero Counters: the runner calls ``check_counters`` after
   ``observer.count`` (R9.17, exit 5); a Shadow_Pass failure goes through ``shadow_failure``.

The S9 branch that left evidence files behind on an abort is the runner's job (task 8): the stop
exception carries the failure row, the runner flushes the files.

An instance without an eligible edge is not a failure: its Raw_Row is published with the metrics
the engine leaves undefined (R17.4).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from evaluation.s9.runner import competitor_mechanism_for
from evaluation.s10 import constants as C
from evaluation.s10.failures import SHADOW_TYPES, FailureLog
from evaluation.s10.observer import COUNTER_DEFINITIONS, must_be_zero_failures
from evaluation.s10.outputs import COUNTER_COLUMNS, solver_marker_row, solver_trace_rows

# One list of Counters: the definitions (single source for V1) and the Raw_Row columns agree.
assert tuple(COUNTER_DEFINITIONS) == tuple(COUNTER_COLUMNS)

__all__ = [
    "T0_METHODS",
    "Decision",
    "RunStop",
    "D38Stop",
    "ConstraintStop",
    "SeedCheckStop",
    "SolverTraceMissingStop",
    "SeedChecks",
    "OutcomeRules",
]

#: Methods that all start from B3-repair and so must share one time-zero assignment (R2.9).
T0_METHODS: frozenset[str] = frozenset({C.METHOD_LR, C.METHOD_LQ, C.METHOD_ROLLING})

_VIOLATION_KEYS = ("ineligible", "over_capacity", "overlap", "duplicate")


class RunStop(RuntimeError):
    """The run must stop. The failure row is already in the log; the runner flushes the files."""

    exit_code: int = C.EXIT_VIOLATION

    def __init__(
        self,
        config_id: str,
        method: str,
        seed: int,
        failure_type: str,
        description: str,
    ) -> None:
        self.config_id = str(config_id)
        self.method = str(method)
        self.seed = int(seed)
        self.failure_type = failure_type
        self.description = description
        super().__init__(f"{failure_type} at {config_id}/{method}/{seed}: {description}")


class D38Stop(RunStop):
    """Twenty consecutive timeout or worker-error exclusions (R17.2): exit 10."""

    exit_code = C.EXIT_D38


class ConstraintStop(RunStop):
    """An Evaluator violation, a replay or donor failure, or a must-be-zero Counter: exit 5."""

    exit_code = C.EXIT_VIOLATION


class SeedCheckStop(RunStop):
    """A stream hash or time-zero hash differs within one Cell and seed: exit 6."""

    exit_code = C.EXIT_ANALYSIS


class SolverTraceMissingStop(RunStop):
    """A traced method returned no solver trace although it did not fail: exit 6 (as in S9)."""

    exit_code = C.EXIT_ANALYSIS


@dataclass
class Decision:
    """Result of the outcome rules for one Replication that did not stop the run."""

    status: str  # "published" or "excluded"
    result: Any = None  # the S10WorkerResult when published
    failure_type: Optional[str] = None
    solver_rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def published(self) -> bool:
        return self.status == "published"


class SeedChecks:
    """Per-seed identity checks across the methods of one Cell (R2.8, R2.9). One per run."""

    def __init__(self) -> None:
        self._t0: dict[tuple[str, int], tuple[str, str]] = {}

    def stream_mismatch(self, method_hash: str, reference_hash: str) -> bool:
        return str(method_hash) != str(reference_hash)

    def time_zero_mismatch(
        self, config_id: str, seed: int, method: str, t0_hash: str
    ) -> Optional[tuple[str, str]]:
        """Record ``method``'s hash; return ``(other_method, other_hash)`` when it differs from
        the hash an earlier method of the same Cell and seed recorded, else ``None``."""
        if method not in T0_METHODS:
            return None
        key = (str(config_id), int(seed))
        first = self._t0.get(key)
        if first is None:
            self._t0[key] = (method, str(t0_hash))
            return None
        return None if first[1] == str(t0_hash) else first


class OutcomeRules:
    """The outcome rules of one run. ``log`` is the run's failure log (and D38 counter)."""

    def __init__(self, log: FailureLog, *, experiment: str, stage: str) -> None:
        self.log = log
        self.experiment = experiment
        self.stage = stage
        self.checks = SeedChecks()

    # -- helpers -------------------------------------------------------------------
    def _add(self, **kwargs: Any) -> bool:
        return self.log.add(experiment=self.experiment, stage=self.stage, **kwargs)

    def _stop_if_d38(self, config_id: str, method: str, seed: int) -> None:
        if self.log.stop_required:
            raise D38Stop(
                config_id,
                method,
                seed,
                "timeout_or_error",
                f"{self.log.consecutive_excluded} consecutive timeout or worker-error exclusions",
            )

    def check_counters(
        self,
        counters: Mapping[str, Any],
        *,
        config_id: str,
        method: str,
        seed: int,
        violations: Optional[Mapping[str, int]] = None,
    ) -> None:
        """Step 8 (R9.17): any must-be-zero Counter above 0 is a constraint failure. Writes a
        ``constraint_violation`` row carrying the Counter values and stops with exit 5."""
        bad = must_be_zero_failures(counters)
        if bad:
            listed = ", ".join(f"{k}={v}" for k, v in sorted(bad.items()))
            self.fail_constraint(
                config_id,
                method,
                seed,
                f"must-be-zero Counter(s) not zero: {listed}",
                violations=violations,
                counter_values=dict(counters),
            )

    def shadow_failure(
        self,
        *,
        config_id: str,
        method: str,
        seed: int,
        failure_type: str,
        description: str,
    ) -> bool:
        """Failure row for a Shadow_Pass that did not give a usable result (I3). The type is
        ``shadow_mismatch``, ``shadow_timeout`` or ``shadow_error``. The row is not excluded
        from aggregates, the D38 counter is untouched and the run goes on; the caller withholds
        the gamma Counters. Returns False for a duplicate."""
        if failure_type not in SHADOW_TYPES:
            raise ValueError(f"not a Shadow_Pass failure type: {failure_type!r}")
        return self._add(
            config_id=config_id,
            method=method,
            seed=seed,
            failure_type=failure_type,
            description=description,
        )

    def fail_constraint(
        self,
        config_id: str,
        method: str,
        seed: int,
        description: str,
        *,
        violations: Optional[Mapping[str, int]] = None,
        counter_values: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Write a ``constraint_violation`` row and stop with exit 5 (used for must-be-zero
        Counters by the Observer step, R9.17)."""
        self._add(
            config_id=config_id,
            method=method,
            seed=seed,
            failure_type="constraint_violation",
            description=description,
            violations={k: int((violations or {}).get(k, 0)) for k in _VIOLATION_KEYS},
            counter_values=counter_values,
        )
        raise ConstraintStop(config_id, method, seed, "constraint_violation", description)

    def reference_failure(
        self,
        config_id: str,
        seed: int,
        methods: Sequence[str],
        description: str,
        *,
        failure_type: str = "error",
    ) -> int:
        """A failure of the reference worker (for example ``placement_rejection_limit``, R5.11):
        one excluded row per method of the Cell and seed, none of the methods is run. Returns the
        number of rows added. A D38 stop is raised after the row that reaches the threshold."""
        added = 0
        for method in methods:
            if self._add(
                config_id=config_id,
                method=method,
                seed=seed,
                failure_type=failure_type,
                description=description,
            ):
                added += 1
            self._stop_if_d38(config_id, method, seed)
        return added

    # -- the rules -----------------------------------------------------------------
    def apply(
        self,
        outcome: Any,
        *,
        config_id: str,
        method: str,
        seed: int,
        run_id: str,
        reference_hash: str,
    ) -> Decision:
        traced = competitor_mechanism_for(method) in ("CPSAT", "Rolling")
        solver_rows: list[dict[str, Any]] = []

        # 1. timeout or worker exception (no result at all)
        if outcome.failure_type is not None:
            if traced:
                solver_rows.append(
                    solver_marker_row(
                        run_id=run_id,
                        config_id=config_id,
                        method=method,
                        seed=seed,
                        reason="timeout" if outcome.failure_type == "timeout" else "worker_error",
                    )
                )
            self._add(
                config_id=config_id,
                method=method,
                seed=seed,
                failure_type=outcome.failure_type,
                description=outcome.description,
            )
            self._stop_if_d38(config_id, method, seed)
            return Decision("excluded", failure_type=outcome.failure_type, solver_rows=solver_rows)

        result = outcome.result
        worker = result.worker
        trace = worker.solver_trace

        # 2. the worker returned an error
        if worker.error is not None:
            if traced:
                if trace:
                    solver_rows.extend(
                        solver_trace_rows(
                            trace, run_id=run_id, config_id=config_id, method=method, seed=seed
                        )
                    )
                else:
                    solver_rows.append(
                        solver_marker_row(
                            run_id=run_id,
                            config_id=config_id,
                            method=method,
                            seed=seed,
                            reason="worker_error",
                        )
                    )
            self._add(
                config_id=config_id,
                method=method,
                seed=seed,
                failure_type="error",
                description=str(worker.error),
            )
            self._stop_if_d38(config_id, method, seed)
            return Decision("excluded", failure_type="error", solver_rows=solver_rows)

        if traced:
            if not trace:
                description = "CP-SAT/rolling replication returned no solver trace"
                self._add(
                    config_id=config_id,
                    method=method,
                    seed=seed,
                    failure_type="error",
                    description=description,
                )
                raise SolverTraceMissingStop(config_id, method, seed, "error", description)
            solver_rows.extend(
                solver_trace_rows(trace, run_id=run_id, config_id=config_id, method=method, seed=seed)
            )

        # 3. a failed solve excludes the Replication; D38 is untouched (R17.9)
        if traced and bool(worker.info.get("solver_failed", False)):
            self._add(
                config_id=config_id,
                method=method,
                seed=seed,
                failure_type="solver_failed",
                description=(
                    f"{int(worker.info.get('solver_n_failed', 0))} of "
                    f"{int(worker.info.get('solver_n_solves', 0))} attempted solves failed "
                    "(INFEASIBLE, UNKNOWN, MODEL_INVALID or construction error); "
                    "post-direct-effect assignment retained in the trace"
                ),
            )
            return Decision("excluded", failure_type="solver_failed", solver_rows=solver_rows)

        # 4. the Replication is not excluded: the D38 counter resets
        self.log.note_non_excluded()

        # 5. Evaluator violations
        counts = {k: int(worker.violations.get(k, 0)) for k in _VIOLATION_KEYS}
        if any(v > 0 for v in worker.violations.values()):
            description = (
                f"method {method!r} produced {sum(counts.values())} constraint violation(s)"
            )
            self._add(
                config_id=config_id,
                method=method,
                seed=seed,
                failure_type="constraint_violation",
                description=description,
                violations=counts,
            )
            raise ConstraintStop(config_id, method, seed, "constraint_violation", description)

        # 6. replay mismatch and donor failures
        if bool(worker.info.get("event_replay_mismatch", False)):
            self.fail_constraint(
                config_id,
                method,
                seed,
                "event replay mismatch: effective event replay did not reproduce the SimRun "
                "final assignment; the row is not publishable",
                violations=counts,
            )
        donor_failures = int(worker.info.get("donor_viability_failures", 0) or 0)
        if donor_failures:
            self.fail_constraint(
                config_id,
                method,
                seed,
                f"donor viability failure: {donor_failures} donor game(s) fell below L_j after "
                "recovery; a donor failure is a constraint failure, not a recovery trade-off",
                violations=counts,
            )

        # 7. per-seed checks (R2.8, R2.9)
        audit = worker.info["recovery_audit"]
        if self.checks.stream_mismatch(audit.event_stream_sha256, reference_hash):
            description = (
                f"event-stream hash {audit.event_stream_sha256} differs from the reference hash "
                f"{reference_hash}"
            )
            self._add(
                config_id=config_id,
                method=method,
                seed=seed,
                failure_type="stream_mismatch",
                description=description,
            )
            raise SeedCheckStop(config_id, method, seed, "stream_mismatch", description)
        other = self.checks.time_zero_mismatch(
            config_id, seed, method, str(worker.info.get("time_zero_raw_sha256", ""))
        )
        if other is not None:
            description = (
                f"time_zero_raw_sha256 of {method} differs from that of {other[0]}; LR, "
                "LQ-Greedy and Rolling all start from B3-repair"
            )
            self._add(
                config_id=config_id,
                method=method,
                seed=seed,
                failure_type="time_zero_mismatch",
                description=description,
            )
            raise SeedCheckStop(config_id, method, seed, "time_zero_mismatch", description)

        return Decision("published", result=result, solver_rows=solver_rows)
