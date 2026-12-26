"""S10 failure log (design "Other CSVs", "Outcome rules"; R17.1 to R17.3, R17.9, R2.8, R2.9).

The row layout is the S9 failure layout plus two S10 columns, ``excluded_from_aggregates`` and
``counter_values``. The class mirrors ``evaluation.s9.runner.FailureLog`` (lines 2174 to 2290):
rows are de-duplicated on ``(config_id, method, seed, failure_type)``, and the D38 counter goes up
only for a ``timeout`` or ``error`` row and resets when a Replication is published. The S9 class
cannot be used directly because it refuses every failure type that S10 adds (stream and
time-zero mismatches and the three shadow types), and S10 may not edit it.

Failure types and their effect:

=====================  =====================  ==========================================
type                   D38 counter            ``excluded_from_aggregates``
=====================  =====================  ==========================================
``timeout``, ``error`` +1                     True (no Raw_Row)
``solver_failed``      unchanged (R17.9)      True
``constraint_violation``  unchanged           True (the run stops, no Raw_Row)
``stream_mismatch``,
``time_zero_mismatch``  unchanged             True (the run stops, no Raw_Row)
``shadow_mismatch``,
``shadow_timeout``,
``shadow_error``       unchanged              False (the timed row stays in aggregates;
                                              only the gamma Counters are withheld, I3)
=====================  =====================  ==========================================
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional

from evaluation.s9.schemas import S9_FAILURE_COLUMNS

__all__ = [
    "D38_STOP_THRESHOLD",
    "FAILURE_COLUMNS",
    "FAILURE_TYPES",
    "D38_TYPES",
    "SHADOW_TYPES",
    "FailureLog",
    "is_excluded_type",
]

#: Twenty consecutive timeout or worker-error exclusions stop the run (R17.2, S9 decision D38).
D38_STOP_THRESHOLD = 20

FAILURE_COLUMNS: tuple[str, ...] = (*S9_FAILURE_COLUMNS, "excluded_from_aggregates", "counter_values")

#: The four S9 types, then the S10 additions.
FAILURE_TYPES: frozenset[str] = frozenset(
    {
        "error",
        "timeout",
        "constraint_violation",
        "solver_failed",
        "stream_mismatch",
        "time_zero_mismatch",
        "shadow_mismatch",
        "shadow_timeout",
        "shadow_error",
    }
)
D38_TYPES: frozenset[str] = frozenset({"timeout", "error"})
SHADOW_TYPES: frozenset[str] = frozenset({"shadow_mismatch", "shadow_timeout", "shadow_error"})

_VIOLATION_KEYS = ("ineligible", "over_capacity", "overlap", "duplicate")


def is_excluded_type(failure_type: str) -> bool:
    """True when a row of this type removes its Replication from every aggregate (R17.1)."""
    if failure_type not in FAILURE_TYPES:
        raise ValueError(f"unknown failure_type: {failure_type!r}")
    return failure_type not in SHADOW_TYPES


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class FailureLog:
    """S10 failure rows for one run id, with the D38 counter (R17.1 to R17.3)."""

    def __init__(
        self,
        run_id: str = "",
        stage: str = "",
        *,
        clock: Callable[[], str] = _utc_now_iso,
        d38_threshold: int = D38_STOP_THRESHOLD,
    ) -> None:
        self.run_id = run_id
        self.stage = stage
        self.d38_threshold = int(d38_threshold)
        self.consecutive_excluded: int = 0
        self._rows: list[dict[str, Any]] = []
        self._dedupe: set[tuple[str, str, int, str]] = set()
        self._clock = clock

    # -- read side -----------------------------------------------------------------
    @property
    def rows(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._rows]

    @property
    def row_count(self) -> int:
        return len(self._rows)

    @property
    def stop_required(self) -> bool:
        """True from the 20th consecutive timeout or worker-error exclusion (exit 10)."""
        return self.consecutive_excluded >= self.d38_threshold

    @property
    def excluded_keys(self) -> frozenset[tuple[str, str, int]]:
        """``(config_id, method, seed)`` of every Replication removed from aggregates."""
        return frozenset(
            (row["config_id"], row["method"], int(row["seed"]))
            for row in self._rows
            if row["excluded_from_aggregates"]
        )

    # -- write side ----------------------------------------------------------------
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
        counter_values: Optional[Mapping[str, Any]] = None,
        stage: Optional[str] = None,
        timestamp_utc: Optional[str] = None,
    ) -> bool:
        """Append one failure row. Returns False (and changes nothing) for a duplicate."""
        if failure_type not in FAILURE_TYPES:
            raise ValueError(f"unknown failure_type: {failure_type!r}")
        key = (str(config_id), str(method), int(seed), str(failure_type))
        if key in self._dedupe:
            return False
        self._dedupe.add(key)
        if failure_type in D38_TYPES:
            self.consecutive_excluded += 1
        v = violations or {}
        row: dict[str, Any] = {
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
            "excluded_from_aggregates": is_excluded_type(failure_type),
            "counter_values": (
                json.dumps(dict(counter_values), sort_keys=True, default=str)
                if counter_values
                else ""
            ),
        }
        missing = [c for c in FAILURE_COLUMNS if c not in row]
        if missing:  # defensive: the S9 column tuple is the source of truth
            raise AssertionError(f"failure row lacks columns {missing}")
        self._rows.append(row)
        return True

    def note_non_excluded(self) -> None:
        """A Replication was published: reset the D38 counter (runner lines 3833 to 3836)."""
        self.consecutive_excluded = 0
