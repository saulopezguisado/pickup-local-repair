"""Comparators for S10 tests (design P8): Non_Timing_Column and EventRecord comparison.

``worker_differences`` compares two ``S9WorkerResult`` objects on everything that is not a
Timing_Column. The timing values are ``runtime_s``, ``graph_build_s``, ``runtime_total_s`` and
``peak_rss_mb`` (and, in a solver trace, ``solve_runtime_s`` and ``run_id``). Each returned
string names one difference; an empty list means the results are equal.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Iterable, Mapping

#: Timing_Columns of the glossary that live in the worker result (requirements Glossary).
TIMING_METRICS = frozenset({"runtime_s", "handler_wall_s_mean"})
TIMING_INFO = frozenset({"graph_build_s", "runtime_total_s", "peak_rss_mb"})
TRACE_IGNORED = frozenset({"run_id", "solve_runtime_s"})
EVENT_IGNORED = frozenset({"wall_s"})


def _same(x: Any, y: Any) -> bool:
    """Equality in which NaN equals NaN (an undefined metric is the same in both runs)."""
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        return all(_same(a, b) for a, b in zip(x, y))
    if isinstance(x, float) and isinstance(y, float) and x != x and y != y:
        return True
    return x == y


def event_record_differences(a: Iterable[Any], b: Iterable[Any]) -> list[str]:
    """Differences between two EventRecord sequences on every field except ``wall_s``."""
    a, b = list(a), list(b)
    out: list[str] = []
    if len(a) != len(b):
        return [f"event_log length {len(a)} != {len(b)}"]
    for i, (x, y) in enumerate(zip(a, b)):
        for f in dataclasses.fields(x):
            if f.name in EVENT_IGNORED:
                continue
            if getattr(x, f.name) != getattr(y, f.name):
                out.append(f"event_log[{i}].{f.name}")
    return out


def _trace_differences(a, b) -> list[str]:
    if a is None or b is None:
        return [] if a is b else ["solver_trace presence"]
    if len(a) != len(b):
        return ["solver_trace length"]
    out = []
    for i, (x, y) in enumerate(zip(a, b)):
        for key in sorted(set(x) | set(y)):
            if key in TRACE_IGNORED:
                continue
            if x.get(key) != y.get(key):
                out.append(f"solver_trace[{i}].{key}")
    return out


def _audit_differences(a, b) -> list[str]:
    out = []
    for f in dataclasses.fields(a):
        if f.name.startswith("_"):
            continue
        if getattr(a, f.name) != getattr(b, f.name):
            out.append(f"recovery_audit.{f.name}")
    if a._donor_event_rows != b._donor_event_rows:
        out.append("recovery_audit.donor_event_rows")
    if a._donor_audit_rows != b._donor_audit_rows:
        out.append("recovery_audit.donor_audit_rows")
    return out


def worker_differences(a, b) -> list[str]:
    """Differences between two ``S9WorkerResult`` objects outside the timing values."""
    out: list[str] = []
    for key in sorted(set(a.metrics) | set(b.metrics)):
        if key in TIMING_METRICS:
            continue
        if not _same(a.metrics.get(key), b.metrics.get(key)):
            out.append(f"metrics.{key}")
    for key in sorted(set(a.info) | set(b.info)):
        if key in TIMING_INFO:
            continue
        if key == "recovery_audit":
            if (a.info.get(key) is None) != (b.info.get(key) is None):
                out.append("info.recovery_audit presence")
            elif a.info.get(key) is not None:
                out.extend(_audit_differences(a.info[key], b.info[key]))
            continue
        if a.info.get(key) != b.info.get(key):
            out.append(f"info.{key}")
    if a.violations != b.violations:
        out.append("violations")
    if a.error != b.error:
        out.append("error")
    # ``raw`` is ``tuple(frozenset)``: its order follows the process hash seed, so compare as a set.
    if (None if a.raw is None else set(a.raw)) != (None if b.raw is None else set(b.raw)):
        out.append("raw")
    if (a.evaluation is None) != (b.evaluation is None):
        out.append("evaluation presence")
    elif a.evaluation is not None:
        for name in ("static_obj", "violations"):
            if getattr(a.evaluation, name) != getattr(b.evaluation, name):
                out.append(f"evaluation.{name}")
    if dict(a.solver_info) != dict(b.solver_info):
        out.append("solver_info")
    out.extend(_trace_differences(a.solver_trace, b.solver_trace))
    return out


def sim_run_differences(a, b) -> list[str]:
    """Differences between two ``SimRun`` objects on event log, kickoff status and assignment."""
    out = event_record_differences(a.event_log, b.event_log)
    if a.kickoff_formed != b.kickoff_formed:
        out.append("kickoff_formed")
    if a.final_assignment != b.final_assignment:
        out.append("final_assignment")
    if a.origin_s != b.origin_s:
        out.append("origin_s")
    if (a.failure is None) != (b.failure is None):
        out.append("failure")
    return out
