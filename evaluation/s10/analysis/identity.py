"""Identity comparator (R9.14, R9.15, R9.19, R9.20; design P5 "the identity test"; interpretation I1).

Pilot A (Observer and Shadow_Pass on) is compared with pilot B (both off), Replication by
Replication, on every Non_Timing_Column of the Raw_Row. Excluded, and listed in the verdict:

* the Timing_Columns (``RAW_TIMING_COLUMNS``);
* ``run_id``, which differs between two runs by construction;
* the Counter columns, which the disabled run writes blank (I1);
* ``instrumentation`` and ``shadow_status``, the flags that say which run is which (I1).

Verdict ``blocked`` (the freeze is refused, R9.15 and R9.20) when any of these holds:

1. a Core_Method_Set Replication differs in a compared column, or exists in only one run;
2. a Rolling Replication differs and its two solver traces are identical (every trace column
   except ``run_id`` and ``solve_runtime_s``);
3. the two runs are not one ``on`` run and one ``off`` run;
4. run A has a ``shadow_mismatch`` failure row (design I3, a stricter rule that changes no
   threshold).

A Rolling difference with differing traces is listed and does not block (R9.19): Rolling's
CP-SAT solves have a wall-clock limit.

Command: ``PYTHONPATH=. .venv/bin/python -m evaluation.s10.analysis.identity --run-a <dir> --run-b <dir>``
writes ``analysis/identity_comparison.csv`` and ``analysis/identity_verdict.csv`` into run A's folder,
both with a Manifest and the Evidence_Label ``development``.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import pandas as pd

from evaluation.s10 import constants as C
from evaluation.s10.analysis._cmp import (
    RAW_TIMING_COLUMNS,
    cells_equal,
    context_for_run_json,
    read_text_csv,
)
from evaluation.s10.outputs import COUNTER_COLUMNS, OutputWriter

__all__ = [
    "IDENTITY_COLUMNS",
    "VERDICT_COLUMNS",
    "EXCLUDED_COLUMNS",
    "TRACE_IGNORED",
    "IdentityError",
    "IdentityResult",
    "compare_identity",
    "main",
    "run_identity",
]

#: Columns of ``identity_comparison.csv``: the design columns, then two helper columns.
IDENTITY_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "equal",
    "differing_columns",
    "traces_identical",
    "method_set",
    "blocks_freeze",
)
VERDICT_COLUMNS: tuple[str, ...] = ("item", "value")

EXCLUDED_COLUMNS: tuple[str, ...] = (
    *RAW_TIMING_COLUMNS,
    "run_id",
    *COUNTER_COLUMNS,
    "instrumentation",
    "shadow_status",
)
#: Solver-trace columns that are not compared (R9.15 text of task 11).
TRACE_IGNORED: tuple[str, ...] = ("run_id", "solve_runtime_s")
_KEY = ("config_id", "method", "seed")


class IdentityError(ValueError):
    """The two inputs cannot be compared (different columns, duplicate rows, unknown method)."""


@dataclass
class IdentityResult:
    rows: list[dict[str, Any]]
    verdict: str
    summary: dict[str, Any]
    blocking_reasons: list[str] = field(default_factory=list)

    def verdict_rows(self) -> list[dict[str, Any]]:
        out = [{"item": "verdict", "value": self.verdict}]
        for key, value in self.summary.items():
            out.append({"item": key, "value": value})
        for i, reason in enumerate(self.blocking_reasons, 1):
            out.append({"item": f"blocking_reason_{i}", "value": reason})
        return out


def _method_set(method: str) -> str:
    if method in C.CORE_METHOD_SET:
        return "core"
    if method == C.METHOD_ROLLING:
        return "rolling"
    raise IdentityError(f"method {method!r} is in neither Core_Method_Set nor Rolling")


def _index(frame: pd.DataFrame, name: str) -> dict[tuple[str, str, str], Mapping[str, str]]:
    out: dict[tuple[str, str, str], Mapping[str, str]] = {}
    for rec in frame.to_dict(orient="records"):
        key = (str(rec["config_id"]), str(rec["method"]), str(rec["seed"]))
        if key in out:
            raise IdentityError(f"{name} has two rows for {key}")
        out[key] = rec
    return out


def _trace_index(
    frame: Optional[pd.DataFrame],
) -> dict[tuple[str, str, str], list[tuple[str, ...]]]:
    """Trace rows per Replication, in file order, without the ignored columns."""
    out: dict[tuple[str, str, str], list[tuple[str, ...]]] = {}
    if frame is None or frame.empty:
        return out
    cols = [c for c in frame.columns if c not in TRACE_IGNORED and c not in _KEY]
    for rec in frame.to_dict(orient="records"):
        key = (str(rec["config_id"]), str(rec["method"]), str(rec["seed"]))
        out.setdefault(key, []).append(tuple(str(rec[c]) for c in cols))
    return out


def _traces_equal(a: Sequence[tuple[str, ...]], b: Sequence[tuple[str, ...]]) -> bool:
    return len(a) == len(b) and all(
        len(x) == len(y) and all(cells_equal(p, q) for p, q in zip(x, y)) for x, y in zip(a, b)
    )


def compare_identity(
    raw_a: pd.DataFrame,
    raw_b: pd.DataFrame,
    trace_a: Optional[pd.DataFrame] = None,
    trace_b: Optional[pd.DataFrame] = None,
    failures_a: Optional[pd.DataFrame] = None,
) -> IdentityResult:
    """Compare two pilot runs (frames read as text). See the module text for the rules."""
    if set(raw_a.columns) != set(raw_b.columns):
        raise IdentityError(
            "the two runs have different Raw_Row columns: "
            f"{sorted(set(raw_a.columns) ^ set(raw_b.columns))}"
        )
    compared = [c for c in raw_a.columns if c not in set(EXCLUDED_COLUMNS)]
    idx_a, idx_b = _index(raw_a, "run A"), _index(raw_b, "run B")
    tr_a, tr_b = _trace_index(trace_a), _trace_index(trace_b)

    rows: list[dict[str, Any]] = []
    for key in sorted(set(idx_a) | set(idx_b), key=lambda k: (k[0], k[1], int(k[2]))):
        config_id, method, seed = key
        method_set = _method_set(method)
        ra, rb = idx_a.get(key), idx_b.get(key)
        if ra is None or rb is None:
            diff = ["row_in_run_b_only" if ra is None else "row_in_run_a_only"]
        else:
            diff = [c for c in compared if not cells_equal(ra[c], rb[c])]
        equal = not diff
        if method_set == "rolling":
            traces_identical: Any = "yes" if _traces_equal(tr_a.get(key, []), tr_b.get(key, [])) else "no"
            blocks = (not equal) and traces_identical == "yes"
        else:
            traces_identical = "not_applicable"
            blocks = not equal
        rows.append(
            {
                "config_id": config_id,
                "method": method,
                "seed": int(seed),
                "equal": equal,
                "differing_columns": ";".join(diff),
                "traces_identical": traces_identical,
                "method_set": method_set,
                "blocks_freeze": blocks,
            }
        )

    reasons: list[str] = []
    core = [r for r in rows if r["method_set"] == "core"]
    rolling = [r for r in rows if r["method_set"] == "rolling"]
    core_diff = [r for r in core if not r["equal"]]
    roll_diff = [r for r in rolling if not r["equal"]]
    roll_blocking = [r for r in roll_diff if r["traces_identical"] == "yes"]
    if core_diff:
        reasons.append(
            f"{len(core_diff)} Core_Method_Set Replication(s) differ in a Non_Timing_Column (R9.15)"
        )
    if roll_blocking:
        reasons.append(
            f"{len(roll_blocking)} Rolling Replication(s) differ while their solver traces are identical (R9.20)"
        )
    flags_a = sorted(set(raw_a["instrumentation"])) if "instrumentation" in raw_a else []
    flags_b = sorted(set(raw_b["instrumentation"])) if "instrumentation" in raw_b else []
    if {tuple(flags_a), tuple(flags_b)} != {("on",), ("off",)}:
        reasons.append(
            f"the runs are not one 'on' and one 'off' run (instrumentation values {flags_a} and {flags_b})"
        )
    shadow_rows = 0
    if failures_a is not None and "failure_type" in failures_a.columns:
        shadow_rows = int((failures_a["failure_type"] == "shadow_mismatch").sum())
    if shadow_rows:
        reasons.append(f"run A has {shadow_rows} shadow_mismatch failure row(s) (design I3)")

    verdict = "blocked" if reasons else "pass"
    summary = {
        "n_compared": len(rows),
        "n_equal": sum(1 for r in rows if r["equal"]),
        "n_columns_compared": len(compared),
        "n_core_rows": len(core),
        "n_core_different": len(core_diff),
        "n_rolling_rows": len(rolling),
        "n_rolling_different": len(roll_diff),
        "n_rolling_different_traces_differ": len(roll_diff) - len(roll_blocking),
        "n_rolling_different_traces_identical": len(roll_blocking),
        "shadow_mismatch_rows_run_a": shadow_rows,
        "instrumentation_run_a": ";".join(flags_a),
        "instrumentation_run_b": ";".join(flags_b),
        "excluded_columns": ";".join(EXCLUDED_COLUMNS),
    }
    return IdentityResult(rows=rows, verdict=verdict, summary=summary, blocking_reasons=reasons)


def _load_pilot(run_dir: Path) -> tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame, dict[str, Any]]:
    from evaluation.s10.analysis.common import load_run

    run = load_run(run_dir, allowed_run_types=("pilot",))
    frames = [read_text_csv(p) for p in run.raw_files]
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    solver_path = Path(run_dir) / "solver_events.csv"
    trace = read_text_csv(solver_path) if solver_path.is_file() else None
    failures = read_text_csv(Path(run_dir) / "failures.csv")
    return raw, trace, failures, dict(run.run_json)


def run_identity(
    run_a: str | Path,
    run_b: str | Path,
    *,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    repo_root: str | Path = C.REPO_ROOT,
) -> IdentityResult:
    """Compare two complete pilot run folders and write the two files into run A's ``analysis/``."""
    dir_a, dir_b = Path(run_a), Path(run_b)
    raw_a, trace_a, failures_a, json_a = _load_pilot(dir_a)
    raw_b, trace_b, _failures_b, json_b = _load_pilot(dir_b)
    if json_a.get("run_id") == json_b.get("run_id"):
        raise IdentityError("run A and run B are the same run")
    result = compare_identity(raw_a, raw_b, trace_a, trace_b, failures_a)
    seeds = sorted({int(s) for s in raw_a["seed"]}) if len(raw_a) else []
    context = context_for_run_json(json_a, run_type="pilot", seeds=seeds, evidence_label="development")
    writer = OutputWriter(
        dir_a, context, development_root=development_root, results_root=results_root, repo_dir=repo_root
    )
    sources = [*sorted((dir_a / "raw").glob("*_raw.csv")), *sorted((dir_b / "raw").glob("*_raw.csv"))]
    for p in (dir_a / "solver_events.csv", dir_b / "solver_events.csv"):
        if p.is_file():
            sources.append(p)
    common = dict(
        sources=sources,
        row_filter=f"every Replication of runs {json_a.get('run_id')} and {json_b.get('run_id')}",
        evidence_label="development",
    )
    writer.write_csv(
        "analysis/identity_comparison.csv",
        result.rows,
        IDENTITY_COLUMNS,
        derivation="Non_Timing_Column comparison of pilot A (instrumentation on) with pilot B (off), R9.14",
        **common,
    )
    writer.write_csv(
        "analysis/identity_verdict.csv",
        result.verdict_rows(),
        VERDICT_COLUMNS,
        derivation="verdict of the identity test: pass or blocked (R9.15, R9.19, R9.20)",
        **common,
    )
    return result


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="evaluation.s10.analysis.identity", description=__doc__.split("\n")[0])
    parser.add_argument("--run-a", required=True, help="pilot run folder with instrumentation on")
    parser.add_argument("--run-b", required=True, help="pilot run folder with instrumentation off")
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run_identity(args.run_a, args.run_b)
    print(f"identity verdict: {result.verdict}")
    for reason in result.blocking_reasons:
        print(f"  blocking: {reason}")
    for key in ("n_compared", "n_equal", "n_core_different", "n_rolling_different"):
        print(f"  {key}: {result.summary[key]}")
    return 0 if result.verdict == "pass" else C.EXIT_GUARD


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
