"""Summary and statement of the Global-CP diagnostic (R14.6, R14.8, R19.8).

Reads the tables written by ``evaluation.s10.diagnostic`` from one complete ``diagnostic`` run folder and
writes ``diagnostic/diag_summary.csv`` (one row per method, counts with numerators and denominators)
and ``diagnostic/diag_statement.csv`` (one row: the reading rule, its inputs, the label and the text
the report quotes). Both carry a Manifest and the Evidence_Label ``development``.

The reading rule is fixed here, before any diagnostic result exists (decision T11-D4). The written
explanation it is held against is the paper's account of Global-CP (paper v5, Section 7.2, items 4 and
5 and the paragraph after them): the solver empties partial rosters of lost games, those players move to
other games, and an arriving player gets only the B3 direct rule, which passes over an emptied game
while any other open game has a player; LR keeps the partial roster and retries the game after each later
arrival. The logged data are read as ``consistent`` with that account when all three hold, with G =
Global-CP and R = LR:

1. G has at least one emptied game;
2. the share of lost games that are empty at the end of their own event is larger for G than for R;
3. the share of lost games formed at kickoff is smaller for G than for R.

They are ``not consistent`` when the rule can be evaluated and a condition fails, and
``not assessable`` when G or R has no lost game or a share is undefined. The statement always says that
this is a description of 10 development seeds and not a tested finding (R14.8), and that an emptied game
is an observed roster outcome, not the solver's internal y value (R14.6).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import pandas as pd

from evaluation.s10 import constants as C
from evaluation.s10.analysis._cmp import context_for_run_json, read_text_csv
from evaluation.s10.outputs import OutputWriter

__all__ = [
    "STATEMENT_COLUMNS",
    "SUMMARY_COLUMNS",
    "DiagnosticReportError",
    "build_statement",
    "build_summary",
    "main",
    "run_diagnostic_report",
]

SUMMARY_COLUMNS: tuple[str, ...] = (
    "method",
    "replications",
    "seeds_with_lost_game",
    "lost_games",
    "lost_formed_at_kickoff",
    "share_lost_formed_at_kickoff",
    "lost_emptied_in_event",
    "share_lost_emptied_in_event",
    "lost_recovered_in_event",
    "share_lost_recovered_in_event",
    "emptied_games",
    "emptied_partial_roster_games",
    "emptied_formed_at_kickoff",
    "emptied_refilled_before_kickoff",
    "players_in_emptied_games",
    "players_moved",
    "players_cancelled",
    "players_none",
    "solves",
    "solves_feasible",
    "solves_failed",
    "solve_runtime_max_s",
    "share_of_limit_max",
)
STATEMENT_COLUMNS: tuple[str, ...] = (
    "evidence_label",
    "reading",
    "rule",
    "global_cp_emptied_games",
    "global_cp_share_lost_emptied",
    "lr_share_lost_emptied",
    "global_cp_share_lost_formed_at_kickoff",
    "lr_share_lost_formed_at_kickoff",
    "text",
)

_READING_RULE = (
    "consistent when (1) Global-CP has at least one emptied game, (2) its share of lost games empty at "
    "the end of their own event is larger than LR's and (3) its share of lost games formed at kickoff is "
    "smaller than LR's; not consistent when the rule is evaluable and a condition fails; not assessable "
    "when either method has no lost game"
)
_EXPLANATION = (
    "the written explanation of item 4.5 (paper v5, Section 7.2): the solver empties partial rosters of "
    "lost games, an arriving player then gets only the B3 direct rule and an emptied game is passed over "
    "while any other open game has a player, while LR keeps the partial roster and retries the game after "
    "each later arrival"
)


class DiagnosticReportError(RuntimeError):
    """The diagnostic folder is missing, incomplete or not a diagnostic run."""


def _truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower() == "true"


def _share(num: int, den: int) -> Any:
    return num / den if den else None


def build_summary(
    lost: pd.DataFrame,
    emptied: pd.DataFrame,
    solves: pd.DataFrame,
    replications: pd.DataFrame,
) -> list[dict[str, Any]]:
    """One row per method found in the four tables. Shares are blank when the denominator is 0."""
    methods = sorted(
        {*lost["method"], *emptied["method"], *solves["method"], *replications["method"]}
    )
    rows: list[dict[str, Any]] = []
    for method in methods:
        ls = lost[lost["method"] == method]
        em = emptied[emptied["method"] == method]
        sv = solves[solves["method"] == method]
        rp = replications[replications["method"] == method]
        n_lost = len(ls)
        formed = int(_truthy(ls["formed_at_kickoff"]).sum()) if n_lost else 0
        emp_in = int(_truthy(ls["emptied_in_event"]).sum()) if n_lost else 0
        rec_in = int(_truthy(ls["recovered_in_event"]).sum()) if n_lost else 0
        games = em.drop_duplicates(["seed", "event_index", "game_id"]) if len(em) else em
        kinds = em["destination_kind"] if len(em) else pd.Series(dtype=str)
        runtime = pd.to_numeric(sv["solve_runtime_s"], errors="coerce") if len(sv) else pd.Series(dtype=float)
        share = pd.to_numeric(sv["share_of_limit"], errors="coerce") if len(sv) else pd.Series(dtype=float)
        rows.append(
            {
                "method": method,
                "replications": len(rp),
                "seeds_with_lost_game": int(ls["seed"].nunique()) if n_lost else 0,
                "lost_games": n_lost,
                "lost_formed_at_kickoff": formed,
                "share_lost_formed_at_kickoff": _share(formed, n_lost),
                "lost_emptied_in_event": emp_in,
                "share_lost_emptied_in_event": _share(emp_in, n_lost),
                "lost_recovered_in_event": rec_in,
                "share_lost_recovered_in_event": _share(rec_in, n_lost),
                "emptied_games": len(games),
                "emptied_partial_roster_games": int((~_truthy(games["was_formed_before"])).sum()) if len(games) else 0,
                "emptied_formed_at_kickoff": int(_truthy(games["formed_at_kickoff"]).sum()) if len(games) else 0,
                "emptied_refilled_before_kickoff": int(_truthy(games["refilled_before_kickoff"]).sum()) if len(games) else 0,
                "players_in_emptied_games": len(em),
                "players_moved": int((kinds == "moved").sum()),
                "players_cancelled": int((kinds == "cancelled").sum()),
                "players_none": int((kinds == "none").sum()),
                "solves": len(sv),
                "solves_feasible": int((sv["reason"] == "feasible_non_exact_applied").sum()) if len(sv) else 0,
                "solves_failed": int((sv["reason"] == "solver_failed_post_direct_retained").sum()) if len(sv) else 0,
                "solve_runtime_max_s": float(runtime.max()) if len(runtime) and runtime.notna().any() else None,
                "share_of_limit_max": float(share.max()) if len(share) and share.notna().any() else None,
            }
        )
    return rows


def build_statement(summary: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The reading of the logged data against the written explanation (R14.8). See the module text."""
    by = {r["method"]: r for r in summary}
    g, r = by.get(C.METHOD_GLOBAL_CP), by.get(C.METHOD_LR)
    base = {
        "evidence_label": "development",
        "rule": _READING_RULE,
        "global_cp_emptied_games": None if g is None else g["emptied_games"],
        "global_cp_share_lost_emptied": None if g is None else g["share_lost_emptied_in_event"],
        "lr_share_lost_emptied": None if r is None else r["share_lost_emptied_in_event"],
        "global_cp_share_lost_formed_at_kickoff": None if g is None else g["share_lost_formed_at_kickoff"],
        "lr_share_lost_formed_at_kickoff": None if r is None else r["share_lost_formed_at_kickoff"],
    }
    shares = [
        base["global_cp_share_lost_emptied"],
        base["lr_share_lost_emptied"],
        base["global_cp_share_lost_formed_at_kickoff"],
        base["lr_share_lost_formed_at_kickoff"],
    ]
    if g is None or r is None or any(s is None for s in shares):
        reading = "not assessable"
    else:
        ok = (
            g["emptied_games"] >= 1
            and base["global_cp_share_lost_emptied"] > base["lr_share_lost_emptied"]
            and base["global_cp_share_lost_formed_at_kickoff"] < base["lr_share_lost_formed_at_kickoff"]
        )
        reading = "consistent" if ok else "not consistent"
    if reading == "not assessable":
        counts = "Global-CP or LR has no lost game on these seeds, or a table is missing"
    else:
        counts = (
            f"Global-CP: {g['lost_games']} lost games, {g['lost_emptied_in_event']} empty at the end of their event, "
            f"{g['lost_formed_at_kickoff']} formed at kickoff, {g['emptied_games']} emptied games; "
            f"LR: {r['lost_games']} lost games, {r['lost_emptied_in_event']} empty at the end of their event, "
            f"{r['lost_formed_at_kickoff']} formed at kickoff, {r['emptied_games']} emptied games"
        )
    text = (
        f"On the diagnostic seeds the logged data are {reading} with {_EXPLANATION}. {counts}. "
        "An emptied game is an observed roster outcome (the replayed roster is empty after a cancellation "
        "event), not the solver's internal y value. This describes ten development seeds under the stated "
        "rule and is not a tested finding."
    )
    return {**base, "reading": reading, "text": text}


def run_diagnostic_report(
    run_dir: str | Path,
    *,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    repo_root: str | Path = C.REPO_ROOT,
) -> dict[str, Any]:
    """Write ``diag_summary.csv`` and ``diag_statement.csv`` for one complete diagnostic run."""
    run_dir = Path(run_dir)
    run_json_path = run_dir / "run.json"
    if not run_json_path.is_file():
        raise DiagnosticReportError(f"{run_dir} has no run.json")
    run_json = json.loads(run_json_path.read_text(encoding="utf-8"))
    if run_json.get("run_type") != "diagnostic":
        raise DiagnosticReportError(f"run {run_json.get('run_id')!r} is a {run_json.get('run_type')!r} run, not a diagnostic run")
    if run_json.get("status") != "complete":
        raise DiagnosticReportError(f"run {run_json.get('run_id')!r} has status {run_json.get('status')!r}, not 'complete'")
    folder = run_dir / "diagnostic"
    names = ("diag_lost_games.csv", "diag_emptied_games.csv", "diag_solves.csv", "diag_replications.csv")
    missing = [n for n in names if not (folder / n).is_file()]
    if missing:
        raise DiagnosticReportError(f"missing diagnostic tables: {missing}")
    lost, emptied, solves, reps = (read_text_csv(folder / n) for n in names)
    summary = build_summary(lost, emptied, solves, reps)
    statement = build_statement(summary)
    seeds = sorted({int(s) for s in reps["seed"]}) if len(reps) else []
    context = context_for_run_json(run_json, run_type="diagnostic", seeds=seeds, evidence_label="development")
    writer = OutputWriter(
        run_dir, context, development_root=development_root, results_root=results_root, repo_dir=repo_root
    )
    sources = [folder / n for n in names]
    common = dict(
        sources=sources,
        row_filter=f"every row of the diagnostic tables of run {run_json.get('run_id')}",
        evidence_label="development",
    )
    writer.write_csv(
        "diagnostic/diag_summary.csv",
        summary,
        SUMMARY_COLUMNS,
        derivation="counts and shares per method from the four diagnostic tables (R14.3 to R14.5)",
        **common,
    )
    writer.write_csv(
        "diagnostic/diag_statement.csv",
        [statement],
        STATEMENT_COLUMNS,
        derivation="reading of the logged data against the written explanation of item 4.5 (R14.8)",
        **common,
    )
    return statement


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="evaluation.s10.analysis.diagnostic_report", description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", required=True, help="complete diagnostic run folder")
    args = parser.parse_args(list(argv) if argv is not None else None)
    statement = run_diagnostic_report(args.run_dir)
    print(statement["text"])
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
