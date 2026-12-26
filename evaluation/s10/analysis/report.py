"""The S10 report generator: ``reports/s10_report.md`` (R3.9, R3.11, R4.7 to R4.9, R5.4, R5.13, R5.16, R5.17,
R6.20, R6.22, R7.6, R7.7, R8.11, R8.13, R9.18, R11.11, R12.13, R13.7, R14.6, R14.8, R16.10, R19.6, R19.7,
R21.9 to R21.11).

Every statement is followed by the file it rests on and the row filter. A number is read from a table of
the run folder; when a table or an input record was not supplied, the statement says ``unverified`` and
names what is missing. Nothing is estimated here. The report calls every final result ``exploratory``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from evaluation.s10 import constants as C
from evaluation.s10.analysis.common import AnalysisError, truthy
from evaluation.s10.guards import paths as s10_paths

__all__ = [
    "REPORT_REL",
    "ReportInputError",
    "Statement",
    "REQUIRED_TABLES",
    "build_report",
    "write_report",
    "render_table",
]

REPORT_REL = "reports/s10_report.md"
ANALYSIS = "analysis"

#: Tables the report cannot be written without.
REQUIRED_TABLES: tuple[str, ...] = (
    "s10_reliability.csv",
    "s10_summary.csv",
    "s10_family_stats.csv",
    "s10_reading_rules.csv",
    "s10_counters.csv",
    "s10_overlaps.csv",
    "s10_arrivals_cancellations.csv",
    "s10_eligibility_network.csv",
    "s10_rolling_solver_status.csv",
    "s10_timing.csv",
    "s10_failures_table.csv",
    "s10_method_order.csv",
)

DELEGATION_DATE = "2026-12-10"
D1_APPROVAL_DATE = "2026-12-09"


class ReportInputError(AnalysisError):
    """A table the report needs is missing."""


@dataclass
class Statement:
    """A statement of the report with its requirement, source file and row filter."""

    requirement: str
    text: str
    source: str
    row_filter: str


@dataclass
class _Doc:
    lines: list[str] = field(default_factory=list)
    statements: list[Statement] = field(default_factory=list)

    def h(self, level: int, title: str) -> None:
        self.lines += ["", "#" * level + " " + title, ""]

    def para(self, text: str) -> None:
        self.lines += [text, ""]

    def statement(self, requirement: str, text: str, source: str, row_filter: str) -> None:
        self.statements.append(Statement(requirement, text, source, row_filter))
        self.lines += [f"{text} (R{requirement})", "", f"Source: `{source}`; row filter: {row_filter}.", ""]

    def table(self, frame: pd.DataFrame, columns: Optional[Sequence[str]] = None) -> None:
        self.lines += [render_table(frame, columns), ""]


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool,)):
        return str(value)
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if value.is_integer() and abs(value) < 1e12:
            return str(int(value))
        return f"{value:.{digits}g}"
    text = str(value)
    return "" if text == "nan" else text.replace("|", "\\|").replace("\n", " ")


def render_table(frame: pd.DataFrame, columns: Optional[Sequence[str]] = None) -> str:
    """A GitHub-style Markdown table (no extra dependency)."""
    cols = [c for c in (columns or list(frame.columns)) if c in frame.columns]
    if not cols:
        return "(no columns)"
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in frame.iterrows():
        out.append("| " + " | ".join(_fmt(row[c]) for c in cols) + " |")
    if frame.empty:
        out.append("| " + " | ".join("(none)" if i == 0 else "" for i in range(len(cols))) + " |")
    return "\n".join(out)


def _read(analysis_dir: Path, name: str, *, required: bool = True) -> Optional[pd.DataFrame]:
    path = analysis_dir / name
    if not path.is_file():
        if required:
            raise ReportInputError(f"the report needs {path}; it is missing")
        return None
    return pd.read_csv(path, low_memory=False)


def _unverified(what: str) -> str:
    return f"unverified: {what} was not supplied to the report generator"


def build_report(
    run_dir: str | Path,
    *,
    run_json: Optional[Mapping[str, Any]] = None,
    v1: Optional[Mapping[str, Any]] = None,
    v2: Optional[Mapping[str, Any]] = None,
    freeze_record: Optional[Mapping[str, Any]] = None,
    diagnostic_dir: Optional[str | Path] = None,
    stream_timing_csv: Optional[str | Path] = None,
    v1_commit: str = "",
) -> tuple[str, list[Statement]]:
    """The report text and its statements. Raises ``ReportInputError`` when a required table is absent."""
    root = Path(run_dir)
    adir = root / ANALYSIS
    t = {name: _read(adir, name) for name in REQUIRED_TABLES}
    change = _read(adir, "s10_change_from_baseline.csv", required=False)
    completeness = _read(adir, "s10_completeness.csv", required=False)
    rules_ext = _read(adir, "s10_reading_rules_extended.csv", required=False)
    if run_json is None:
        import json

        rj = root / "run.json"
        run_json = json.loads(rj.read_text(encoding="utf-8")) if rj.is_file() else {}
    run_id = str(run_json.get("run_id", root.name))

    d = _Doc()
    d.lines += [f"# S10 robustness report (run `{run_id}`)", ""]
    d.statement(
        "13.7",
        "Every S10 result comes from simulation on synthetic San Francisco instances. No real player data enter S10.",
        "run.json",
        f"run_id == {run_id!r}",
    )
    d.statement(
        "19.7",
        "Every final Cell result in this report is labelled exploratory. A comparison is labelled "
        "'exploratory, reliable comparison' only where both methods have at least 168 Defined_Seeds out of 200.",
        f"{ANALYSIS}/s10_reliability.csv",
        "every row; column gate_passed",
    )
    d.statement(
        "21.11",
        "The reading rules are exploratory. A Cell where a rule does not hold is a finding about the conditions "
        "in which LR's advantage weakens; the experiment isolates no cause, so none is claimed.",
        f"{ANALYSIS}/s10_reading_rules.csv",
        "every row",
    )

    # -- pre-registration (16.10) ------------------------------------------------------------
    d.h(2, "What was fixed before the final seeds")
    v1_date = (v1 or {}).get("approval_date") or None
    v2_date = (v2 or {}).get("approval_date") or None
    freeze_commit = (freeze_record or {}).get("code_git_commit") or None
    d.statement(
        "16.10",
        "The Cells, methods, seeds, reliability threshold, Cell_Families and Evidence_Labels were fixed in the "
        "committed S10_Amendment before any Final_Run_Seed was read. "
        f"Approval dates: D1 {D1_APPROVAL_DATE}; delegation of the remaining decisions to the CTO agent {DELEGATION_DATE}; "
        f"S10_Amendment_V1 {v1_date or _unverified('S10_Amendment_V1')}; "
        f"S10_Amendment_V2 {v2_date or _unverified('S10_Amendment_V2')}. "
        f"V1 commit {v1_commit or _unverified('the V1 commit id')}. "
        f"Commit id of the S10_Freeze_Record {freeze_commit or _unverified('the freeze record')}.",
        "amendment_s10_v1.json, amendment_s10_v2.json, evaluation/results_v5/s10_freeze_record.json",
        "keys approval_date and code_git_commit",
    )

    # -- design statements -----------------------------------------------------------------
    d.h(2, "Design facts the numbers depend on")
    d.statement(
        "3.9",
        "The generator allows two games on one pitch at overlapping times, in v4 and in S10. "
        "Same_Pitch_Overlap_Pairs per Cell are in the table below.",
        f"{ANALYSIS}/s10_overlaps.csv",
        "every Cell, Final_Seeds",
    )
    d.table(t["s10_overlaps.csv"], ["config_id", "n_seeds", "mean_same_pitch_overlap_pairs", "max_same_pitch_overlap_pairs", "mean_game_pitch_set_size"])
    arr = t["s10_arrivals_cancellations.csv"]
    size_cells = arr[arr["config_id"].astype(str).str.startswith("S10_N")]
    d.statement(
        "3.11",
        "The size Cells change the supply of arriving players relative to the roster as well as the field and "
        "player counts. Mean arriving players and arriving players per initial player are below.",
        f"{ANALYSIS}/s10_arrivals_cancellations.csv",
        "config_id starts with S10_N",
    )
    d.table(size_cells, ["config_id", "initial_players", "mean_realised_arrivals", "mean_arrivals_per_initial_player"])
    d.statement(
        "4.7",
        "Rolling's H = 120 and Delta = 30 minutes were tuned only at the v4 baseline setting on seeds 1300 to 1309. "
        "Global-CP was left out for the v4 reasons: 149 defined seeds at p = 0.30 and a longest replication of 282.032 s.",
        "the v4 paper (paper_v4 folder), Section 4 and Table 11, and the frozen v4 result files",
        "S10 methods list",
    )
    d.statement(
        "4.9",
        "Rolling's results depend on a solver with a 60 s wall-clock limit and may differ with machine speed. "
        "Rolling is therefore left out of the reproduction check.",
        f"{ANALYSIS}/s10_rolling_solver_status.csv",
        "method == S9-Recovery-Rolling",
    )
    d.statement(
        "5.4",
        "The placement Cells keep the games, pitches and availability windows of the Baseline_Cell instance. The "
        "generator's own uniform mode was not used because it also changes them.",
        "evaluation/s10/placement.py",
        "S10_PL_UNIFORM, S10_PL_FIELD",
    )
    d.statement(
        "5.13",
        "Arriving players keep the frozen rule of uniform placement in the bounding box without the city or land "
        "check, in every Cell.",
        "evaluation/simulator.py (frozen)",
        "all Cells",
    )
    d.statement(
        "5.17",
        "The distance-ratio limits of criterion 5.10 were set after an ad hoc sketch on Fixture_Seeds 0 to 19. They "
        "are test limits, not results.",
        "tests/s10/test_placement.py",
        "Fixture_Seeds 0 to 19",
    )
    d.statement(
        "6.20",
        "The Constant process of the Baseline_Cell, a Poisson process with a constant rate, is the uniform-arrival "
        "case of item 3.4.",
        "evaluation/s10/arrivals.py",
        "arrival_mode == constant",
    )
    d.statement(
        "7.7",
        "Near_Kickoff uses the earliest kickoff of a game the player is eligible for, which need not be a game the "
        "player holds.",
        "evaluation/s10/arrivals.py",
        "S10_CX_NEARKO",
    )

    # -- stream timing (6.22) ---------------------------------------------------------------
    stream_text = _unverified("stream_build_timing.csv")
    stream_source = "evaluation/s10_development/codechecks/stream_timing_<utc>/stream_build_timing.csv"
    stream_table: Optional[pd.DataFrame] = None
    if stream_timing_csv is not None and Path(stream_timing_csv).is_file():
        st = pd.read_csv(stream_timing_csv)
        stream_table = (
            st.groupby(["config_id", "arrival_mode", "stream_builder"], as_index=False)["stream_build_s"]
            .agg(["mean", "max", "count"])
            .reset_index()
            .rename(columns={"mean": "mean_stream_build_s", "max": "max_stream_build_s", "count": "n_fixture_seeds"})
        )
        stream_text = "Mean stream-building time per arrival mode, measured on Fixture_Seeds, is in the table below."
        stream_source = str(stream_timing_csv)
    d.statement(
        "6.22",
        "In S10_AR_PEAK and S10_AR_BURST the S10 stream builder runs inside the Timed_Region, as the frozen sampler "
        "does in every other Cell, so their runtime_s includes a different sampling cost. " + stream_text,
        stream_source,
        "Fixture_Seeds, no method run",
    )
    if stream_table is not None:
        d.table(stream_table)

    # -- cancellations (7.6) ---------------------------------------------------------------
    d.statement(
        "7.6",
        "Mean Realised_Cancellations of each Cell are given beside its p. S10_CX_RHO050 is not a p = 0.30 setting "
        "without its added cancellations, which are in the last column.",
        f"{ANALYSIS}/s10_arrivals_cancellations.csv",
        "every Cell",
    )
    d.table(
        arr,
        ["config_id", "cancel_prob", "mean_realised_cancellations", "mean_accepted_cancellations", "mean_shock_added_cancellations", "shock_added_note"],
    )

    # -- eligibility network (5.16) ----------------------------------------------------------
    elig = t["s10_eligibility_network.csv"]
    d.statement(
        "5.16",
        "For each placement Cell the mean eligible-edge count, its paired difference from the Baseline_Cell on the "
        "same seeds with a BCa interval, and the mean Distance_Binding_Share are below.",
        f"{ANALYSIS}/s10_eligibility_network.csv",
        "config_id in S10_BASE, S10_PL_UNIFORM, S10_PL_FIELD",
    )
    d.table(
        elig[elig["config_id"].isin([C.BASELINE_CELL, "S10_PL_UNIFORM", "S10_PL_FIELD"])],
        ["config_id", "mean_eligible_edges_initial", "n_paired", "mean_diff_vs_baseline", "ci_low", "ci_high", "mean_distance_binding_share"],
    )

    # -- Rolling status (4.8) ---------------------------------------------------------------
    d.statement(
        "4.8",
        "Rolling solves that ended OPTIMAL, FEASIBLE and failed, per Cell, from the solver trace.",
        f"{ANALYSIS}/s10_rolling_solver_status.csv",
        "method == S9-Recovery-Rolling",
    )
    d.table(t["s10_rolling_solver_status.csv"], ["config_id", "n_rows", "solves_optimal", "solves_feasible", "solves_failed"])

    # -- timeouts and shortfalls (8.11, 19.6) -------------------------------------------------
    fails = t["s10_failures_table.csv"]
    timeouts = fails[fails["reason"].astype(str).str.contains("timeout", case=False, na=False)] if not fails.empty else fails
    final_timeouts = timeouts[timeouts["seed_block"].astype(str) == "final"] if "seed_block" in timeouts.columns else timeouts
    d.h(2, "Failures, timeouts and shortfalls")
    d.statement(
        "8.11",
        f"{len(final_timeouts)} final Replications timed out. Each counts against the Reliability_Threshold. Timeouts "
        "concentrate on the slowest instances, so a Cell with timeouts is not read as if they were missing at random.",
        f"{ANALYSIS}/s10_failures_table.csv",
        "reason contains timeout and seed_block == final",
    )
    d.table(final_timeouts, ["config_id", "method", "seed", "reason", "excluded_from_aggregates"])
    rel = t["s10_reliability.csv"]
    short = rel[~rel["gate_passed"].map(truthy)] if not rel.empty else rel
    d.statement(
        "19.6",
        f"{len(short)} Cell and method combinations fall short of the Reliability_Threshold. Each is listed with its "
        "counts (planned, raw rows, defined, required).",
        f"{ANALYSIS}/s10_reliability.csv",
        "gate_passed is false",
    )
    d.table(short, ["config_id", "method", "n_planned", "n_raw", "n_missing", "n_defined", "min_required", "n_timeout_rows", "n_failure_rows"])
    if completeness is not None:
        d.para(
            "Completeness (planned, raw rows, failure-only rows, unaccounted): "
            f"{int(completeness['n_planned'].sum())} planned, {int(completeness['n_raw'].sum())} raw, "
            f"{int(completeness['n_failure_only'].sum())} failure-only, {int(completeness['n_unaccounted'].sum())} unaccounted. "
            f"Source: `{ANALYSIS}/s10_completeness.csv`."
        )
    ext_text = _unverified("S10_Amendment_V2")
    ext_cells = []
    if v2 is not None:
        by_cell = v2.get("extension_seeds_by_cell") or {}
        q_by = v2.get("q_by_cell") or {}
        ext_cells = [c for c in C.CELL_IDS if c in by_cell and not by_cell[c]]
        ext_text = (
            f"{len(ext_cells)} Cells have no Extension_Seeds in S10_Amendment_V2: "
            + (", ".join(f"{c} (q = {q_by.get(c, 'n/a')})" for c in ext_cells) or "none")
            + ". Where the threshold was out of reach for N up to 600, it is stated as out of reach and not repaired."
        )
    d.statement("12.13", ext_text, "amendment_s10_v2.json", "keys extension_seeds_by_cell, q_by_cell")

    # -- tests (11.11) ----------------------------------------------------------------------
    fam = t["s10_family_stats.csv"]
    per_cell = (
        fam.groupby("config_id", sort=False)
        .agg(planned_tests=("planned_tests", "max"), tested_pairs=("tested_pairs", "max"))
        .reset_index()
        if not fam.empty
        else pd.DataFrame(columns=["config_id", "planned_tests", "tested_pairs"])
    )
    d.h(2, "Statistical tests")
    d.statement(
        "11.11",
        f"Tests per Cell_Family are in the table below. The total is {int(pd.to_numeric(per_cell['planned_tests'], errors='coerce').sum())} "
        f"planned and {int(pd.to_numeric(per_cell['tested_pairs'], errors='coerce').sum())} tested comparisons across "
        f"{len(per_cell)} Cells. Holm correction is applied within each Cell_Family only; no correction is applied across Cells.",
        f"{ANALYSIS}/s10_family_stats.csv",
        "max of planned_tests and tested_pairs per config_id",
    )
    d.table(per_cell)

    # -- order of methods (13.8) -------------------------------------------------------------
    d.statement(
        "13.8",
        "A change in the order of methods between Cells is descriptive. It is read together with the paired differences "
        "and BCa intervals of the change-from-baseline table.",
        f"{ANALYSIS}/s10_method_order.csv and {ANALYSIS}/s10_change_from_baseline.csv",
        "every Cell",
    )
    d.table(t["s10_method_order.csv"].head(60))

    # -- reading rules (21.9) ----------------------------------------------------------------
    rr = t["s10_reading_rules.csv"]
    d.h(2, "Reading rules for every Cell")
    d.statement(
        "21.9",
        "The labels of the reading rules for every Cell and pair, including every 'does not hold' and 'ranking changed'. "
        "No Cell and no pair is left out.",
        f"{ANALYSIS}/s10_reading_rules.csv",
        "every row (analysis == final_200)",
    )
    d.table(rr, ["config_id", "rule", "pair", "label", "analysis", "mean_diff", "ci_low", "ci_high", "p_holm", "reliable_comparison"])
    if rules_ext is not None:
        d.para(f"The same rules on the extended seeds are in `{ANALYSIS}/s10_reading_rules_extended.csv`.")

    # -- v4 comparison (21.10) ---------------------------------------------------------------
    from evaluation.s10.analysis.rules import V4_LR_P030

    summary = t["s10_summary.csv"]
    lr = summary[(summary["config_id"] == C.BASELINE_CELL) & (summary["method"] == C.METHOD_LR)]
    if lr.empty:
        v4_text = _unverified("the S10_BASE LR row of the summary")
    else:
        row = lr.iloc[0]
        v4_text = (
            f"LR in S10_BASE: mean per-seed recovery {_fmt(row['mean_per_seed_recovery'])} (v4 {V4_LR_P030['mean_per_seed_recovery']}), "
            f"churn per restored game {_fmt(row['churn_per_restored_game'])} (v4 {V4_LR_P030['churn_per_restored_game']}), "
            f"mean runtime_s {_fmt(row['runtime_s_mean'])} (v4 {V4_LR_P030['mean_runtime_s']}). "
            "The seeds differ from v4 and the difference is not tested."
        )
    d.statement(
        "21.10",
        "Descriptive comparison with the v4 p = 0.30 values. " + v4_text,
        f"{ANALYSIS}/s10_summary.csv and the v4 paper Tables 9 and 11",
        "config_id == S10_BASE and method == S9-Recovery-Main",
    )

    # -- runtime growth with size (8.13) --------------------------------------------------------
    timing = t["s10_timing.csv"]
    size_timing = timing[timing["config_id"].astype(str).str.startswith("S10_N")]
    d.statement(
        "8.13",
        "Runtime is described only for the five measured sizes below. No complexity is fitted, and no production "
        "latency or time at an unmeasured size is stated.",
        f"{ANALYSIS}/s10_timing.csv",
        "config_id starts with S10_N",
    )
    d.table(size_timing, ["config_id", "method", "n_raw", "runtime_s_mean", "runtime_s_max"])

    # -- diagnostic (14.6, 14.8) --------------------------------------------------------------
    diag_text = _unverified("the Global-CP diagnostic statement")
    diag_source = "evaluation/s10_development/runs/<diagnostic run id>/diagnostic/diag_statement.csv"
    if diagnostic_dir is not None:
        p = Path(diagnostic_dir) / "diagnostic" / "diag_statement.csv"
        if p.is_file():
            ds = pd.read_csv(p)
            if not ds.empty:
                diag_text = (
                    f"Reading: {ds.iloc[0].get('reading', '')}. {ds.iloc[0].get('text', '')} "
                    "This is a description of 10 development seeds, not a tested finding."
                )
                diag_source = str(p)
    d.h(2, "Global-CP diagnostic (development)")
    d.statement(
        "14.6",
        "An emptied game is an observed roster outcome (a game with players before a cancellation event and none after "
        "it), not the solver's internal y value.",
        diag_source,
        "development run, seeds 1300 to 1309",
    )
    d.statement(
        "14.8",
        "Whether the logged data agree with the written explanation of item 4.5: " + diag_text,
        diag_source,
        "development run, seeds 1300 to 1309",
    )

    # -- counters (9.18) -----------------------------------------------------------------------
    from evaluation.s10.observer import COUNTER_DEFINITIONS

    d.h(2, "Invariant Counters")
    d.statement(
        "9.18",
        "Totals of every Counter for each Cell and method are in the appendix, with the unit of each Counter below. A "
        "must-be-zero Counter that is not zero stops the run, so the totals of those rows are zero in a complete run.",
        f"{ANALYSIS}/s10_counters.csv",
        "every Cell and method, every Counter",
    )
    units = pd.DataFrame(
        [{"counter": k, "unit": v["unit"], "must_be_zero": v["must_be_zero"]} for k, v in COUNTER_DEFINITIONS.items()]
    )
    d.table(units)
    counters = t["s10_counters.csv"]
    wide = counters.pivot_table(index=["config_id", "method"], columns="counter", values="total", aggfunc="first", sort=False).reset_index()
    d.h(3, "Appendix: Counter totals per Cell and method")
    d.table(wide, ["config_id", "method", *[c for c in COUNTER_DEFINITIONS if c in wide.columns]])

    text = "\n".join(d.lines).rstrip() + "\n"
    return text, d.statements


def write_report(
    run_dir: str | Path,
    *,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    overwrite: bool = False,
    **inputs: Any,
) -> Path:
    """Write ``reports/s10_report.md`` under the run folder through the S10 path guard."""
    text, _ = build_report(run_dir, **inputs)
    return s10_paths.atomic_write_text(
        Path(run_dir) / REPORT_REL,
        text,
        overwrite=overwrite,
        development_root=development_root,
        results_root=results_root,
    )
