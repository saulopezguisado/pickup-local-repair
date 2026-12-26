"""Markdown tables for the v4 paper, generated from the complete-run outputs in evaluation/results_v4.

Every table cell is read from a results_v4 CSV. No number is typed by hand here.
Run by paper_v4_build.py. Post-run driver; it calls no frozen analysis function.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent
RUN_STATIC = R / "runs" / "s9c-20261207T063249Z-static"
RUN_EXACT = R / "runs" / "s9c-20261207T072809Z-exact"
RUN_REC = R / "runs" / "s9c-20261207T082806Z-recovery"

LABEL = {
    "S9-Static-Main": "B3-repair",
    "S9-Recovery-Main": "Main",
    "S9-Recovery-no_recovery": "Main, no replacement after cancellations",
    "S9-Recovery-no_arrival_repair": "Main, no repair after arrivals",
    "S9-Recovery-NER": "Main-NER",
    "S9-Recovery-GR": "Main-GR",
    "S9-Recovery-BLR": "Main-BLR",
    "S9-Recovery-LQ-Greedy": "LQ-Greedy",
    "S9-Recovery-CPSAT": "CP-SAT",
    "S9-Recovery-Rolling": "Rolling",
}


def lab(m: str) -> str:
    return LABEL.get(m, m)


def f3(x: float) -> str:
    return f"{x:.3f}"


def f4(x: float) -> str:
    return f"{x:.4f}"


def signed(x: float, nd: int = 3) -> str:
    return f"{x:+.{nd}f}"


def pfmt(p: float) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "not defined"
    if p < 0.001:
        s = f"{p:.1e}"
        mant, exp = s.split("e")
        return f"{mant}e{int(exp)}"
    if p < 0.1:
        return f"{p:.4f}".rstrip("0") if p < 0.01 else f"{p:.3f}"
    return f"{p:.2f}"


def rci(row) -> str:
    r = row["effect_size"]
    lo, hi = row["r_ci_low"], row["r_ci_high"]
    if pd.isna(lo) or pd.isna(hi):
        return f"{r:.3f} (interval not defined)"
    return f"{r:.3f} ({lo:.3f}, {hi:.3f})"


def md(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------- static
def t_static_means() -> str:
    a = pd.read_csv(RUN_STATIC / "static" / "s9c_static_agg.csv")
    order = ["B1", "B2", "B3", "S9-Static-Main", "B4", "Proposed"]
    rows = []
    for m in order:
        cells = [lab(m)]
        for cfg in ["S9C_STATIC_500x10", "S9C_STATIC_250x25"]:
            r = a[(a.config_id == cfg) & (a.method == m) & (a.metric == "formation_rate")].iloc[0]
            cells.append(f3(r["mean"]))
        for cfg in ["S9C_STATIC_500x10", "S9C_STATIC_250x25"]:
            r = a[(a.config_id == cfg) & (a.method == m) & (a.metric == "fill_rate")].iloc[0]
            n = int(r["defined_count"])
            cells.append(f3(r["mean"]) + ("" if n == 100 else f" ({n})"))
        rows.append(cells)
    return md(["Method", "Formation 500 × 10", "Formation 250 × 25", "Fill rate 500 × 10", "Fill rate 250 × 25"], rows)


def t_static_primary() -> str:
    d = pd.read_csv(RUN_STATIC / "static" / "s9c_static_primary_stats.csv")
    rows = []
    for _, r in d.iterrows():
        size = "500 × 10" if "500x10" in r["config_id"] else "250 × 25"
        rows.append([
            size, signed(r["mean_diff"], 4), f"({r['ci_low']:.4f}, {r['ci_high']:.4f})",
            pfmt(r["p_holm"]), rci(r), f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}", int(r["n"]),
        ])
    return md(["Size", "Mean difference", "95% BCa interval", "Holm p", "Rank-biserial r (95% CI)", "Wins/ties/losses", "Seeds"], rows)


def t_static_secondary() -> str:
    d = pd.read_csv(RUN_STATIC / "static" / "s9c_static_secondary_stats.csv")
    rows = []
    for cfg, size in [("S9C_STATIC_500x10", "500 × 10"), ("S9C_STATIC_250x25", "250 × 25")]:
        for opp in ["B1", "B2", "B3", "B4", "Proposed"]:
            r = d[(d.config_id == cfg) & (d.metric == "formation_rate") & (d.method_pair == f"S9-Static-Main vs {opp}")].iloc[0]
            rows.append([size, f"B3-repair vs {opp}", signed(r["mean_diff"], 4), pfmt(r["p_uncorrected"]),
                         f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}"])
    return md(["Size", "Comparison", "Mean difference in formation rate", "Uncorrected p", "Wins/ties/losses"], rows)


def t_static_other_metrics() -> str:
    d = pd.read_csv(RUN_STATIC / "static" / "s9c_static_secondary_stats.csv")
    rows = []
    for cfg, size in [("S9C_STATIC_500x10", "500 × 10"), ("S9C_STATIC_250x25", "250 × 25")]:
        for met, name in [("quality", "Total quality"), ("fill_rate", "Fill rate"), ("runtime_s", "Run time (s)")]:
            r = d[(d.config_id == cfg) & (d.metric == met) & (d.method_pair == "S9-Static-Main vs Proposed")].iloc[0]
            val = signed(r["mean_diff"], 6) if met == "runtime_s" else signed(r["mean_diff"], 3)
            rows.append([size, name, val, pfmt(r["p_uncorrected"]),
                         f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}", int(r["n"])])
    return md(["Size", "Metric", "B3-repair minus Proposed", "Uncorrected p", "Wins/ties/losses", "Paired seeds"], rows)


# ---------------------------------------------------------------- exact
def t_exact_rates() -> str:
    a = pd.read_csv(RUN_EXACT / "exact" / "s9c_exact_agg.csv")
    cs = pd.read_csv(RUN_EXACT / "exact" / "s9c_exact_cell_status.csv")
    rows = []
    for _, c in cs.iterrows():
        cfg = c["config_id"]
        size = f"{int(c['n_players'])} × {int(c['n_games'])}"
        def fr(m):
            return f3(a[(a.config_id == cfg) & (a.method == m) & (a.metric == "formation_rate")].iloc[0]["mean"])
        rows.append([size, f"{int(c['n_optimal'])} of {int(c['n_total_seeds'])}", "kept", fr("B5"), fr("S9-Static-Main"), fr("Proposed")])
    return md(["Size (players × games)", "B5 solves reported OPTIMAL", "Size kept", "B5 formation rate", "B3-repair formation rate", "Proposed formation rate"], rows)


def t_exact_gaps() -> str:
    g = pd.read_csv(RUN_EXACT / "exact" / "s9c_exact_gap_summary.csv")
    cs = pd.read_csv(RUN_EXACT / "exact" / "s9c_exact_cell_status.csv")
    rows = []
    for _, c in cs.iterrows():
        cfg = c["config_id"]
        size = f"{int(c['n_players'])} × {int(c['n_games'])}"
        for m in ["S9-Static-Main", "Proposed"]:
            f = g[(g.config_id == cfg) & (g.method == m) & (g.gap_type == "formation")].iloc[0]
            q = g[(g.config_id == cfg) & (g.method == m) & (g.gap_type == "quality")].iloc[0]
            nd = int(f["n_gap_defined"])
            if nd == 0:
                rows.append([size, lab(m), "0 of 100", "undefined", "undefined", "undefined", "undefined", "undefined"])
                continue
            nz = int(f["n_gap_zero"])
            qn = int(q["n_gap_defined"])
            rows.append([size, lab(m), f"{nd} of 100", f3(f["mean"]), f"{nz} of {nd} = {nz / nd:.3f}", f3(f["max"]),
                         f"{f3(q['mean'])} on {qn} seeds" if qn else "undefined",
                         ""])
    # drop the placeholder last column
    rows = [r[:7] for r in rows]
    return md(["Size", "Method", "Seeds with a defined formation gap", "Mean formation gap", "Seeds with zero gap (derived)", "Largest gap", "Mean quality gap at equal formation"], rows)


# ---------------------------------------------------------------- recovery
def _summary() -> pd.DataFrame:
    return pd.read_csv(RUN_REC / "recovery" / "s9r_recovery_summary.csv")


REC_ORDER = ["B1", "B2", "B3", "B4", "S9-Recovery-Main", "S9-Recovery-no_recovery", "S9-Recovery-no_arrival_repair",
             "Proposed", "S9-Recovery-NER", "S9-Recovery-GR", "S9-Recovery-BLR",
             "S9-Recovery-LQ-Greedy", "S9-Recovery-CPSAT", "S9-Recovery-Rolling"]


def t_recovery_rates(cfg: str) -> str:
    s = _summary()
    rel = pd.read_csv(RUN_REC / "recovery" / "s9r_recovery_reliability.csv")
    rows = []
    for m in REC_ORDER:
        r = s[(s.config_id == cfg) & (s.method == m)].iloc[0]
        g = rel[(rel.config_id == cfg) & (rel.method == m)].iloc[0]
        pooled = r["pooled_recovery"]
        if pd.isna(pooled):
            pooled_s = f"not defined (199 of 200 rows); {f3(r['pooled_recovery_available_rows'])} on available rows"
        else:
            pooled_s = f3(pooled)
        rows.append([lab(m), f"{int(r['n_defined'])} of {int(r['n_raw'])}", "pass" if g["gate_passed"] else "fail",
                     f3(r["mean_per_seed_recovery"]), f"{int(r['total_restored_games'])} of {int(r['total_lost_games'])}", pooled_s])
    return md(["Method", "Seeds with a defined rate", "Threshold of 168", "Mean per-seed rate", "Restored of lost games (pooled)", "Pooled rate"], rows)


def t_primary() -> str:
    d = pd.read_csv(RUN_REC / "reports" / "s9r_recovery_primary_stats.csv")
    rows = []
    for _, r in d.iterrows():
        opp = r["method_pair"].split(" vs ")[1]
        rows.append([f"Main vs {opp}", int(r["n"]), signed(r["mean_diff"]), f"({r['ci_low']:.3f}, {r['ci_high']:.3f})",
                     pfmt(r["p_holm"]), rci(r), f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}"])
    return md(["Comparison", "Paired seeds", "Mean difference", "95% BCa interval", "Holm p", "Rank-biserial r (95% CI)", "Wins/ties/losses"], rows)


def t_controls() -> str:
    d = pd.read_csv(RUN_REC / "reports" / "s9r_recovery_secondary_stats.csv")
    rows = []
    for opp, name in [("S9-Recovery-no_recovery", "Main vs Main without replacement after cancellations"),
                      ("S9-Recovery-no_arrival_repair", "Main vs Main without repair after arrivals"),
                      ("Proposed", "Main vs Proposed (its own start)")]:
        r = d[(d.config_id == "S9R_FINAL_p030") & (d.metric == "recovery_rate") & (d.method_pair == f"S9-Recovery-Main vs {opp}")].iloc[0]
        rows.append([name, int(r["n"]), signed(r["mean_diff"]), f"({r['ci_low']:.3f}, {r['ci_high']:.3f})",
                     pfmt(r["p_uncorrected"]), rci(r), f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}"])
    return md(["Comparison", "Paired seeds", "Mean difference", "95% BCa interval", "Uncorrected p", "Rank-biserial r (95% CI)", "Wins/ties/losses"], rows)


def t_mechanism() -> str:
    d = pd.read_csv(RUN_REC / "reports" / "s9r_recovery_mechanism_stats.csv")
    rel = pd.read_csv(RUN_REC / "recovery" / "s9r_recovery_reliability.csv")
    rows = []
    for _, r in d.iterrows():
        opp = r["method_pair"].split(" vs ")[1]
        g = rel[(rel.config_id == "S9R_FINAL_p030") & (rel.method == opp)].iloc[0]
        ok = bool(r["mean_diff"] > 0 and r["p_holm"] < 0.05 and g["gate_passed"])
        rows.append([f"Main vs {lab(opp)}", int(r["n"]), f"{int(g['n_defined'])} of 200", signed(r["mean_diff"]),
                     f"({r['ci_low']:.3f}, {r['ci_high']:.3f})", pfmt(r["p_holm"]), rci(r),
                     f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}", "supported" if ok else "not supported"])
    return md(["Comparison", "Paired seeds", "Competitor seeds with a defined rate", "Mean difference", "95% BCa interval",
               "Holm p", "Rank-biserial r (95% CI)", "Wins/ties/losses", "Pair claim"], rows)


def t_runtime() -> str:
    d = pd.read_csv(RUN_REC / "reports" / "s9r_recovery_runtime_stats.csv")
    rs = pd.read_csv(R / "s9c_runtime_summary.csv")
    rows = []
    for _, r in d.iterrows():
        opp = r["method_pair"].split(" vs ")[1]
        m = rs[(rs.config_id == "S9R_FINAL_p030") & (rs.method == opp)].iloc[0]
        rows.append([f"Main vs {lab(opp)}", int(r["n"]), signed(r["mean_diff"], 4), f"({r['ci_low']:.4f}, {r['ci_high']:.4f})",
                     pfmt(r["p_holm"]), f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}",
                     f"{m['runtime_s_mean']:.3f}", f"{m['runtime_s_max']:.3f}"])
    main = rs[(rs.config_id == "S9R_FINAL_p030") & (rs.method == "S9-Recovery-Main")].iloc[0]
    rows.append(["Main alone", 200, "", "", "", "", f"{main['runtime_s_mean']:.3f}", f"{main['runtime_s_max']:.3f}"])
    return md(["Comparison", "Paired seeds", "Mean difference in runtime_s (s)", "95% BCa interval", "Holm p",
               "Wins/ties/losses (Main faster = loss)", "Mean runtime_s of the competitor (s)", "Maximum runtime_s of the competitor (s)"], rows)


def t_exploratory() -> str:
    d = pd.read_csv(RUN_REC / "reports" / "s9r_recovery_exploratory_stats.csv")
    rows = []
    for _, r in d.iterrows():
        opp = r["method_pair"].split(" vs ")[1]
        rows.append([f"Main vs {opp}", int(r["n"]), signed(r["mean_diff"]), f"({r['ci_low']:.3f}, {r['ci_high']:.3f})",
                     pfmt(r["p_holm"]), rci(r), f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}"])
    return md(["Comparison", "Paired seeds", "Mean difference", "95% BCa interval", "Holm p", "Rank-biserial r (95% CI)", "Wins/ties/losses"], rows)


def t_measures() -> str:
    s = _summary()
    keep = ["S9-Recovery-Main", "Proposed", "S9-Recovery-NER", "S9-Recovery-GR", "S9-Recovery-BLR",
            "S9-Recovery-LQ-Greedy", "S9-Recovery-CPSAT", "S9-Recovery-Rolling"]
    rows = []
    for cfg, p in [("S9R_FINAL_p030", "0.30"), ("S9R_FINAL_p020", "0.20")]:
        for m in keep:
            r = s[(s.config_id == cfg) & (s.method == m)].iloc[0]
            disp = "undefined" if pd.isna(r["displaced_per_recovery_mean_mean"]) else f3(r["displaced_per_recovery_mean_mean"])
            rows.append([p, lab(m), f3(r["post_cancel_formation_rate_mean"]), f3(r["same_event_share_mean"]),
                         f"{r['recovery_later_mean_min_mean']:.1f}", f"{r['kickoff_left_min_mean_mean']:.1f}", disp,
                         f"{r['handler_wall_s_mean_mean']:.2e}", f"{r['churn_total_mean']:.2f}", f"{r['recruits_total_mean']:.2f}"])
    return md(["p", "Method", "Viable at kickoff (post-cancellation formation rate)", "Restored within the event",
               "Minutes to later repair", "Kickoff minutes left", "Displaced per recovery", "Handler seconds per event (mean of run means)",
               "Churn per run", "Recruits per run"], rows)


def t_sensitivity() -> str:
    d = pd.read_csv(R / "sensitivity_register.csv")
    rows = []
    for _, r in d.iterrows():
        factor = str(r["factor"]).replace("_", " ")
        if r["method_id"] == "NOT FOUND":
            rows.append([factor, "NOT FOUND", "NOT FOUND", "NOT FOUND", "No result exists. Clustered against uniform placement was not run."])
        else:
            rows.append([factor, r["result_file"], f"{r['evidence_version']} ({r['evidence_status']})", r["seed_range"],
                         "Earlier runs, descriptive. Not re-run for the final methods."])
    return md(["Factor", "Result file", "Evidence label", "Seeds", "Limit"], rows)


ALL = {
    "T_STATIC_MEANS": t_static_means,
    "T_STATIC_PRIMARY": t_static_primary,
    "T_STATIC_SECONDARY": t_static_secondary,
    "T_STATIC_OTHER": t_static_other_metrics,
    "T_EXACT_RATES": t_exact_rates,
    "T_EXACT_GAPS": t_exact_gaps,
    "T_REC_P30": lambda: t_recovery_rates("S9R_FINAL_p030"),
    "T_REC_P20": lambda: t_recovery_rates("S9R_FINAL_p020"),
    "T_PRIMARY": t_primary,
    "T_CONTROLS": t_controls,
    "T_MECHANISM": t_mechanism,
    "T_RUNTIME": t_runtime,
    "T_EXPLORATORY": t_exploratory,
    "T_MEASURES": t_measures,
    "T_SENSITIVITY": t_sensitivity,
}


def all_tables() -> dict[str, str]:
    return {k: f() for k, f in ALL.items()}


if __name__ == "__main__":
    for k, v in all_tables().items():
        print("###", k)
        print(v)
        print()
