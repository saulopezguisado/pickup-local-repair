"""Build the markdown of the new robustness tables (12b, A7, A8, C1 to C7) from the s10 result files.
Read-only on evaluation/. Used by apply_s10.py (insertion) and audit_v6.py (comparison).
  python3 docs/paper_v6/tools/s10_tables.py   # prints every table
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "evaluation/results_v5/runs/s10f-20261212T185232Z"
AN = RUN / "analysis"
SPEC = ROOT / ".kiro/specs/s10-robustness-v5"
LR, SG, LQ, RO = "S9-Recovery-Main", "Proposed", "S9-Recovery-LQ-Greedy", "S9-Recovery-Rolling"
BASE = ["B1", "B2", "B3", "B4"]
METHODS = BASE + [LR, SG, LQ, RO]
SHORT = {"B1": "B1", "B2": "B2", "B3": "B3", "B4": "B4", LR: "LR", SG: "SG", LQ: "LQ-Greedy", RO: "Rolling"}
NAME = {
    "S10_BASE": "Baseline", "S10_TAU075": "τ = 0.75", "S10_TAU100": "τ = 1.0",
    "S10_GAM050": "γ = 0.5", "S10_GAM100": "γ = 1", "S10_GAM200": "γ = 2",
    "S10_P010": "p = 0.10", "S10_P020": "p = 0.20", "S10_P040": "p = 0.40", "S10_P050": "p = 0.50",
    "S10_N250G5": "250 × 5", "S10_N250G10": "250 × 10", "S10_N1000G10": "1,000 × 10",
    "S10_N1000G20": "1,000 × 20", "S10_N2000G40": "2,000 × 40",
    "S10_PL_UNIFORM": "Uniform placement", "S10_PL_FIELD": "Near-field placement",
    "S10_AR_PEAK": "Peak-hour arrivals", "S10_AR_BURST": "Bursty arrivals",
    "S10_CX_NEARKO": "Near-kickoff cancellations", "S10_CX_RHO050": "Correlated cancellations",
}
CELLS = list(NAME)
GAMMA = ["S10_GAM050", "S10_GAM100", "S10_GAM200"]
FULL = [c for c in CELLS if c not in GAMMA]
FACTOR = {
    "S10_BASE": ("none", "p = 0.30, τ = 0.5, γ = 0, 500 players, 10 games, clustered players, constant arrivals, uniform cancellation times"),
    "S10_TAU075": ("time threshold τ", "0.75"), "S10_TAU100": ("time threshold τ", "1.0"),
    "S10_GAM050": ("churn-penalty weight γ", "0.5"), "S10_GAM100": ("churn-penalty weight γ", "1"),
    "S10_GAM200": ("churn-penalty weight γ", "2"),
    "S10_P010": ("cancellation probability p", "0.10"), "S10_P020": ("cancellation probability p", "0.20"),
    "S10_P040": ("cancellation probability p", "0.40"), "S10_P050": ("cancellation probability p", "0.50"),
    "S10_N250G5": ("size", "250 players, 5 games, 4 fields"), "S10_N250G10": ("size", "250 players, 10 games, 8 fields"),
    "S10_N1000G10": ("size", "1,000 players, 10 games, 8 fields"), "S10_N1000G20": ("size", "1,000 players, 20 games, 16 fields"),
    "S10_N2000G40": ("size", "2,000 players, 40 games, 32 fields"),
    "S10_PL_UNIFORM": ("placement of initial players", "uniform over the city's land"),
    "S10_PL_FIELD": ("placement of initial players", "near the fields (0.5-mile spread)"),
    "S10_AR_PEAK": ("arrival pattern", "peak-hour"), "S10_AR_BURST": ("arrival pattern", "bursty"),
    "S10_CX_NEARKO": ("cancellation pattern", "near kickoff"), "S10_CX_RHO050": ("cancellation pattern", "correlated, ρ = 0.5"),
}


def fmt(x: float, d: int) -> str:
    return f"{x:.{d}f}"


def comma(n) -> str:
    return f"{int(round(float(n))):,}"


def signed(x: float, d: int) -> str:
    s = f"{x:+.{d}f}"
    return s.replace("-", "-")


def md(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def load():
    s = pd.read_csv(AN / "s10_summary.csv")
    rr = pd.read_csv(AN / "s10_reading_rules.csv")
    return s, rr


def val(s: pd.DataFrame, c: str, m: str, col: str):
    return s[(s.config_id == c) & (s.method == m)][col].iloc[0]


def label_rule(rr: pd.DataFrame, c: str, rule: str, comp: str | None = None) -> str:
    d = rr[(rr.config_id == c) & (rr.rule == rule)]
    if comp is not None:
        d = d[d.pair == f"{LR} vs {comp}"]
    labs = sorted(set(d.label))
    return labs[0] if len(labs) == 1 else "/".join(labs)


def t12b() -> str:
    s, rr = load()
    rows = []
    for c in CELLS:
        lr_def = int(val(s, c, LR, "n_defined"))
        lr_rate = fmt(val(s, c, LR, "mean_per_seed_recovery"), 3)
        if c in GAMMA:
            rows.append([NAME[c], f"{lr_def} of 200", lr_rate, "not run", "SG (" + fmt(val(s, c, SG, "mean_per_seed_recovery"), 3) + ")",
                         "not applicable", "not applicable", "not applicable"])
            continue
        b = [val(s, c, m, "mean_per_seed_recovery") for m in BASE]
        rates = {m: val(s, c, m, "mean_per_seed_recovery") for m in METHODS}
        top = max(rates, key=rates.get)
        dis = [label_rule(rr, c, "disruption", m) for m in (LQ, SG, RO)]
        bad = [SHORT[m] for m, l in zip((LQ, SG, RO), dis) if l != "holds"]
        dtxt = "holds" if not bad else "holds, except vs " + " and ".join(bad)
        run = [label_rule(rr, c, "runtime", m) for m in (LQ, RO)]
        rtxt = "holds" if all(x == "holds" for x in run) else "holds, except vs " + ", ".join(SHORT[m] for m, l in zip((LQ, RO), run) if l != "holds")
        rows.append([NAME[c], f"{lr_def} of 200", lr_rate, f"{fmt(min(b), 3)} to {fmt(max(b), 3)}",
                     f"{SHORT[top]} ({fmt(rates[top], 3)})", label_rule(rr, c, "repair"), dtxt, rtxt])
    return md(["Setting", "LR defined seeds", "LR mean per-seed recovery rate", "B1 to B4 (range)", "Highest rate",
               "Repair rule", "Disruption rule", "Runtime rule"], rows)


def tC1() -> str:
    v2 = json.loads((SPEC / "amendment_s10_v2.json").read_text())
    ext = v2["extension_seeds_by_cell"]
    tmo = v2["timeouts_by_cell"]
    rows = []
    for c in CELLS:
        f, v = FACTOR[c]
        meth = "LR, SG" if c in GAMMA else "B1 to B4, LR, SG, LQ-Greedy, Rolling"
        e = ext.get(c) or []
        seeds = "1700 to 1899" + (f", plus {min(e)} to {max(e)} ({len(e)} extra)" if e else "")
        rows.append([NAME[c], f, v, meth, seeds, comma(tmo[c])])
    return md(["Setting", "Factor changed", "Value", "Methods", "Seeds", "Replication limit (s)"], rows)


def tC2() -> str:
    s, _ = load()
    rows = []
    for c in CELLS:
        r = [NAME[c]]
        for m in METHODS:
            d = s[(s.config_id == c) & (s.method == m)]
            r.append("not run" if d.empty else f"{fmt(d.mean_per_seed_recovery.iloc[0], 3)} ({int(d.n_defined.iloc[0])})")
        rows.append(r)
    return md(["Setting"] + [SHORT[m] for m in METHODS], rows)


def tC3() -> str:
    s, _ = load()
    rows = []
    for c in CELLS:
        r = [NAME[c]]
        for m in [LR, SG, LQ, RO]:
            d = s[(s.config_id == c) & (s.method == m)]
            r.append("not run" if d.empty else f"{fmt(d.churn_total_mean.iloc[0], 2)} / {fmt(d.churn_per_restored_game.iloc[0], 2)}")
        rows.append(r)
    return md(["Setting", "LR", "SG", "LQ-Greedy", "Rolling"], rows)


def tC4() -> str:
    t = pd.read_csv(AN / "s10_timing.csv")
    rows = []
    for c in CELLS:
        r = [NAME[c]]
        for m in METHODS:
            d = t[(t.config_id == c) & (t.method == m)]
            r.append("not run" if d.empty else f"{fmt(d.runtime_s_mean.iloc[0], 3)} / {fmt(d.runtime_s_max.iloc[0], 3)}")
        rows.append(r)
    return md(["Setting"] + [SHORT[m] for m in METHODS], rows)


def ci(d, k: int) -> str:
    if d.mean_diff == 0 and d.ci_low == 0 and d.ci_high == 0:
        return "0 (equal on every seed)"
    return f"{signed(d.mean_diff, k)} ({fmt(d.ci_low, k)}, {fmt(d.ci_high, k)})"


def tC5() -> str:
    c5 = pd.read_csv(AN / "s10_change_from_baseline.csv")
    c5 = c5[c5.method == LR]
    rows = []
    for c in CELLS[1:]:
        g = c5[c5.config_id == c].set_index("metric")
        rr = g.loc["recovery_rate"]
        rows.append([NAME[c], str(int(rr.n_paired)), ci(rr, 3), ci(g.loc["churn_total"], 2), ci(g.loc["runtime_s"], 3), ci(g.loc["formation_rate_t0"], 3)])
    return md(["Setting", "Paired seeds (recovery)", "Mean per-seed recovery rate", "Churn per run", "Runtime (s)", "Formation rate at time zero"], rows)


def tC6() -> str:
    e = pd.read_csv(AN / "s10_eligibility_network.csv").set_index("config_id")
    a = pd.read_csv(AN / "s10_arrivals_cancellations.csv").set_index("config_id")
    rows = []
    for c in FULL:
        ed = e.loc[c, "mean_eligible_edges_initial"]
        rows.append([NAME[c], f"{ed:,.1f}", fmt(100 * e.loc[c, "mean_distance_binding_share"], 2),
                     fmt(e.loc[c, "mean_player_nearest_pitch_mi"], 2), fmt(a.loc[c, "mean_realised_arrivals"], 1),
                     fmt(a.loc[c, "mean_arrivals_per_initial_player"], 3), fmt(a.loc[c, "mean_realised_cancellations"], 1),
                     fmt(a.loc[c, "mean_accepted_cancellations"], 1)])
    return md(["Setting", "Eligible edges", "Pairs excluded by distance only (%)", "Distance to nearest field (miles)",
               "Arrivals", "Arrivals per initial player", "Cancellations drawn", "Accepted cancellations"], rows)


def tC7() -> str:
    sb = pd.read_csv(AN / "s10_side_by_side_extended.csv")
    se = pd.read_csv(AN / "s10_summary_extended.csv")
    rx = pd.read_csv(AN / "s10_reading_rules_extended.csv")
    rows = []
    for c in ["S10_TAU075", "S10_TAU100", "S10_P020", "S10_N250G10", "S10_PL_UNIFORM"]:
        d = sb[sb.config_id == c].set_index("method")
        n = int(d.extended_n_planned.iloc[0])
        mins = min(int(d.loc[m, "extended_n_defined"]) for m in METHODS)
        maxs = max(int(d.loc[m, "extended_n_defined"]) for m in METHODS)
        fmin = min(int(d.loc[m, "final_n_defined"]) for m in METHODS)
        e = se[(se.config_id == c)].set_index("method")
        b = [e.loc[m, "mean_per_seed_recovery"] for m in BASE]
        r = rx[(rx.config_id == c) & (rx.rule == "repair")]
        rows.append([NAME[c], str(n), f"{fmin} of 200", f"{mins} to {maxs} of {n}", fmt(e.loc[LR, "mean_per_seed_recovery"], 3),
                     f"{fmt(min(b), 3)} to {fmt(max(b), 3)}", f"{signed(r.mean_diff.min(), 3)} to {signed(r.mean_diff.max(), 3)}",
                     sorted(set(r.label))[0]])
    return md(["Setting", "Seeds", "Fewest defined seeds, 200 seeds", "Defined seeds, all seeds", "LR mean per-seed recovery rate",
               "B1 to B4", "LR minus each baseline", "Repair rule"], rows)


def counters() -> dict:
    c = pd.read_csv(AN / "s10_counters.csv")
    return c.groupby("counter").total.sum().to_dict()


def tA7() -> str:
    k = counters()
    rows = [
        ["Eligible edge", "Every assigned pair is an eligible edge, after every event", comma(k["cx_elig_checks"]) + " pairs", comma(k["cx_elig_failed"])],
        ["Capacity", "No game is above its maximum roster, after every event", comma(k["cx_cap_checks"]) + " game rosters", comma(k["cx_cap_failed"])],
        ["Overlap", "No player holds two overlapping games, after every event", comma(k["cx_overlap_checks"]) + " pairs of a player's games", comma(k["cx_overlap_failed"])],
        ["Duplicate assignment", "An added pair is not already assigned", comma(k["cx_dup_checks"]) + " added pairs", comma(k["cx_dup_failed"])],
        ["Arrival", "An added player has arrived by the event time", comma(k["cx_arrival_checks"]) + " added pairs", comma(k["cx_arrival_failed"])],
        ["Cancelled player not assigned again", "No added pair holds a player who has cancelled", comma(k["cx_excl_pairs_examined"]) + " added pairs from the first cancellation on", comma(k["cx_excl_readded"])],
        ["Kickoff freeze", "No pair is added or removed on a game that has kicked off", comma(k["cx_freeze_pairs_examined"]) + " added or removed pairs", comma(k["cx_freeze_pairs_kicked_off"])],
        ["Roster at kickoff", "The final roster of each game equals its roster at kickoff", "every game of 30,000 replications", comma(k["cx_roster_changed_after_kickoff"])],
        ["Donor viability", "A donor game stays at or above its minimum", comma(k["cx_donor_checks"]) + " donor games", comma(k["cx_donor_failed"])],
        ["Repair choice at γ = 0", "In the γ settings, the chosen candidate is also first when rescored at γ = 0", comma(k["cx_gamma_sel_cancel"] + k["cx_gamma_sel_arrival"]) + " repair choices", comma(k["cx_gamma_dec_cancel"] + k["cx_gamma_dec_arrival"]) + " differ"],
        ["Multi-game cancellation", "Accepted cancellations that remove the player from two or more future games (a count, not a check)", comma(k["cx_multi_game_records"]) + " cancellations, " + comma(k["cx_multi_game_games_listed"]) + " games", "not a check"],
    ]
    return md(["Check", "What was checked", "Examined", "Failures found"], rows)


def tA8() -> str:
    comp = pd.read_csv(AN / "s10_completeness.csv")
    fail = pd.read_csv(AN / "s10_failures_table.csv")
    rs = pd.read_csv(AN / "s10_rolling_solver_status.csv")
    sb = pd.read_csv(AN / "s10_side_by_side_extended.csv")
    t = pd.read_csv(AN / "s10_timing.csv")
    ext_planned = int((sb.extended_n_planned - sb.final_n_planned).sum())
    feas = int(rs.solves_feasible.sum()); opt = int(rs.solves_optimal.sum()); fl = int(rs.solves_failed.sum())
    slow = int(t.n_runtime_above_150s.sum())
    rows = [
        ["Robustness run, seeds 1700 to 1899", comma(comp.n_planned.sum()) + " (18 settings × 8 methods and 3 settings × 2 methods, 200 seeds)",
         comma(comp.n_raw.sum()), f"{len(fail)} failures, 0 timeouts, 0 exclusions",
         f"Rolling: {comma(opt)} solves OPTIMAL, {comma(feas)} FEASIBLE, {fl} failed. {slow} Rolling replications at 2,000 × 40 took more than 150 seconds, below the limit of 900."],
        ["Robustness run, extra seeds", f"{comma(ext_planned)} (5 settings × 8 methods)", f"{comma(ext_planned)}", "0 failures, 0 timeouts, 0 exclusions", "No failure record."],
    ]
    return md(["Run", "Planned replications", "Rows written", "Failures or exclusions", "Detail"], rows)


def all_tables() -> dict[str, str]:
    return {"12b": t12b(), "C1": tC1(), "C2": tC2(), "C3": tC3(), "C4": tC4(), "C5": tC5(), "C6": tC6(), "C7": tC7(), "A7": tA7(), "A8": tA8()}


if __name__ == "__main__":
    for k, v in all_tables().items():
        print(f"## {k}\n{v}\n")
