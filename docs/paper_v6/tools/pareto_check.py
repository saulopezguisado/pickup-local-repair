"""Read-only check for the Pareto comparison (paper Table 10b) and the all-methods check.

Reads only result files. Writes nothing. Run from the project root:
    python3 docs/paper_v6/tools/pareto_check.py

Dominance (exact comparison of the stored floats, no tolerance): method A dominates
method B when A is at least as good on all three measures (higher mean per-seed
recovery rate, lower mean churn per run, lower mean runtime) and strictly better on at
least one. A method is non-dominated when no other method dominates it.
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "evaluation" / "results_v4"
RUN = RES / "runs" / "s9c-20261207T082806Z-recovery"
RAW = RUN / "recovery" / "s9r_recovery_raw.csv"
SUMMARY = RUN / "recovery" / "s9r_recovery_summary.csv"
TRADEOFF = RES / "paper_v4_tradeoff.csv"
RUNTIME = RES / "s9c_runtime_summary.csv"

# trade-off file label -> paper label
PAPER = {"B1": "B1", "B2": "B2", "B3": "B3", "B4": "B4", "Main": "LR", "Proposed": "SG",
         "LQ-Greedy": "LQ-Greedy", "Rolling": "Rolling", "CP-SAT": "Global-CP"}
ORDER = ["B1", "B2", "B3", "B4", "LR", "SG", "LQ-Greedy", "Rolling", "Global-CP"]
# raw / summary method name -> paper label (all 14)
RAW_NAME = {"B1": "B1", "B2": "B2", "B3": "B3", "B4": "B4", "S9-Recovery-Main": "LR",
            "S9-Recovery-no_recovery": "LR, no replacement after cancellations",
            "S9-Recovery-no_arrival_repair": "LR, no repair after arrivals",
            "Proposed": "SG", "S9-Recovery-NER": "LR-NER", "S9-Recovery-GR": "LR-GR",
            "S9-Recovery-BLR": "LR-BLR", "S9-Recovery-LQ-Greedy": "LQ-Greedy",
            "S9-Recovery-CPSAT": "Global-CP", "S9-Recovery-Rolling": "Rolling"}
CFG = {0.30: "S9R_FINAL_p030", 0.20: "S9R_FINAL_p020"}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def dominates(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    """a, b = (recovery, churn, runtime). Higher recovery, lower churn, lower runtime."""
    ge = a[0] >= b[0] and a[1] <= b[1] and a[2] <= b[2]
    gt = a[0] > b[0] or a[1] < b[1] or a[2] < b[2]
    return ge and gt


def dominance_sets(vals: dict[str, tuple[float, float, float]]) -> dict[str, list[str]]:
    return {m: [o for o in vals if o != m and dominates(vals[o], vals[m])] for m in vals}


def main() -> None:
    trade = read(TRADEOFF)
    rt = read(RUNTIME)
    summ = read(SUMMARY)
    raw = read(RAW)

    for p in (0.30, 0.20):
        cfg = CFG[p]
        print(f"\n===== p = {p:.2f} (nine methods of Table 9) =====")
        vals: dict[str, tuple[float, float, float]] = {}
        info: dict[str, dict[str, float]] = {}
        for r in trade:
            if r["config_id"] != cfg:
                continue
            m = PAPER[r["method"]]
            vals[m] = (float(r["mean_recovery_rate"]), float(r["mean_churn_per_run"]), float(r["mean_runtime_s"]))
            info[m] = {"defined": int(r["defined_rate_seeds"]), "raw_rows": int(r["raw_rows"])}
        # cross-checks against the two other files and the raw file
        for r in summ:
            if r["config_id"] != cfg or r["method"] not in RAW_NAME:
                continue
            m = RAW_NAME[r["method"]]
            if m in vals:
                a = float(r["mean_per_seed_recovery"]); c = float(r["churn_total_mean"])
                assert abs(a - vals[m][0]) < 1e-12, (m, "recovery", a, vals[m][0])
                assert abs(c - vals[m][1]) < 1e-12, (m, "churn", c, vals[m][1])
                assert int(r["n_defined"]) == info[m]["defined"], (m, "defined")
        mm = {}
        for r in rt:
            if r["config_id"] != cfg or not r["run_id"].endswith("recovery"):
                continue
            name = r["method"]
            if name in RAW_NAME and RAW_NAME[name] in vals:
                m = RAW_NAME[name]
                assert abs(float(r["runtime_s_mean"]) - vals[m][2]) < 1e-12, (m, "runtime")
                mm[m] = float(r["runtime_s_max"])
        # raw recomputation and min / max runtime
        rmin: dict[str, float] = {}; rmax: dict[str, float] = {}
        for name, m in RAW_NAME.items():
            if m not in vals:
                continue
            sel = [r for r in raw if r["config_id"] == cfg and r["method"] == name]
            rts = [float(r["runtime_s"]) for r in sel]
            ch = [float(r["churn_total"]) for r in sel]
            rates = [float(r["recovery_rate"]) for r in sel if r["recovery_rate"] != ""]
            assert abs(statistics.mean(rts) - vals[m][2]) < 1e-12
            assert abs(statistics.mean(ch) - vals[m][1]) < 1e-12
            assert abs(statistics.mean(rates) - vals[m][0]) < 1e-12
            rmin[m] = min(rts); rmax[m] = max(rts)
            assert abs(rmax[m] - mm[m]) < 1e-9
        print("cross-checks passed: recovery, churn, defined seeds (summary file); runtime mean and max "
              "(runtime summary); all three recomputed from the raw file")
        dom = dominance_sets(vals)
        print("\n| Method | Mean per-seed recovery rate | Mean churn per run | Mean runtime (s) | Defined seeds (of 200) | Non-dominated? |")
        for m in ORDER:
            rec, ch, rtm = vals[m]
            nd = "Yes" if not dom[m] else "Dominated by " + ", ".join(dom[m])
            print(f"| {m} | {rec:.3f} | {ch:.2f} | {rtm:.3f} | {info[m]['defined']} | {nd} |")
        print("\nfull-precision values:")
        for m in ORDER:
            print(f"  {m:10s} rec={vals[m][0]!r} churn={vals[m][1]!r} runtime={vals[m][2]!r} "
                  f"min_rt={rmin[m]:.6f} max_rt={rmax[m]:.6f}")
        print("non-dominated:", [m for m in ORDER if not dom[m]])
        # which dominance claims rest on runtime alone (A ties B on recovery and churn, or A is worse on
        # no measure and strictly better only on runtime)
        print("\ndominance pairs where the only strict advantage is runtime:")
        for b in ORDER:
            for a in dom[b]:
                if vals[a][0] == vals[b][0] and vals[a][1] == vals[b][1]:
                    print(f"  {a} dominates {b}: same recovery and churn, runtime {vals[a][2]:.6f} vs {vals[b][2]:.6f}"
                          f" (difference {vals[b][2]-vals[a][2]:.6f} s)")
        print("\nruntime-only pairs (A at least as good on recovery and churn, strict better only on runtime"
              " is the same as above); pairs where runtime strictly decides between tied recovery and tied churn: see list.")
        print("\npairs where the dominator is better on recovery or churn AND runtime difference is small (<0.01 s):")
        for b in ORDER:
            for a in dom[b]:
                strict_other = vals[a][0] > vals[b][0] or vals[a][1] < vals[b][1]
                print(f"  {a} > {b}: rec {vals[a][0]:.4f} vs {vals[b][0]:.4f}; churn {vals[a][1]:.3f} vs {vals[b][1]:.3f};"
                      f" runtime {vals[a][2]:.4f} vs {vals[b][2]:.4f}; strict on recovery or churn: {strict_other}")

    # all 14 methods at p = 0.30 and p = 0.20, from summary + runtime summary (raw for churn check)
    for p in (0.30, 0.20):
        cfg = CFG[p]
        print(f"\n===== all 14 methods at p = {p:.2f} =====")
        vals = {}
        extra = {}
        for r in summ:
            if r["config_id"] != cfg:
                continue
            m = RAW_NAME[r["method"]]
            vals[m] = [float(r["mean_per_seed_recovery"]), float(r["churn_total_mean"]), None]
            extra[m] = (int(float(r["total_restored_games"])), int(float(r["total_lost_games"])), int(r["n_defined"]))
        for r in rt:
            if r["config_id"] != cfg or not r["run_id"].endswith("recovery"):
                continue
            vals[RAW_NAME[r["method"]]][2] = float(r["runtime_s_mean"])
        t = {m: tuple(v) for m, v in vals.items()}
        dom = dominance_sets(t)  # type: ignore[arg-type]
        for m in vals:
            print(f"  {m:40s} rec={vals[m][0]:.6f} churn={vals[m][1]:.6f} rt={vals[m][2]:.6f} "
                  f"restored/lost={extra[m][0]}/{extra[m][1]} defined={extra[m][2]}")
        print("non-dominated among all 14:", [m for m in vals if not dom[m]])
        for m in vals:
            if dom[m]:
                print(f"  {m} is dominated by {dom[m]}")
        lr_dom = [m for m in vals if m != "LR" and dominates(t[m], t["LR"])]
        print("methods that dominate LR (strict definition):", lr_dom)
        if "LR-BLR" in vals:
            a, b = vals["LR-BLR"], vals["LR"]
            print(f"  LR-BLR vs LR: recovery {a[0]!r} vs {b[0]!r}; churn {a[1]!r} vs {b[1]!r}; "
                  f"runtime {a[2]!r} vs {b[2]!r} (difference {b[2]-a[2]:.6f} s)")
        # LR-BLR runtime spread
        for name in ("S9-Recovery-Main", "S9-Recovery-BLR"):
            sel = [float(r["runtime_s"]) for r in raw if r["config_id"] == cfg and r["method"] == name]
            print(f"  {RAW_NAME[name]} runtime min {min(sel):.6f} max {max(sel):.6f} median {statistics.median(sel):.6f}")


if __name__ == "__main__":
    main()


def extra_checks() -> None:
    """Two-measure dominance (recovery and churn only) and per-seed runtime differences."""
    raw = read(RAW)
    trade = read(TRADEOFF)
    print("\n===== extra checks =====")
    for p in (0.30, 0.20):
        cfg = CFG[p]
        v2 = {PAPER[r["method"]]: (float(r["mean_recovery_rate"]), float(r["mean_churn_per_run"]), 0.0)
              for r in trade if r["config_id"] == cfg}
        d2 = dominance_sets(v2)
        print(f"p = {p:.2f}: non-dominated on recovery and churn only (runtime ignored):",
              [m for m in ORDER if not d2[m]])
        for m in ORDER:
            if d2[m]:
                print(f"   {m} dominated by {d2[m]}")

    def paired(cfg: str, a: str, b: str) -> None:
        ra = {int(r["seed"]): float(r["runtime_s"]) for r in raw if r["config_id"] == cfg and r["method"] == a}
        rb = {int(r["seed"]): float(r["runtime_s"]) for r in raw if r["config_id"] == cfg and r["method"] == b}
        seeds = sorted(set(ra) & set(rb))
        d = [ra[s] - rb[s] for s in seeds]
        print(f"  {cfg} runtime {a} minus {b}: seeds {len(d)}, mean {statistics.mean(d):.6f}, "
              f"sd {statistics.stdev(d):.6f}, first faster on {sum(x < 0 for x in d)}, "
              f"slower on {sum(x > 0 for x in d)}, tied {sum(x == 0 for x in d)}")
    for cfg in CFG.values():
        paired(cfg, "B4", "B2")
        paired(cfg, "B2", "B1")
        paired(cfg, "S9-Recovery-BLR", "S9-Recovery-Main")


if __name__ == "__main__":
    extra_checks()
