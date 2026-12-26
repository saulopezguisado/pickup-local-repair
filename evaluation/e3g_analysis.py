import csv, sys
import numpy as np
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, ".")
from evaluation import stats as es

R = "evaluation/results/e3g/e3g_raw.csv"
rows = list(csv.DictReader(open(R)))
P = {"0.2": "E3G_cancel_prob=0.2", "0.3": "E3G_cancel_prob=0.3"}
EIGHT = ["B1", "B2", "B3", "B4", "Proposed", "Proposed-NER", "Proposed-GR", "Proposed-BLR"]
CONTROLS = ["Proposed-no_recovery", "Proposed-no_arrival_repair"]
def rate(r):
    if r["recovery_rate_undefined"].lower() == "true" or r["recovery_rate"] in ("", "nan"):
        return None
    return float(r["recovery_rate"])
def series(p, m):
    out = {}
    for r in rows:
        if r["config_id"] == P[p] and r["method"] == m:
            out[int(r["seed"])] = (rate(r), float(r["lost_games"]), float(r["restored_games"]))
    return out

print("== GATE (168 of 200 defined, the 84 percent share of D17)")
for p in P:
    print(" p", p, " ".join(f"{m}:{sum(1 for v in series(p,m).values() if v[0] is not None)}" for m in EIGHT))

print("\n== LOST AND RESTORED (sums over 200 seeds; defined seeds in brackets)")
for p in P:
    for m in EIGHT + CONTROLS:
        s = series(p, m)
        lost = sum(v[1] for v in s.values()); rest = sum(v[2] for v in s.values())
        d = [v[0] for v in s.values() if v[0] is not None]
        print(f" p={p} {m:26s} lost={int(lost):5d} restored={int(rest):5d} pooled={rest/lost if lost else float('nan'):.3f} mean_rate={np.mean(d):.3f} [{len(d)}]")

print("\n== CONTROL TESTS (paired on seeds where both define the rate; Holm over six per p)")
results = {}
for p in P:
    base = series(p, "Proposed")
    fam = []
    for other in ["B1", "B2", "B3", "B4"] + CONTROLS:
        o = series(p, other)
        seeds = [s for s in base if base[s][0] is not None and o[s][0] is not None]
        a = np.array([base[s][0] for s in seeds]); b = np.array([o[s][0] for s in seeds])
        d = a - b
        w = sps.wilcoxon(d, zero_method="wilcox") if np.any(d != 0) else None
        pval = float(w.pvalue) if w else 1.0
        r = es._rank_biserial(d, "wilcox")
        ci = es.rank_biserial_ci(list(d), zero_method="wilcox")
        fam.append((other, len(seeds), float(np.mean(a - b)), pval, r, ci))
    holm = multipletests([f[3] for f in fam], method="holm")[1]
    results[p] = {f[0]: (f[2], h, f[4], f[5], f[1]) for f, h in zip(fam, holm)}
    print(f" p={p}")
    for f, h in zip(fam, holm):
        print(f"   Proposed vs {f[0]:26s} n={f[1]:3d} meanDiff={f[2]:+.3f} holm_p={h:.4g} r={f[4]:+.3f} CI={f[5]}")

print("\n== RULES")
for p in P:
    r1 = results[p]["Proposed-no_arrival_repair"]
    r2 = results[p]["Proposed-no_recovery"]
    print(f" p={p} R1 (arrival repair required): meanDiff={r1[0]:+.3f} holm={r1[1]:.4g}  -> {'MET' if r1[0] >= 0.10 and r1[1] < 0.05 else 'not met'}")
    print(f" p={p} R2 (cancellation step adds nothing): |meanDiff|={abs(r2[0]):.3f} holm={r2[1]:.4g} -> {'MET' if abs(r2[0]) < 0.05 and r2[1] >= 0.05 else 'not met'}")
