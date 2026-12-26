import csv, math
from collections import Counter
R = "evaluation/results/e3g/"
rows = list(csv.DictReader(open(R + "e3g_raw.csv")))
print("A1 raw rows:", len(rows), "expected 4000")
print("   per (config, method):", sorted(Counter((r["config_id"], r["method"]) for r in rows).values())[:1], "...", max(Counter((r["config_id"], r["method"]) for r in rows).values()))
print("   seeds:", min(int(r["seed"]) for r in rows), "to", max(int(r["seed"]) for r in rows), "distinct", len(set(r["seed"] for r in rows)))
fl = list(csv.DictReader(open(R + "failures.csv")))
print("   failures rows for E3G:", len([f for f in fl if f["experiment"] == "E3G"]))
bad = []
undef_ok = 0
for r in rows:
    lost = float(r["lost_games"]); rest = float(r["restored_games"])
    und = r["recovery_rate_undefined"].lower() == "true" or r["recovery_rate"] in ("", "nan")
    if lost > 0:
        if und or abs(float(r["recovery_rate"]) * lost - rest) > 1e-9:
            bad.append((r["config_id"], r["method"], r["seed"], r["recovery_rate"], lost, rest))
    else:
        if not und:
            bad.append(("defined with lost=0", r["config_id"], r["method"], r["seed"], r["recovery_rate"]))
print("A2 identity violations:", len(bad), bad[:3])
