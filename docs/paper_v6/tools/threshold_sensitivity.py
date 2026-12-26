"""Sensitivity calculation for the reliability threshold (done after the runs; runs no experiment).

With at least 168 defined seeds of 200 for each of two methods, at least 136 seeds are paired.
The script gives the smallest standardized paired difference that a two-sided Wilcoxon
signed-rank test detects with 80 percent power at the strictest Holm level of a four-test and a
three-test family, using the normal approximation and the Wilcoxon efficiency 3/pi for normal
differences, and converts it with the observed spread of the paired differences.

  python3 docs/paper_v6/tools/threshold_sensitivity.py
"""
from math import pi, sqrt
from pathlib import Path

import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "evaluation/results_v4/runs/s9c-20261207T082806Z-recovery/recovery/s9r_recovery_raw.csv"

n_min = 168 + 168 - 200
raw = pd.read_csv(RAW)
w = raw[raw.config_id == "S9R_FINAL_p030"].pivot(index="seed", columns="method", values="recovery_rate")
sds = {m: (w["S9-Recovery-Main"] - w[m]).dropna().std(ddof=1)
       for m in ["B1", "B2", "B3", "B4", "S9-Recovery-LQ-Greedy", "S9-Recovery-Rolling"]}
print("minimum paired seeds:", n_min)
for k in (4, 3):
    dz = (norm.ppf(1 - 0.05 / k / 2) + norm.ppf(0.8)) / sqrt(n_min * 3 / pi)
    print(f"family of {k}: detectable standardized difference {dz:.3f};",
          "in recovery rate", {m: round(float(dz * s), 3) for m, s in sds.items()})
print("sd of paired differences", {m: round(float(s), 3) for m, s in sds.items()})
