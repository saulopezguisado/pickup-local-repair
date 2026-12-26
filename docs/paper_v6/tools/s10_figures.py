"""Draw Figures 2 and 3 of the v5 paper from the s10 analysis tables (read-only on evaluation/).
Writes only docs/paper_v6/figures/fig_s10_recovery.png and fig_s10_runtime.png.
  python3 docs/paper_v6/tools/s10_figures.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
AN = ROOT / "evaluation/results_v5/runs/s10f-20261212T185232Z/analysis"
OUT = ROOT / "docs/paper_v6/figures"
LABEL = {
    "S10_BASE": "Baseline", "S10_TAU075": "τ = 0.75", "S10_TAU100": "τ = 1.0",
    "S10_P010": "p = 0.10", "S10_P020": "p = 0.20", "S10_P040": "p = 0.40", "S10_P050": "p = 0.50",
    "S10_N250G5": "250 × 5", "S10_N250G10": "250 × 10", "S10_N1000G10": "1,000 × 10",
    "S10_N1000G20": "1,000 × 20", "S10_N2000G40": "2,000 × 40",
    "S10_PL_UNIFORM": "Uniform placement", "S10_PL_FIELD": "Near-field placement",
    "S10_AR_PEAK": "Peak-hour arrivals", "S10_AR_BURST": "Bursty arrivals",
    "S10_CX_NEARKO": "Near-kickoff cancel.", "S10_CX_RHO050": "Correlated cancel.",
}
M = {"S9-Recovery-Main": ("LR", "o", "#1f4e9c"), "Proposed": ("SG", "s", "#7f7f7f"),
     "S9-Recovery-LQ-Greedy": ("LQ-Greedy", "^", "#c0392b"), "S9-Recovery-Rolling": ("Rolling", "D", "#27ae60")}
BASE = ["B1", "B2", "B3", "B4"]


def recovery() -> None:
    s = pd.read_csv(AN / "s10_summary.csv")
    cells = list(LABEL)
    x = range(len(cells))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, c in enumerate(cells):
        b = s[(s.config_id == c) & s.method.isin(BASE)].mean_per_seed_recovery
        ax.plot([i, i], [b.min(), b.max()], color="#bbbbbb", lw=6, solid_capstyle="butt", zorder=1,
                label="B1 to B4 (range)" if i == 0 else None)
    for j, (m, (name, mk, col)) in enumerate(M.items()):
        d = s[s.method == m].set_index("config_id").reindex(cells)
        off = (j - 1.5) * 0.12
        for i, c in enumerate(cells):
            ok = d.loc[c, "n_defined"] >= 168
            ax.scatter(i + off, d.loc[c, "mean_per_seed_recovery"], marker=mk, s=34, zorder=3,
                       facecolors=col if ok else "white", edgecolors=col, linewidths=1.2,
                       label=name if i == 0 else None)
    ax.set_xticks(list(x))
    ax.set_xticklabels([LABEL[c] for c in cells], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Mean per-seed recovery rate")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#eeeeee")
    for k in (0.5, 2.5, 6.5, 11.5, 13.5, 15.5):
        ax.axvline(k, color="#dddddd", lw=0.8)
    ax.legend(fontsize=8, ncol=5, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(OUT / "fig_s10_recovery.png", dpi=200)


def runtime() -> None:
    t = pd.read_csv(AN / "s10_timing.csv")
    cells = ["S10_N250G5", "S10_N250G10", "S10_BASE", "S10_N1000G10", "S10_N1000G20", "S10_N2000G40"]
    lab = ["250 × 5", "250 × 10", "500 × 10\n(baseline)", "1,000 × 10", "1,000 × 20", "2,000 × 40"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for m in ["S9-Recovery-Main", "S9-Recovery-LQ-Greedy", "S9-Recovery-Rolling"]:
        name, mk, col = M[m]
        d = t[t.method == m].set_index("config_id").reindex(cells)
        ax.plot(range(len(cells)), d.runtime_s_mean, marker=mk, color=col, label=f"{name}, mean")
        ax.plot(range(len(cells)), d.runtime_s_max, marker=mk, color=col, ls="--", mfc="white", label=f"{name}, maximum")
    ax.set_yscale("log")
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels(lab, fontsize=8)
    ax.set_xlabel("Initial players × games")
    ax.set_ylabel("Runtime per replication (s), log scale")
    ax.grid(axis="y", which="both", color="#eeeeee")
    ax.legend(fontsize=7, ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_s10_runtime.png", dpi=200)


if __name__ == "__main__":
    recovery()
    runtime()
