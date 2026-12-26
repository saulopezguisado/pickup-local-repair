"""Post hoc recovery/disruption trade-off for the v4 paper (not pre-registered).

Reads only the final recovery run's raw file and writes:

* paper_v4_tradeoff.csv       descriptive trade-off per method and probability
* paper_v4_tradeoff_churn_tests.csv  post hoc paired tests of churn_total,
  Main minus each designed competitor at p = 0.30, Holm over the three tests
* docs/paper_v4/figures/fig3_recovery_vs_churn.png
* paper_v4_tradeoff_provenance.json  input and output SHA-256 values

The churn tests were added after the results were known. They are labelled
post hoc and are not part of any family fixed before the runs. They reuse the
project's frozen statistics settings (evaluation/configs/stats.toml) and the
same functions the frozen analysis uses (evaluation.stats.wilcoxon_pair, holm).
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from evaluation import stats as S  # noqa: E402

RUN = HERE / "runs" / "s9c-20261207T082806Z-recovery"
RAW = RUN / "recovery" / "s9r_recovery_raw.csv"
STATS_TOML = ROOT / "evaluation" / "configs" / "stats.toml"
OUT_TABLE = HERE / "paper_v4_tradeoff.csv"
OUT_TESTS = HERE / "paper_v4_tradeoff_churn_tests.csv"
OUT_FIG = ROOT / "docs" / "paper_v4" / "figures" / "fig3_recovery_vs_churn.png"
OUT_PROV = HERE / "paper_v4_tradeoff_provenance.json"

CONFIGS = {"S9R_FINAL_p030": 0.30, "S9R_FINAL_p020": 0.20}
LABEL = {
    "B1": "B1",
    "B2": "B2",
    "B3": "B3",
    "B4": "B4",
    "S9-Recovery-Main": "Main",
    "Proposed": "Proposed",
    "S9-Recovery-LQ-Greedy": "LQ-Greedy",
    "S9-Recovery-Rolling": "Rolling",
    "S9-Recovery-CPSAT": "CP-SAT",
}
MAIN = "S9-Recovery-Main"
COMPETITORS = ("S9-Recovery-LQ-Greedy", "S9-Recovery-CPSAT", "S9-Recovery-Rolling")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def num(value: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_rows() -> list[dict[str, str]]:
    with RAW.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def descriptive(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for config_id, p in CONFIGS.items():
        for method, label in LABEL.items():
            sel = [r for r in rows if r["config_id"] == config_id and r["method"] == method]
            if not sel:
                continue
            rates = [num(r["recovery_rate"]) for r in sel]
            rates = [v for v in rates if v is not None]
            churn = [num(r["churn_total"]) for r in sel]
            if any(v is None for v in churn):
                raise SystemExit(f"churn undefined for {method} in {config_id}")
            runtime = [num(r["runtime_s"]) for r in sel]
            if any(v is None for v in runtime):
                raise SystemExit(f"runtime undefined for {method} in {config_id}")
            restored = sum(num(r["restored_games"]) or 0.0 for r in sel)
            lost = sum(num(r["lost_games"]) or 0.0 for r in sel)
            churn_sum = sum(churn)
            out.append(
                {
                    "config_id": config_id,
                    "cancel_prob": p,
                    "method": label,
                    "raw_rows": len(sel),
                    "defined_rate_seeds": len(rates),
                    "mean_recovery_rate": statistics.mean(rates) if rates else "",
                    "restored_games": int(restored),
                    "lost_games": int(lost),
                    "churn_total_sum": int(churn_sum),
                    "mean_churn_per_run": statistics.mean(churn),
                    "churn_per_restored_game": (churn_sum / restored) if restored else "",
                    "mean_runtime_s": statistics.mean(runtime),
                }
            )
    return out


def churn_tests(rows: list[dict[str, str]], cfg: dict) -> list[dict[str, object]]:
    sel = [r for r in rows if r["config_id"] == "S9R_FINAL_p030"]
    by = {(r["method"], int(r["seed"])): num(r["churn_total"]) for r in sel}
    seeds = sorted({int(r["seed"]) for r in sel})
    results = []
    for comp in COMPETITORS:
        pairs = [(by[(MAIN, s)], by[(comp, s)]) for s in seeds if (MAIN, s) in by and (comp, s) in by]
        a = [x for x, _ in pairs]
        b = [y for _, y in pairs]
        res = S.wilcoxon_pair(
            a,
            b,
            decimals=int(cfg["decimals"]),
            zero_method=str(cfg["zero_method"]),
            method_a="Main",
            method_b=LABEL[comp],
            n_resamples=int(cfg["n_resamples"]),
            ci_method=str(cfg["ci_method"]),
            rng_seed=int(cfg["rng_seed"]),
        )
        wins = sum(1 for x, y in pairs if round(x - y, 6) > 0)
        ties = sum(1 for x, y in pairs if round(x - y, 6) == 0)
        losses = sum(1 for x, y in pairs if round(x - y, 6) < 0)
        results.append((res, wins, ties, losses))
    corrected = S.holm([r for r, *_ in results])
    out = []
    for (res, wins, ties, losses), cor in zip(results, corrected):
        out.append(
            {
                "comparison": f"Main vs {cor.method_b}",
                "metric": "churn_total",
                "config_id": "S9R_FINAL_p030",
                "label": "post hoc (not pre-registered)",
                "n": cor.n,
                "mean_diff": cor.mean_diff,
                "median_diff": cor.median_diff,
                "ci_low": cor.ci_low,
                "ci_high": cor.ci_high,
                "p_uncorrected": cor.p_uncorrected,
                "p_holm": cor.p_holm,
                "rank_biserial_r": cor.r,
                "r_ci_low": cor.r_ci_low,
                "r_ci_high": cor.r_ci_high,
                "wins_main_higher": wins,
                "ties": ties,
                "losses_main_lower": losses,
            }
        )
    return out


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def figure(table: list[dict[str, object]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = [r for r in table if r["config_id"] == "S9R_FINAL_p030"]
    fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=200)
    style = {
        "LR": ("o", "#1f4e79", 70),
        "SG": ("s", "#6b6b6b", 45),
        "LQ-Greedy": ("^", "#b35900", 55),
        "Rolling": ("D", "#7a1f5c", 45),
        "Global-CP": ("v", "#2e6b2e", 55),
    }
    display = {"Main": "LR", "Proposed": "SG", "CP-SAT": "Global-CP"}
    # x axis: churn per run plus 0.1 so the zero-churn baselines fit a log scale
    for r in pts:
        name = display.get(str(r["method"]), str(r["method"]))
        x = float(r["mean_churn_per_run"]) + 0.1
        y = float(r["mean_recovery_rate"])
        marker, colour, size = style.get(name, ("o", "#9e9e9e", 30))
        ax.scatter([x], [y], marker=marker, s=size, color=colour, zorder=3)
        dx, dy = 1.12, 0.0
        if name in {"B1", "B2", "B3", "B4"}:
            dy = {"B1": 0.012, "B2": 0.026, "B3": -0.004, "B4": -0.024}[name]
        ax.annotate(name, (x, y), xytext=(x * dx, y + dy), fontsize=8, va="center")
    ax.set_xscale("log")
    ax.set_xlabel("Mean churn per run, players moved (log scale, plus 0.1)")
    ax.set_ylabel("Mean per-seed recovery rate")
    ax.set_ylim(0.0, 0.7)
    ax.grid(True, which="both", linewidth=0.3, alpha=0.5)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)
    plt.close(fig)


def main() -> None:
    cfg = tomllib.loads(STATS_TOML.read_text(encoding="utf-8"))["stats"]
    rows = load_rows()
    table = descriptive(rows)
    tests = churn_tests(rows, cfg)
    write_csv(OUT_TABLE, table)
    write_csv(OUT_TESTS, tests)
    figure(table)
    prov = {
        "script": str(Path(__file__).relative_to(ROOT)),
        "script_sha256": sha256(Path(__file__)),
        "label": "post hoc, not pre-registered; descriptive table and churn tests",
        "inputs": {
            str(RAW.relative_to(ROOT)): sha256(RAW),
            str(STATS_TOML.relative_to(ROOT)): sha256(STATS_TOML),
        },
        "outputs": {
            str(p.relative_to(ROOT)): sha256(p) for p in (OUT_TABLE, OUT_TESTS, OUT_FIG)
        },
        "utc": datetime.now(timezone.utc).isoformat(),
    }
    OUT_PROV.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
