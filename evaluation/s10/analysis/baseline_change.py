"""Change from the Baseline_Cell (R11.8, R11.9, R11.10, R12.16).

For each Cell other than the Baseline_Cell and each method of that Cell: the paired difference
(Cell minus Baseline_Cell, same method, same seed) of

* ``recovery_rate`` on seeds where the rate is defined in both Cells (``lost_games > 0``),
* ``churn_total``, ``runtime_s`` and ``formation_rate_t0`` on seeds with a finite value in both Cells.

Only Final_Seeds (1700 to 1899) are used, because every Cell shares them (R12.16). The caller removes
Extension_Seed rows before the call, and this module drops any row outside the planned seeds again.
Every row is labelled ``descriptive`` and every p-value is uncorrected (R11.10). For the size Cells the
instance on a seed differs from the baseline instance on that seed, so the pairing is by seed label only.
For each Gamma_Cell the rows for LR and SG are the comparisons of R11.9.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from evaluation.s10 import constants as C
from evaluation.s10.analysis.common import Plan
from evaluation.s9.analyze_recovery import recovery_defined_frame
from evaluation.s9.analyze_static import default_stats_config
from evaluation.s9.seed_guard import seed_set_hash
from evaluation.stats import StatsConfig, bootstrap_ci

__all__ = ["CHANGE_METRICS", "CHANGE_COLUMNS", "build_change_from_baseline", "metric_series"]

CHANGE_METRICS: tuple[str, ...] = ("recovery_rate", "churn_total", "runtime_s", "formation_rate_t0")
MIN_PAIRS = 10  # as S9 Requirement 9.6 and R11.6

CHANGE_COLUMNS: tuple[str, ...] = (
    "config_id",
    "comparison",
    "method",
    "metric",
    "n_planned",
    "n_raw_cell",
    "n_raw_baseline",
    "n_defined_cell",
    "n_defined_baseline",
    "n_paired",
    "paired_seed_list_sha256",
    "mean_cell",
    "mean_baseline",
    "mean_diff",
    "ci_low",
    "ci_high",
    "ci_method",
    "n_resamples",
    "p_uncorrected",
    "p_correction",
    "status",
    "ci_undefined_reason",
    "pairing_note",
    "evidence_label",
)


def metric_series(raw: pd.DataFrame, cell: str, method: str, metric: str) -> pd.Series:
    """Finite values of ``metric`` by seed for one Cell and method (recovery: defined rows only)."""
    if metric == "recovery_rate":
        if raw.empty:
            return pd.Series(dtype=float)
        frame = recovery_defined_frame(raw, cell, metric=metric)
        frame = frame[frame["method"] == method]
        values = pd.Series(frame["__defined_value"].to_numpy(dtype=float), index=frame["seed"].astype(int).to_numpy())
    else:
        frame = raw[(raw["config_id"] == cell) & (raw["method"] == method)]
        if frame.empty or metric not in frame.columns:
            return pd.Series(dtype=float)
        values = pd.Series(
            pd.to_numeric(frame[metric], errors="coerce").to_numpy(dtype=float),
            index=frame["seed"].astype(int).to_numpy(),
        )
        flag = f"{metric}_undefined"
        if flag in frame.columns:
            undefined = frame[flag].astype(str).str.strip().str.lower().isin(["true", "1", "yes"]).to_numpy()
            values = values.where(~undefined)
    values = values[np.isfinite(values.to_numpy(dtype=float))]
    return values[~values.index.duplicated(keep="first")].sort_index()


def _pairing_note(cell: str) -> str:
    if cell.startswith("S10_N"):
        return "paired by seed label only; the instance on a seed differs from the baseline instance"
    return ""


def _diff_row(
    cell: str,
    method: str,
    metric: str,
    comparison: str,
    series_cell: pd.Series,
    series_base: pd.Series,
    n_raw_cell: int,
    n_raw_base: int,
    n_planned: int,
    cfg: StatsConfig,
) -> dict[str, Any]:
    seeds = sorted(set(series_cell.index) & set(series_base.index))
    a = series_cell.loc[seeds].to_numpy(dtype=float)
    b = series_base.loc[seeds].to_numpy(dtype=float)
    diffs = np.round(a - b, cfg.decimals)
    n = len(seeds)
    row: dict[str, Any] = {
        "config_id": cell,
        "comparison": comparison,
        "method": method,
        "metric": metric,
        "n_planned": n_planned,
        "n_raw_cell": n_raw_cell,
        "n_raw_baseline": n_raw_base,
        "n_defined_cell": int(len(series_cell)),
        "n_defined_baseline": int(len(series_base)),
        "n_paired": n,
        "paired_seed_list_sha256": seed_set_hash(seeds),
        "mean_cell": float(np.mean(a)) if n else None,
        "mean_baseline": float(np.mean(b)) if n else None,
        "mean_diff": float(np.mean(a - b)) if n else None,
        "ci_low": None,
        "ci_high": None,
        "ci_method": cfg.ci_method,
        "n_resamples": cfg.n_resamples,
        "p_uncorrected": None,
        "p_correction": "uncorrected",
        "status": "",
        "ci_undefined_reason": "",
        "pairing_note": _pairing_note(cell),
        "evidence_label": "descriptive",
    }
    if n == 0:
        row["status"] = "insufficient data"
        row["ci_undefined_reason"] = "no paired seeds"
        return row
    if n < MIN_PAIRS:
        row["status"] = "insufficient data"
        row["ci_undefined_reason"] = f"fewer than {MIN_PAIRS} paired seeds"
        return row
    if bool(np.all(diffs == 0.0)):
        row["status"] = "no difference"
        row["ci_low"] = row["ci_high"] = 0.0
        return row
    res = scipy_stats.wilcoxon(diffs, zero_method=cfg.zero_method, alternative="two-sided")
    row["p_uncorrected"] = float(res.pvalue)
    low, high = bootstrap_ci(diffs, stat="mean", n_resamples=cfg.n_resamples, method=cfg.ci_method, rng_seed=cfg.rng_seed)
    row["ci_low"], row["ci_high"] = float(low), float(high)
    row["status"] = "tested"
    return row


def build_change_from_baseline(
    raw_final: pd.DataFrame,
    plan: Plan,
    stats_cfg: Optional[StatsConfig] = None,
) -> pd.DataFrame:
    """The ``s10_change_from_baseline.csv`` rows, label ``descriptive``."""
    cfg = stats_cfg if stats_cfg is not None else default_stats_config()
    allowed = set(int(s) for s in plan.planned_seeds)
    raw = raw_final[raw_final["seed"].astype(int).isin(allowed)] if not raw_final.empty else raw_final
    rows: list[dict[str, Any]] = []
    for cell in plan.cells:
        if cell == plan.baseline:
            continue
        comparison = "gamma_cell_vs_baseline" if cell in C.GAMMA_CELLS else "cell_vs_baseline"
        for method in plan.methods(cell):
            n_raw_cell = int(((raw["config_id"] == cell) & (raw["method"] == method)).sum()) if not raw.empty else 0
            n_raw_base = int(((raw["config_id"] == plan.baseline) & (raw["method"] == method)).sum()) if not raw.empty else 0
            for metric in CHANGE_METRICS:
                rows.append(
                    _diff_row(
                        cell,
                        method,
                        metric,
                        comparison,
                        metric_series(raw, cell, method, metric),
                        metric_series(raw, plan.baseline, method, metric),
                        n_raw_cell,
                        n_raw_base,
                        plan.n_planned,
                        cfg,
                    )
                )
    return pd.DataFrame.from_records(rows, columns=list(CHANGE_COLUMNS))
