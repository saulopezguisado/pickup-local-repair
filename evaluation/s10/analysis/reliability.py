"""Reliability, summary and method order of the S10 analysis (R10.3 to R10.6, R12.1 to R12.10, R11.12).

The counts and the gate come from the unchanged S9 helpers ``build_recovery_reliability`` and
``build_recovery_summary``. This module only calls them once per Cell (the S9 helpers take one method
list for all Cells, and the Gamma_Cells have two methods), then adds the S10 columns:

* reliability: ``seed_block_rule``, ``n_lost_game_seeds``, ``share_with_lost_game`` (R12.10),
  ``n_failure_rows``, ``n_timeout_rows``;
* summary: ``cancel_prob`` from the Cell's own config, ``churn_total_sum``,
  ``churn_per_restored_game`` (undefined at 0 restored games, R10.4), ``runtime_s_mean`` and
  ``runtime_s_max`` (R8.12), ``formation_rate_t0_mean`` (R10.5), ``method_order_rank`` (R11.12).

Extension rows must be removed before these functions are called (R12.1); the S9 helper refuses a raw row
outside the planned seeds, which makes a leak fail loudly.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from evaluation.s10.analysis.common import AnalysisError, Plan, excluded_failures
from evaluation.s9.analyze_recovery import build_recovery_reliability, build_recovery_summary

__all__ = [
    "build_method_order",
    "build_reliability",
    "build_summary",
    "assert_recovery_identity",
    "reliability_lookup",
]

SEED_BLOCK_RULE = "final_200"
#: Relative tolerance of the identity ``recovery_rate x lost_games = restored_games`` (R10.6).
IDENTITY_TOLERANCE = 1e-9


def _num(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _truth(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def assert_recovery_identity(raw: pd.DataFrame) -> int:
    """Assert ``recovery_rate x lost_games = restored_games`` on rows with ``lost_games > 0`` only (R10.6).

    Returns the number of rows checked. Zero-loss rows are never checked (their rate is undefined).
    """
    if raw.empty or "lost_games" not in raw.columns:
        return 0
    checked = 0
    for row in raw.to_dict(orient="records"):
        lost = _num(row.get("lost_games"))
        if lost is None or lost <= 0:
            continue
        rate = _num(row.get("recovery_rate"))
        restored = _num(row.get("restored_games"))
        if rate is None or restored is None:
            continue
        checked += 1
        if abs(rate * lost - restored) > IDENTITY_TOLERANCE * max(1.0, lost):
            raise AnalysisError(
                "recovery_rate x lost_games != restored_games on "
                f"{row.get('config_id')}/{row.get('method')}/{row.get('seed')}: "
                f"{rate} x {lost} vs {restored}"
            )
    return checked


def _cell_frame(raw: pd.DataFrame, cell: str) -> pd.DataFrame:
    return raw[raw["config_id"] == cell]


def build_reliability(
    raw_final: pd.DataFrame,
    failures: pd.DataFrame,
    plan: Plan,
    *,
    cancel_probs: Optional[Mapping[str, float]] = None,
    seed_block_rule: str = SEED_BLOCK_RULE,
) -> pd.DataFrame:
    """One reliability row per Cell and method, every planned Cell and method kept (R12.5, R12.6).

    The denominator is the number of planned seeds (200 for the study), a missing Replication counts
    against the gate and nothing is imputed (R12.2).
    """
    fail = excluded_failures(failures)
    parts: list[pd.DataFrame] = []
    for cell in plan.cells:
        methods = plan.methods(cell)
        rel = build_recovery_reliability(
            _cell_frame(raw_final, cell),
            planned_seeds=plan.planned_seeds,
            config_ids=[cell],
            methods=methods,
            failures=fail,
        )
        detail = rel.attrs.get("detail")
        rel = rel.copy()
        n_lost, n_fail, n_to = [], [], []
        for method in rel["method"]:
            d = detail[(detail["config_id"] == cell) & (detail["method"] == method)]
            lost = pd.to_numeric(d["lost_games"], errors="coerce")
            n_lost.append(int(((lost > 0) & d["raw_present"].astype(bool)).sum()))
            n_fail.append(int(d["n_failures_method"].iloc[0]) if len(d) else 0)
            n_to.append(int(d["n_timeouts_method"].iloc[0]) if len(d) else 0)
        rel.attrs = {}
        rel["seed_block_rule"] = seed_block_rule
        rel["n_lost_game_seeds"] = n_lost
        rel["share_with_lost_game"] = [n / plan.n_planned for n in n_lost]
        rel["n_failure_rows"] = n_fail
        rel["n_timeout_rows"] = n_to
        parts.append(rel)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if cancel_probs:
        out["cancel_prob"] = [cancel_probs.get(c, v) for c, v in zip(out["config_id"], out["cancel_prob"])]
    return out


def reliability_lookup(reliability: pd.DataFrame) -> dict[tuple[str, str], Mapping[str, Any]]:
    """``(config_id, method) -> row`` for the family gates."""
    return {(str(r["config_id"]), str(r["method"])): r for r in reliability.to_dict(orient="records")}


def _sum_metric(frame: pd.DataFrame, metric: str) -> tuple[float, int]:
    """Sum of finite values of ``metric``, skipping rows flagged ``<metric>_undefined``."""
    flag = f"{metric}_undefined"
    total, n = 0.0, 0
    for row in frame.to_dict(orient="records"):
        if flag in row and _truth(row.get(flag)):
            continue
        value = _num(row.get(metric))
        if value is None:
            continue
        total += value
        n += 1
    return total, n


def build_summary(
    raw_final: pd.DataFrame,
    failures: pd.DataFrame,
    plan: Plan,
    reliability: pd.DataFrame,
    *,
    cancel_probs: Optional[Mapping[str, float]] = None,
    source_csv: str = "",
) -> pd.DataFrame:
    """One summary row per Cell and method (R10.3, R10.4, R10.5, R8.12, R11.12)."""
    assert_recovery_identity(raw_final)
    fail = excluded_failures(failures)
    parts: list[pd.DataFrame] = []
    for cell in plan.cells:
        sub = _cell_frame(raw_final, cell)
        rel = reliability[reliability["config_id"] == cell]
        summary = build_recovery_summary(
            sub,
            planned_seeds=plan.planned_seeds,
            config_ids=[cell],
            methods=plan.methods(cell),
            failures=fail,
            reliability=rel,
            source_csv=source_csv,
        ).copy()
        summary.attrs = {}
        churn_sum, churn_per, rt_mean, rt_max, f0_mean = [], [], [], [], []
        for method in summary["method"]:
            rows = sub[sub["method"] == method]
            total_churn, _ = _sum_metric(rows, "churn_total")
            restored = float(summary.loc[summary["method"] == method, "total_restored_games"].iloc[0])
            churn_sum.append(total_churn)
            churn_per.append(total_churn / restored if restored > 0 else float("nan"))
            rt = pd.to_numeric(rows["runtime_s"], errors="coerce").dropna() if "runtime_s" in rows else pd.Series(dtype=float)
            rt_mean.append(float(rt.mean()) if len(rt) else float("nan"))
            rt_max.append(float(rt.max()) if len(rt) else float("nan"))
            f0 = (
                pd.to_numeric(rows["formation_rate_t0"], errors="coerce").dropna()
                if "formation_rate_t0" in rows
                else pd.Series(dtype=float)
            )
            f0_mean.append(float(f0.mean()) if len(f0) else float("nan"))
        summary["churn_total_sum"] = churn_sum
        summary["churn_per_restored_game"] = churn_per
        summary["churn_per_restored_game_undefined_reason"] = [
            "" if not math.isnan(v) else "no_restored_games" for v in churn_per
        ]
        summary["runtime_s_mean"] = rt_mean
        summary["runtime_s_max"] = rt_max
        summary["formation_rate_t0_mean"] = f0_mean
        summary["method_order_rank"] = _order_ranks(summary)
        parts.append(summary)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if cancel_probs:
        out["cancel_prob"] = [cancel_probs.get(c, v) for c, v in zip(out["config_id"], out["cancel_prob"])]
    return out


def _order_key(method: str, mean: float) -> tuple[int, float, str]:
    """Sort key: higher Mean_Per_Seed_Recovery first, undefined last, ties by method id (Property 20)."""
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return (1, 0.0, method)
    return (0, -float(mean), method)


def _order_ranks(summary: pd.DataFrame) -> list[int]:
    keys = [_order_key(str(m), v) for m, v in zip(summary["method"], summary["mean_per_seed_recovery"])]
    order = sorted(range(len(keys)), key=lambda i: keys[i])
    ranks = [0] * len(keys)
    for rank, i in enumerate(order, start=1):
        ranks[i] = rank
    return ranks


def build_method_order(summary: pd.DataFrame, plan: Plan) -> pd.DataFrame:
    """Per Cell, the method order by Mean_Per_Seed_Recovery and whether it differs from the Baseline_Cell.

    Descriptive (item 1.1, R11.12). For a Gamma_Cell the Baseline_Cell order is restricted to the
    methods of that Cell. Ties break by method id. A method with an undefined mean is last.
    """
    def order_for(cell: str) -> list[str]:
        rows = summary[summary["config_id"] == cell]
        ranked = sorted(
            zip(rows["method"].astype(str), rows["mean_per_seed_recovery"]),
            key=lambda mv: _order_key(mv[0], mv[1]),
        )
        return [m for m, _ in ranked]

    base_order = order_for(plan.baseline) if (summary["config_id"] == plan.baseline).any() else []
    records = []
    for cell in plan.cells:
        order = order_for(cell)
        base_restricted = [m for m in base_order if m in order]
        records.append(
            {
                "config_id": cell,
                "order": " > ".join(order),
                "baseline_order": " > ".join(base_restricted),
                "differs_from_baseline": bool(order != base_restricted) if base_restricted else "",
                "n_methods": len(order),
                "tie_break": "method id",
                "evidence_label": "descriptive",
            }
        )
    return pd.DataFrame.from_records(records)
