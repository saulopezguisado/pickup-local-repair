"""Reading rules of Requirement 21, applied as written (design P6, decision D12, interpretation F12).

The rule text is defined once here as ``READING_RULES``; S10_Amendment_V1 copies it before the smoke run
and no file changes it after any result is seen (R21.1). Every label is a pure function of its inputs:

* repair (R21.2 to R21.4): ``holds``, ``does not hold``, ``not assessable``;
* disruption (R21.6): ``holds``, ``undefined``, ``does not hold``;
* runtime (R21.7): ``holds``, ``does not hold``;
* ranking (R21.8): ``ranking changed``, ``ranking not changed``, ``not determined``.

``build_reading_rules`` writes one row per Cell, rule and pair (R21.9). A Gamma_Cell has no B1 to B4, no
LQ-Greedy and no Rolling, so its repair, disruption and runtime rows say ``not applicable (Gamma_Cell)``;
its ranking row (LR against SG) uses the rule as written. When an interval is undefined the row keeps the
reason (F12) and the label follows the table: a rule that needs the interval does not hold.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from evaluation.s10 import constants as C
from evaluation.s10.analysis.baseline_change import _diff_row, metric_series
from evaluation.s10.analysis.common import AnalysisError, Plan
from evaluation.s9.analyze_static import default_stats_config
from evaluation.stats import StatsConfig

__all__ = [
    "READING_RULES",
    "V4_LR_P030",
    "V4_LR_P030_SOURCE",
    "REPAIR_BASELINES",
    "DISRUPTION_COMPETITORS",
    "RUNTIME_COMPETITORS",
    "RULE_NAMES",
    "RULES_COLUMNS",
    "NOT_APPLICABLE_GAMMA",
    "NOT_PLANNED",
    "RepairInput",
    "repair_label",
    "disruption_label",
    "runtime_label",
    "ranking_label",
    "churn_per_restored_game",
    "build_reading_rules",
]

#: Holm-adjusted p-value limit of R21.2.
ALPHA = 0.05

REPAIR_BASELINES: tuple[str, ...] = (C.METHOD_B1, C.METHOD_B2, C.METHOD_B3, C.METHOD_B4)
DISRUPTION_COMPETITORS: tuple[str, ...] = (C.METHOD_LQ, C.METHOD_SG, C.METHOD_ROLLING)
RUNTIME_COMPETITORS: tuple[str, ...] = (C.METHOD_LQ, C.METHOD_ROLLING)
RULE_NAMES: tuple[str, ...] = ("repair", "disruption", "runtime", "ranking")
NOT_APPLICABLE_GAMMA = "not applicable (Gamma_Cell)"
#: Label when a reduced test plan does not plan a method the rule needs. The study plan never produces it.
NOT_PLANNED = "not applicable (method not planned)"

#: LR at p = 0.30 in v4, for the descriptive comparison of R21.10 (seeds 1500 to 1699; S10 seeds differ; never tested).
#: Source: the v4 paper's Tables 9 and 11 (read once on 2026-12-10, recorded in decision_log.md). A test recomputes
#: them from the frozen v4 result files; no gate test reads docs/.
V4_LR_P030: dict[str, float] = {
    "mean_per_seed_recovery": 0.477,
    "churn_per_restored_game": 0.55,
    "mean_runtime_s": 0.053,
}
V4_LR_P030_SOURCE = (
    "the v4 paper (PitchUp_Research_Paper_v4.md, paper_v4 folder) Tables 9 and 11; frozen files "
    "evaluation/results_v4/runs/s9c-20261207T082806Z-recovery/recovery/s9r_recovery_summary.csv and s9r_recovery_raw.csv"
)

#: The single source of the reading-rule text (S10_Amendment_V1 ``reading_rules``).
READING_RULES: dict[str, str] = {
    "scope": (
        "Reading rules of Requirement 21. They are exploratory (R21.11). They are fixed before the smoke "
        "run and no S10 file changes them after any smoke, pilot or final result is seen (R21.1). LR is "
        "S9-Recovery-Main. Rules 21.2 to 21.7 apply in a Cell that is not a Gamma_Cell."
    ),
    "repair": (
        "holds: for each of B1, B2, B3 and B4 the mean paired difference LR minus that baseline in "
        "recovery_rate is positive, its Holm-adjusted p-value within the Cell_Family is below 0.05, and the "
        "comparison is a Reliable_Comparison (both methods have at least 168 Defined_Seeds out of 200). "
        "does not hold: all four comparisons are Reliable_Comparisons and at least one fails a condition "
        "above. not assessable: at least one of the four is not a Reliable_Comparison; the four differences "
        "and p-values are still reported with Evidence_Label descriptive (R21.2 to R21.4). On Extension_Seeds "
        "the same rule is reported separately, labelled exploratory, with 168 Defined_Seeds out of the "
        "Cell's planned Final_Run_Seeds (R21.5)."
    ),
    "disruption": (
        "For LR against each of LQ-Greedy, SG and Rolling: holds when LR's churn per Restored_Game is lower "
        "than the competitor's and the 95 percent BCa interval of the mean paired difference in churn_total "
        "(LR minus competitor) over all shared Final_Seeds lies wholly below 0; undefined when either churn "
        "per Restored_Game is undefined; does not hold otherwise (R21.6). An interval that cannot be "
        "computed (fewer than 10 paired seeds) is shown with its reason and the rule does not hold."
    ),
    "runtime": (
        "For LR against each of LQ-Greedy and Rolling: holds when the 95 percent BCa interval of the mean "
        "paired difference in runtime_s (LR minus competitor) over all shared Final_Seeds with a Raw_Row for "
        "both lies wholly below 0; does not hold otherwise. The maximum runtime_s of each method is reported "
        "beside it (R21.7)."
    ),
    "ranking": (
        "For each pair (LR, X) of the Cell_Family: ranking changed when the 95 percent BCa intervals of the "
        "mean paired recovery_rate difference in the Cell and in the Baseline_Cell both exclude 0 with "
        "opposite signs; ranking not changed when both exclude 0 with the same sign; not determined "
        "otherwise (R21.8)."
    ),
}

RULES_COLUMNS: tuple[str, ...] = (
    "config_id",
    "rule",
    "pair",
    "rule_level",
    "label",
    "analysis",
    "mean_diff",
    "ci_low",
    "ci_high",
    "p_holm",
    "p_uncorrected",
    "p_correction",
    "reliable_comparison",
    "pair_condition_met",
    "n_paired",
    "baseline_mean_diff",
    "baseline_ci_low",
    "baseline_ci_high",
    "lr_churn_per_restored_game",
    "comparator_churn_per_restored_game",
    "lr_runtime_s_mean",
    "comparator_runtime_s_mean",
    "lr_runtime_s_max",
    "comparator_runtime_s_max",
    "interval_undefined_reason",
    "inputs",
    "evidence_label",
)


# ---------------------------------------------------------------------------------------
# The decision tables, as pure functions
# ---------------------------------------------------------------------------------------
def _finite(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


@dataclass(frozen=True)
class RepairInput:
    """One of the four comparisons of R21.2."""

    mean_diff: Optional[float]
    p_holm: Optional[float]
    reliable: bool


def _repair_condition(item: RepairInput) -> bool:
    diff = _finite(item.mean_diff)
    p = _finite(item.p_holm)
    return diff is not None and diff > 0 and p is not None and p < ALPHA


def repair_label(items: Sequence[RepairInput]) -> str:
    """R21.2 to R21.4. ``items`` are the four comparisons LR minus B1, B2, B3, B4."""
    if len(items) != len(REPAIR_BASELINES):
        raise AnalysisError(f"the repair rule needs {len(REPAIR_BASELINES)} comparisons, got {len(items)}")
    if not all(bool(i.reliable) for i in items):
        return "not assessable"
    return "holds" if all(_repair_condition(i) for i in items) else "does not hold"


def disruption_label(
    lr_churn_per_restored: Optional[float],
    other_churn_per_restored: Optional[float],
    ci_high: Optional[float],
) -> str:
    """R21.6. ``ci_high`` is the upper end of the BCa interval of LR minus competitor in churn_total."""
    lr, other = _finite(lr_churn_per_restored), _finite(other_churn_per_restored)
    if lr is None or other is None:
        return "undefined"
    high = _finite(ci_high)
    if high is not None and lr < other and high < 0:
        return "holds"
    return "does not hold"


def runtime_label(ci_high: Optional[float]) -> str:
    """R21.7. ``ci_high`` is the upper end of the BCa interval of LR minus competitor in runtime_s."""
    high = _finite(ci_high)
    return "holds" if high is not None and high < 0 else "does not hold"


def _sign_excluding_zero(low: Optional[float], high: Optional[float]) -> int:
    lo, hi = _finite(low), _finite(high)
    if lo is None or hi is None:
        return 0
    if lo > 0:
        return 1
    if hi < 0:
        return -1
    return 0


def ranking_label(
    cell_low: Optional[float],
    cell_high: Optional[float],
    base_low: Optional[float],
    base_high: Optional[float],
) -> str:
    """R21.8 on the BCa intervals of the mean paired recovery_rate difference (LR minus X)."""
    a = _sign_excluding_zero(cell_low, cell_high)
    b = _sign_excluding_zero(base_low, base_high)
    if a == 0 or b == 0:
        return "not determined"
    return "ranking changed" if a != b else "ranking not changed"


# ---------------------------------------------------------------------------------------
# Inputs from the tables
# ---------------------------------------------------------------------------------------
def churn_per_restored_game(raw: pd.DataFrame, cell: str, method: str) -> Optional[float]:
    """Total ``churn_total`` over total ``restored_games`` of a method in a Cell; None at 0 restored (R10.4)."""
    rows = raw[(raw["config_id"] == cell) & (raw["method"] == method)]
    churn = 0.0
    restored = 0.0
    for rec in rows.to_dict(orient="records"):
        undefined = str(rec.get("churn_total_undefined", "")).strip().lower() in {"true", "1", "yes"}
        c = _finite(rec.get("churn_total"))
        if c is not None and not undefined:
            churn += c
        r = _finite(rec.get("restored_games"))
        if r is not None:
            restored += r
    return churn / restored if restored > 0 else None


def _runtime_stats(raw: pd.DataFrame, cell: str, method: str) -> tuple[Optional[float], Optional[float]]:
    rows = raw[(raw["config_id"] == cell) & (raw["method"] == method)]
    if rows.empty or "runtime_s" not in rows:
        return None, None
    values = pd.to_numeric(rows["runtime_s"], errors="coerce").dropna()
    if values.empty:
        return None, None
    return float(values.mean()), float(values.max())


def _family_lookup(family_stats: pd.DataFrame) -> dict[tuple[str, str], Mapping[str, Any]]:
    out: dict[tuple[str, str], Mapping[str, Any]] = {}
    for rec in family_stats.to_dict(orient="records"):
        pair = str(rec["raw_method_pair"])
        other = pair.split(" vs ", 1)[1] if " vs " in pair else pair
        out[(str(rec["config_id"]), other)] = rec
    return out


def _need(lookup: Mapping[tuple[str, str], Mapping[str, Any]], cell: str, method: str) -> Mapping[str, Any]:
    try:
        return lookup[(cell, method)]
    except KeyError as exc:
        raise AnalysisError(f"the Cell_Family of {cell} has no comparison LR vs {method}; no pair may be missing (R21.9)") from exc


def _fmt(value: Optional[float]) -> str:
    v = _finite(value)
    return "" if v is None else f"{v:.6g}"


def _row(**kwargs: Any) -> dict[str, Any]:
    row: dict[str, Any] = {c: None for c in RULES_COLUMNS}
    row.update(kwargs)
    return row


def _label_evidence(label: str) -> str:
    return "descriptive" if label == "not assessable" else "exploratory"


def build_reading_rules(
    raw: pd.DataFrame,
    family_stats: pd.DataFrame,
    plan: Plan,
    stats_cfg: Optional[StatsConfig] = None,
    *,
    analysis: str = "final_200",
    rules: Sequence[str] = RULE_NAMES,
    baseline_family: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """``s10_reading_rules.csv``: one row per Cell, rule and pair, none omitted (R21.9).

    ``raw`` holds the Raw_Rows of the analysis seeds (Final_Seeds, or all Final_Run_Seeds of an extended
    analysis). ``family_stats`` is the Cell_Family table of the same analysis. ``baseline_family`` supplies the
    Baseline_Cell comparisons of the ranking rule when the Baseline_Cell is not in ``family_stats``.
    """
    unknown = sorted(set(rules) - set(RULE_NAMES))
    if unknown:
        raise AnalysisError(f"unknown reading rules {unknown}")
    cfg = stats_cfg if stats_cfg is not None else default_stats_config()
    lookup = _family_lookup(family_stats)
    base_lookup = _family_lookup(baseline_family) if baseline_family is not None else lookup
    records: list[dict[str, Any]] = []
    lr = plan.lr

    for cell in plan.cells:
        gamma = cell in C.GAMMA_CELLS
        methods = plan.methods(cell)

        if "repair" in rules:
            if gamma:
                records.append(_row(config_id=cell, rule="repair", pair="", rule_level="cell",
                                    label=NOT_APPLICABLE_GAMMA, analysis=analysis, evidence_label="descriptive"))
            elif not all(b in methods for b in REPAIR_BASELINES):
                # Only a reduced test plan lacks B1 to B4; the study plan always has them.
                records.append(_row(config_id=cell, rule="repair", pair="", rule_level="cell",
                                    label=NOT_PLANNED, analysis=analysis, evidence_label="descriptive"))
            else:
                items, recs = [], []
                for b in REPAIR_BASELINES:
                    rec = _need(lookup, cell, b)
                    recs.append((b, rec))
                    items.append(RepairInput(_finite(rec.get("mean_diff")), _finite(rec.get("p_holm")),
                                             bool(rec.get("reliable_comparison"))))
                label = repair_label(items)
                for (b, rec), item in zip(recs, items):
                    records.append(_row(
                        config_id=cell, rule="repair", pair=f"{lr} vs {b}", rule_level="cell", label=label,
                        analysis=analysis, mean_diff=item.mean_diff, ci_low=_finite(rec.get("ci_low")),
                        ci_high=_finite(rec.get("ci_high")), p_holm=item.p_holm,
                        p_uncorrected=_finite(rec.get("p_uncorrected")), p_correction="holm_within_cell_family",
                        reliable_comparison=item.reliable, pair_condition_met=_repair_condition(item),
                        n_paired=rec.get("paired_defined_seeds", rec.get("n")),
                        interval_undefined_reason=rec.get("mean_ci_undefined_reason") or "",
                        inputs=(f"mean_diff={_fmt(item.mean_diff)}; p_holm={_fmt(item.p_holm)}; "
                                f"reliable={item.reliable}"),
                        evidence_label=_label_evidence(label)))

        for rule, competitors, metric in (
            ("disruption", DISRUPTION_COMPETITORS, "churn_total"),
            ("runtime", RUNTIME_COMPETITORS, "runtime_s"),
        ):
            if rule not in rules:
                continue
            if gamma:
                records.append(_row(config_id=cell, rule=rule, pair="", rule_level="pair",
                                    label=NOT_APPLICABLE_GAMMA, analysis=analysis, evidence_label="descriptive"))
                continue
            for x in competitors:
                if x not in methods:
                    records.append(_row(config_id=cell, rule=rule, pair=f"{lr} vs {x}", rule_level="pair",
                                        label=NOT_PLANNED, analysis=analysis, evidence_label="descriptive"))
                    continue
                diff = _diff_row(
                    cell, x, metric, "reading_rule",
                    metric_series(raw, cell, lr, metric), metric_series(raw, cell, x, metric),
                    int(((raw["config_id"] == cell) & (raw["method"] == lr)).sum()),
                    int(((raw["config_id"] == cell) & (raw["method"] == x)).sum()),
                    plan.n_planned, cfg,
                )
                lr_rt = _runtime_stats(raw, cell, lr)
                x_rt = _runtime_stats(raw, cell, x)
                lr_ch = churn_per_restored_game(raw, cell, lr)
                x_ch = churn_per_restored_game(raw, cell, x)
                if rule == "disruption":
                    label = disruption_label(lr_ch, x_ch, diff["ci_high"])
                    met = (_finite(lr_ch) is not None and _finite(x_ch) is not None
                           and lr_ch < x_ch and _finite(diff["ci_high"]) is not None and diff["ci_high"] < 0)
                else:
                    label = runtime_label(diff["ci_high"])
                    met = label == "holds"
                reason = diff["ci_undefined_reason"] or ""
                records.append(_row(
                    config_id=cell, rule=rule, pair=f"{lr} vs {x}", rule_level="pair", label=label,
                    analysis=analysis, mean_diff=diff["mean_diff"], ci_low=diff["ci_low"], ci_high=diff["ci_high"],
                    p_uncorrected=diff["p_uncorrected"], p_correction="uncorrected", pair_condition_met=bool(met),
                    n_paired=diff["n_paired"], lr_churn_per_restored_game=lr_ch,
                    comparator_churn_per_restored_game=x_ch, lr_runtime_s_mean=lr_rt[0],
                    comparator_runtime_s_mean=x_rt[0], lr_runtime_s_max=lr_rt[1], comparator_runtime_s_max=x_rt[1],
                    interval_undefined_reason=reason,
                    inputs=(f"metric={metric}; mean_diff={_fmt(diff['mean_diff'])}; "
                            f"ci=[{_fmt(diff['ci_low'])}, {_fmt(diff['ci_high'])}]"
                            + (f"; churn_per_restored LR={_fmt(lr_ch)} other={_fmt(x_ch)}" if rule == "disruption" else "")),
                    evidence_label="exploratory"))

        if "ranking" in rules:
            for x in methods:
                if x == lr:
                    continue
                rec = _need(lookup, cell, x)
                base = _need(base_lookup, plan.baseline, x)
                label = ranking_label(rec.get("ci_low"), rec.get("ci_high"), base.get("ci_low"), base.get("ci_high"))
                reason = "; ".join(
                    r for r in (
                        f"{cell}: {rec.get('mean_ci_undefined_reason')}" if rec.get("mean_ci_undefined_reason") else "",
                        f"{plan.baseline}: {base.get('mean_ci_undefined_reason')}" if base.get("mean_ci_undefined_reason") else "",
                    ) if r
                )
                records.append(_row(
                    config_id=cell, rule="ranking", pair=f"{lr} vs {x}", rule_level="pair", label=label,
                    analysis=analysis, mean_diff=_finite(rec.get("mean_diff")), ci_low=_finite(rec.get("ci_low")),
                    ci_high=_finite(rec.get("ci_high")), n_paired=rec.get("paired_defined_seeds", rec.get("n")),
                    baseline_mean_diff=_finite(base.get("mean_diff")), baseline_ci_low=_finite(base.get("ci_low")),
                    baseline_ci_high=_finite(base.get("ci_high")), interval_undefined_reason=reason,
                    pair_condition_met=label == "ranking changed",
                    inputs=(f"cell ci=[{_fmt(rec.get('ci_low'))}, {_fmt(rec.get('ci_high'))}]; "
                            f"baseline ci=[{_fmt(base.get('ci_low'))}, {_fmt(base.get('ci_high'))}]"),
                    evidence_label="exploratory"))
    return pd.DataFrame.from_records(records, columns=list(RULES_COLUMNS))
