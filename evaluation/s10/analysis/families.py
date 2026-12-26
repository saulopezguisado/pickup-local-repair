"""Cell_Families, Holm within each Cell and the independent Holm audit (R11.1 to R11.7, R12.1, R12.9, R2.12).

Each pair goes through the S9 helper ``_recovery_compare_pair`` (Paired_Defined_Seeds from
``recovery_defined_frame``, the frozen ``compare_unadjusted`` with ``stats.toml``), then
``evaluation.stats.holm`` once per Cell, then ``_recovery_stats_row`` and ``independent_holm_check``
with tolerance 1e-15. The Holm family is the Cell's own pairs only, never pairs across Cells (R11.4).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from evaluation.s10.analysis.common import AnalysisError, Plan
from evaluation.s9.analyze_recovery import _recovery_compare_pair, _recovery_stats_row
from evaluation.s9.analyze_static import PairSpec, default_stats_config, independent_holm_check
from evaluation.stats import StatsConfig, holm

__all__ = [
    "HOLM_CHECK_COLUMNS",
    "HolmCheckFailed",
    "FAMILY_EXTRA_COLUMNS",
    "build_all_families",
    "build_cell_family",
    "cell_family_specs",
    "family_id_for_cell",
]

#: Holm audit columns (the S9 recovery columns) plus the S10 count columns.
HOLM_CHECK_COLUMNS: tuple[str, ...] = (
    "family_id",
    "config_id",
    "method_pair",
    "p_uncorrected",
    "p_holm_statsmodels",
    "p_holm_manual",
    "abs_difference",
    "tolerance",
    "check_passed",
    "n_paired",
    "defined_seeds_main",
    "defined_seeds_comparator",
    "gate_main",
    "gate_comparator",
)

FAMILY_EXTRA_COLUMNS: tuple[str, ...] = (
    "planned_tests",
    "tested_pairs",
    "n_planned",
    "n_raw_main",
    "n_raw_comparator",
    "paired_defined_seeds",
    "paired_seed_list_sha256",
    "reliable_comparison",
    "evidence_label",
    "analysis",
    "p_correction",
)

HOLM_TOLERANCE = 1e-15


class HolmCheckFailed(AnalysisError):
    """The independent Holm recomputation differs from the production value by more than 10^-15 (R11.7)."""


@dataclass(frozen=True)
class _Gate:
    """What ``_recovery_stats_row`` reads from a reliability gate."""

    n_defined: int
    gate_passed: bool


def family_id_for_cell(cell: str) -> str:
    return f"S10_FAMILY_{cell}"


def cell_family_specs(cell: str, plan: Plan, *, family_id: Optional[str] = None, role: str = "s10_cell_family") -> tuple[PairSpec, ...]:
    """LR minus each other method of the Cell on ``recovery_rate``.

    Seven pairs in a Cell with eight methods, one pair (LR vs SG) in a Gamma_Cell (R11.1, R11.2).
    """
    methods = plan.methods(cell)
    if plan.lr not in methods:
        raise AnalysisError(f"{cell}: the Cell has no {plan.lr}; no Cell_Family can be built")
    fid = family_id or family_id_for_cell(cell)
    return tuple(
        PairSpec(
            config_id=cell,
            method_a=plan.lr,
            method_b=m,
            metric="recovery_rate",
            family_id=fid,
            comparison_role=role,
        )
        for m in methods
        if m != plan.lr
    )


def _resolved_id(df: pd.DataFrame, cell: str, method: str) -> str:
    """Single non-blank ``resolved_method_id`` of a method in a Cell, else the method id."""
    if "resolved_method_id" not in df.columns:
        return method
    sub = df[(df["config_id"] == cell) & (df["method"] == method)]
    values: list[str] = []
    for v in sub["resolved_method_id"].tolist():
        if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "":
            continue
        if str(v) not in values:
            values.append(str(v))
    if len(values) > 1:
        raise AnalysisError(f"{cell}/{method}: more than one resolved_method_id {values}")
    return values[0] if values else method


def _gate(reliability: pd.DataFrame, cell: str, method: str) -> tuple[_Gate, Mapping[str, Any]]:
    sub = reliability[(reliability["config_id"] == cell) & (reliability["method"] == method)]
    if len(sub) != 1:
        raise AnalysisError(f"reliability has {len(sub)} rows for {cell}/{method}")
    row = sub.iloc[0].to_dict()
    passed = row["gate_passed"]
    passed = passed if isinstance(passed, bool) else str(passed).strip().lower() in {"true", "1"}
    return _Gate(int(row["n_defined"]), bool(passed)), row


def build_cell_family(
    df: pd.DataFrame,
    specs: Sequence[PairSpec],
    reliability: pd.DataFrame,
    stats_cfg: StatsConfig,
    *,
    analysis: str = "final_200",
    evidence_label: str = "exploratory",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Statistics rows and Holm-audit rows of one family (one Cell).

    ``df`` holds the raw rows of the analysis seed set only (extension rows already removed for the
    168-of-200 analysis). ``reliability`` gives each method's Defined_Seeds and gate for that same seed
    set. Returns ``(stats_rows, holm_rows)``; raises ``HolmCheckFailed`` when the audit differs.
    """
    if not specs:
        return [], []
    cells = {s.config_id for s in specs}
    if len(cells) != 1:
        raise AnalysisError("a Cell_Family holds pairs of exactly one Cell (R11.4)")
    families = {s.family_id for s in specs}
    if len(families) != 1:
        raise AnalysisError("one Holm family per call")
    cell = specs[0].config_id

    matrices, raw_pairs = [], []
    for spec in specs:
        matrix, pair = _recovery_compare_pair(df, spec, stats_cfg)
        matrices.append(matrix)
        raw_pairs.append(pair)
    corrected = holm(raw_pairs)

    rows: list[dict[str, Any]] = []
    for spec, matrix, pair in zip(specs, matrices, corrected):
        gate_a, rel_a = _gate(reliability, cell, spec.method_a)
        gate_b, rel_b = _gate(reliability, cell, spec.method_b)
        row = _recovery_stats_row(
            spec,
            matrix,
            pair,
            resolved_a=_resolved_id(df, cell, spec.method_a),
            resolved_b=_resolved_id(df, cell, spec.method_b),
            gate_a=gate_a,
            gate_b=gate_b,
            stats_cfg=stats_cfg,
        )
        reliable = bool(gate_a.gate_passed and gate_b.gate_passed)
        row.update(
            {
                "planned_tests": len(specs),
                "tested_pairs": sum(1 for p in corrected if p.status == "tested"),
                "n_planned": int(rel_a["n_planned"]),
                "n_raw_main": int(rel_a["n_raw"]),
                "n_raw_comparator": int(rel_b["n_raw"]),
                "paired_defined_seeds": int(matrix.n),
                "paired_seed_list_sha256": matrix.paired_seed_set_hash,
                "reliable_comparison": reliable,
                "evidence_label": "exploratory, reliable comparison" if reliable else evidence_label,
                "analysis": analysis,
                "p_correction": "holm_within_cell_family",
            }
        )
        rows.append(row)

    raw_p = [p.p_uncorrected if p.status == "tested" else None for p in corrected]
    production = [p.p_holm if p.status == "tested" else None for p in corrected]
    manual, differences, passed = independent_holm_check(raw_p, production, tolerance=HOLM_TOLERANCE)
    holm_rows = []
    for i, (spec, matrix, row) in enumerate(zip(specs, matrices, rows)):
        holm_rows.append(
            {
                "family_id": spec.family_id,
                "config_id": cell,
                "method_pair": spec.raw_method_pair,
                "p_uncorrected": raw_p[i],
                "p_holm_statsmodels": production[i],
                "p_holm_manual": manual[i],
                "abs_difference": differences[i],
                "tolerance": HOLM_TOLERANCE,
                "check_passed": bool(passed),
                "n_paired": int(matrix.n),
                "defined_seeds_main": row["defined_seeds_main"],
                "defined_seeds_comparator": row["defined_seeds_comparator"],
                "gate_main": row["gate_main"],
                "gate_comparator": row["gate_comparator"],
            }
        )
    if not passed:
        raise HolmCheckFailed(
            f"{cell}: independent Holm recomputation differs by more than {HOLM_TOLERANCE}: {differences}"
        )
    return rows, holm_rows


def build_all_families(
    raw_final: pd.DataFrame,
    reliability: pd.DataFrame,
    plan: Plan,
    stats_cfg: Optional[StatsConfig] = None,
    *,
    analysis: str = "final_200",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every Cell's family, Holm applied inside each Cell only. No Cell is omitted (R12.6)."""
    cfg = stats_cfg if stats_cfg is not None else default_stats_config()
    stats_rows: list[dict[str, Any]] = []
    holm_rows: list[dict[str, Any]] = []
    for cell in plan.cells:
        specs = cell_family_specs(cell, plan)
        s, h = build_cell_family(raw_final, specs, reliability, cfg, analysis=analysis)
        stats_rows.extend(s)
        holm_rows.extend(h)
    return pd.DataFrame.from_records(stats_rows), pd.DataFrame.from_records(holm_rows, columns=list(HOLM_CHECK_COLUMNS))
