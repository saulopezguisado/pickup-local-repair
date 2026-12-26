"""S9 recovery statistical families (task 7 family/statistics portion).

The reliability/summary/donor-audit portions of ``analyze_recovery.py`` are
implemented by task 14.  This module supplies the pre-registered recovery
comparisons and their paired statistics:

* primary (confirmatory) family at ``S9R_p030``:
  ``S9-Recovery-Main - B1/B2/B3/B4`` on the mean per-seed ``recovery_rate``;
  exactly four comparisons and one Holm family;
* exploratory family at ``S9R_p020`` with the same four comparison
  definitions, labelled ``S9_RECOVERY_EXPLORATORY`` and never confirmatory;
* secondary mechanism analyses for the V3_Proposed reference and the two
  repair controls, labelled ``S9_SECONDARY_DESCRIPTIVE``.

A recovery rate is defined only when ``lost_games > 0``; a zero-loss row is
undefined, never zero.  Pairing is performed on seeds where both methods
define the rate, with the same independent ascending-seed/NaN-filtered paired
matrix used by the static analysis.  Duplicate ``(config_id, method, seed)``
keys are rejected before any count or test.

The same frozen statistics settings as R9 are reused: six-decimal differences,
two-sided Wilcoxon with ``zero_method="wilcox"``, 9,999 BCa resamples, frozen
RNG seeds, and statsmodels Holm.  The independent manual step-down audit must
agree with statsmodels within ``1e-15``.  Adding baselines cannot change the
four-member primary family.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import DegenerateDataWarning

from evaluation.manifest import write_manifest
from evaluation.s9.analyze_static import (
    HOLM_TOLERANCE,
    AnalysisSchemaError,
    FamilyDefinitionError,
    PairSpec,
    PairedSeedMatrix,
    _as_bool,
    _bca_warning_guard,
    _compare_pair,
    _config_column,
    _finite_or_none,
    _insufficient_pair,
    _resolved_method_id,
    _stats_row,
    assert_unique_raw_keys,
    default_stats_config,
    independent_holm_check,
    paired_seed_matrix,
)
from evaluation.s9.config import RECOVERY_SEEDS
from evaluation.s9.schemas import (
    S9_DONOR_AUDIT_COLUMNS,
    S9_DONOR_EVENT_COLUMNS,
    S9_DONOR_SUMMARY_COLUMNS,
    S9_RECOVERY_EVENT_STREAM_COLUMNS,
    S9_RECOVERY_LOST_GAME_COLUMNS,
    S9_RECOVERY_MECHANISM_HOLM_CHECK_COLUMNS,
    S9_RECOVERY_MECHANISM_STATISTICS_COLUMNS,
    S9_RECOVERY_RUNTIME_HOLM_CHECK_COLUMNS,
    S9_RECOVERY_RUNTIME_STATISTICS_COLUMNS,
    S9_RECOVERY_MATCHED_PAIR_COLUMNS,
    S9_RECOVERY_PAIR_SUMMARY_COLUMNS,
    S9_RECOVERY_RELIABILITY_COLUMNS,
    S9_RECOVERY_STATISTICS_COLUMNS,
    S9_RECOVERY_SUMMARY_COLUMNS,
    assert_columns_equal,
)
from evaluation.s9.seed_guard import seed_set_hash
from evaluation.stats import PairResult, StatsConfig, compare_unadjusted, holm

__all__ = [
    "RECOVERY_PRIMARY_CONFIG_ID",
    "RECOVERY_EXPLORATORY_CONFIG_ID",
    "RECOVERY_COMPARATORS",
    "RECOVERY_PRIMARY_PAIRS",
    "RECOVERY_EXPLORATORY_PAIRS",
    "RECOVERY_SECONDARY_METHODS",
    "RECOVERY_METHOD_IDS",
    "RECOVERY_CONFIG_CANCEL_PROB",
    "RECOVERY_GATE_BY_PLANNED",
    "RECOVERY_TUNING_GATE_BY_PLANNED",
    "recovery_gate_min_required",
    "RECOVERY_HOLM_CHECK_COLUMNS",
    "S9_RECOVERY_HOLM_CHECK_COLUMNS",
    "RECOVERY_FAMILY_DEFINITIONS",
    "RECOVERY_UNDEFINED_REASONS",
    "D31_COMPARATOR",
    "RecoveryGate",
    "RecoveryFamilyResult",
    "RecoveryAnalysisResult",
    "RecoveryApplicability",
    "DonorReconciliation",
    "recovery_primary_pairs",
    "recovery_exploratory_pairs",
    "recovery_family_specs",
    "recovery_defined_frame",
    "recovery_defined_counts",
    "recovery_gate",
    "recovery_success_rule",
    "recovery_claim_supported",
    "recovery_undefined_reason",
    "classify_recovery_rows",
    "classify_recovery_reliability",
    "method_failure_counts",
    "build_recovery_reliability",
    "build_recovery_reliability_detail",
    "recovery_reliability_rows",
    "build_recovery_summary",
    "recovery_summary_rows",
    "build_lost_game_rows",
    "recovery_applicability",
    "recovery_claim_applicability",
    "annotate_recovery_applicability",
    "build_per_seed_matched_pairs",
    "summarize_matched_pairs",
    "build_matched_pair_outputs",
    "reconcile_donor_audit",
    "donor_audit_reconciliation",
    "build_donor_summary",
    "build_repair_backup_diagnostics",
    "verify_event_stream_hashes",
    "assert_event_stream_consistency",
    "assert_recovery_schema",
    "build_recovery_family",
    "build_recovery_primary_family",
    "build_primary_family",
    "build_recovery_exploratory_family",
    "build_exploratory_family",
    "build_recovery_secondary_stats",
    "analyze_recovery",
    "analyze_recovery_families",
    "run_recovery_analysis",
    "write_recovery_analysis",
    "write_recovery_family_outputs",
    "write_recovery_reliability_summary",
    "write_recovery_outputs",
    "build_recovery_outputs",
]

RECOVERY_PRIMARY_CONFIG_ID = "S9R_p030"
RECOVERY_EXPLORATORY_CONFIG_ID = "S9R_p020"
#: Active-config-id vocabulary.  The historical v1 ids keep their meaning; the
#: addendum's development (``S9R_COMP_*``) and final (``S9R_FINAL_*``) ids take
#: the same primary (p=0.30) / exploratory (p=0.20) roles.  Analysis takes the
#: active id from the run and addendum instead of assuming a constant.
RECOVERY_PRIMARY_CONFIG_IDS: tuple[str, ...] = (
    RECOVERY_PRIMARY_CONFIG_ID,
    "S9R_COMP_p030",
    "S9R_FINAL_p030",
)
RECOVERY_EXPLORATORY_CONFIG_IDS: tuple[str, ...] = (
    RECOVERY_EXPLORATORY_CONFIG_ID,
    "S9R_COMP_p020",
    "S9R_FINAL_p020",
)
#: Ids whose rows are development-only evidence (never a confirmatory claim).
RECOVERY_DEVELOPMENT_CONFIG_IDS: tuple[str, ...] = (
    "S9R_COMP_p020",
    "S9R_COMP_p030",
    "S9R_TUNE_p030",
)
#: Ids on which the confirmatory success rules (R11.15/R11.22/R11.25) may apply.
RECOVERY_CONFIRMATORY_CONFIG_IDS: tuple[str, ...] = (
    RECOVERY_PRIMARY_CONFIG_ID,
    "S9R_FINAL_p030",
)
RECOVERY_ACTIVE_CONFIG_IDS: tuple[str, ...] = (
    RECOVERY_PRIMARY_CONFIG_IDS + RECOVERY_EXPLORATORY_CONFIG_IDS
)
RECOVERY_COMPARATORS: tuple[str, ...] = ("B1", "B2", "B3", "B4")
RECOVERY_PRIMARY_PAIRS: tuple[tuple[str, str, str], ...] = tuple(
    (RECOVERY_PRIMARY_CONFIG_ID, "S9-Recovery-Main", comparator)
    for comparator in RECOVERY_COMPARATORS
)
RECOVERY_EXPLORATORY_PAIRS: tuple[tuple[str, str, str], ...] = tuple(
    (RECOVERY_EXPLORATORY_CONFIG_ID, "S9-Recovery-Main", comparator)
    for comparator in RECOVERY_COMPARATORS
)
RECOVERY_SECONDARY_METHODS: tuple[str, ...] = (
    "Proposed",
    "S9-Recovery-no_recovery",
    "S9-Recovery-no_arrival_repair",
)

#: Canonical recovery method order (design/config).  Callers may pass a
#: subset; a configured method that is absent from the raw frame still gets a
#: reliability row with ``n_raw=0``.
RECOVERY_METHOD_IDS: tuple[str, ...] = (
    "B1",
    "B2",
    "B3",
    "B4",
    "S9-Recovery-Main",
    "S9-Recovery-no_recovery",
    "S9-Recovery-no_arrival_repair",
    "Proposed",
    "S9-Recovery-NER",
    "S9-Recovery-GR",
    "S9-Recovery-BLR",
)

RECOVERY_CONFIG_CANCEL_PROB: dict[str, float] = {
    **{config_id: 0.20 for config_id in RECOVERY_EXPLORATORY_CONFIG_IDS},
    **{config_id: 0.30 for config_id in RECOVERY_PRIMARY_CONFIG_IDS},
    "S9R_TUNE_p030": 0.30,
}

#: D31's named B3-repair comparator is a static comparator.  Recovery's
#: matching baseline is B3; the diagnostic records both spellings so a
#: recovery output never silently relabels B3 as B3-repair.
D31_COMPARATOR = "B3-repair"

#: Undefined-rate reasons used by the independent D17 classification.
RECOVERY_UNDEFINED_REASONS: tuple[str, ...] = (
    "defined",
    "zero_lost_games",
    "missing_recovery_rate",
    "recovery_rate_undefined_flag",
    "missing_lost_games",
    "missing_replication",
    "failure",
    "timeout",
)

#: D17 planned-cell gate mapping.  S9's recovery cells use 200 planned seeds
#: and require at least 168 defined rates.  Unsupported sizes refuse.
RECOVERY_GATE_BY_PLANNED: dict[int, int] = {30: 25, 100: 84, 200: 168}
#: Rolling-tuning subset (S9R_TUNE_p030, seeds 1300-1309) has 10 planned
#: seeds.  The size-10 mapping applies to that config id only (the 5/6 and
#: ~0.84 ratios of the 30/100/200 mappings both round up to 9).  Every other
#: config id still refuses size 10.  The tuning eligibility rule of the
#: recovery addendum does not use this gate; it is reported for completeness.
RECOVERY_TUNING_CONFIG_ID = "S9R_TUNE_p030"
RECOVERY_TUNING_GATE_BY_PLANNED: dict[int, int] = {10: 9}


def recovery_gate_min_required(config_id: str, n_planned: int) -> int:
    """Return the D17 minimum defined-rate count for a planned cell size.

    Sizes 30, 100 and 200 apply to every config id; size 10 is allowed only
    for the rolling-tuning config id.  Anything else refuses.
    """

    if n_planned in RECOVERY_GATE_BY_PLANNED:
        return RECOVERY_GATE_BY_PLANNED[n_planned]
    if (
        config_id == RECOVERY_TUNING_CONFIG_ID
        and n_planned in RECOVERY_TUNING_GATE_BY_PLANNED
    ):
        return RECOVERY_TUNING_GATE_BY_PLANNED[n_planned]
    allowed = sorted(RECOVERY_GATE_BY_PLANNED)
    raise FamilyDefinitionError(
        f"unsupported planned recovery cell size {n_planned}; allowed={allowed}"
    )


RECOVERY_HOLM_CHECK_COLUMNS: tuple[str, ...] = (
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
S9_RECOVERY_HOLM_CHECK_COLUMNS = RECOVERY_HOLM_CHECK_COLUMNS

RECOVERY_FAMILY_DEFINITIONS: dict[str, str] = {
    "S9_RECOVERY_PRIMARY": (
        "S9-Recovery-Main - B1/B2/B3/B4 at S9R_p030, recovery_rate, "
        "paired on seeds where both define the rate"
    ),
    "S9_RECOVERY_EXPLORATORY": (
        "S9-Recovery-Main - B1/B2/B3/B4 at S9R_p020, recovery_rate, "
        "exploratory"
    ),
}


@dataclass(frozen=True)
class RecoveryGate:
    """Defined-count and D17 gate result for one method/cell."""

    config_id: str
    method: str
    n_planned: int
    n_defined: int
    min_required: int
    gate_rule: str
    gate_passed: bool
    defined_seed_list_hash: str
    n_raw: int = 0
    n_missing: int = 0
    n_failures: int = 0
    n_timeouts: int = 0
    undefined_reasons: Mapping[str, int] = field(default_factory=dict)
    evidence_status: str = ""


@dataclass
class RecoveryFamilyResult:
    """One recovery family's four comparisons and independent Holm audit."""

    family_id: str
    config_id: str
    comparison_role: str
    specs: tuple[PairSpec, ...]
    pair_results: tuple[PairResult, ...]
    matrices: tuple[PairedSeedMatrix, ...]
    stats: pd.DataFrame
    holm_check: pd.DataFrame
    gates: dict[str, RecoveryGate]
    stats_config: StatsConfig

    @property
    def primary(self) -> pd.DataFrame:
        return self.stats

    @property
    def primary_stats(self) -> pd.DataFrame:
        return self.stats

    @property
    def primary_holm_check(self) -> pd.DataFrame:
        return self.holm_check

    def __len__(self) -> int:
        return len(self.stats)


@dataclass(frozen=True)
class RecoveryApplicability:
    """Whether recovery outcomes may support a candidate/confirmatory claim.

    A low main-method reliability gate makes candidate recovery inapplicable,
    but it does not remove baseline summaries: ``baseline_summaries_available``
    remains true and the per-method reliability/summary rows are still built.
    """

    config_id: str
    main_id: str
    main_gate_passed: bool
    baseline_gates: Mapping[str, bool]
    candidate_recovery_applicable: bool
    confirmatory_claim_applicable: bool
    evidence_status: str
    reason: str
    baseline_summaries_available: bool = True

    @property
    def candidate_applicable(self) -> bool:
        return self.candidate_recovery_applicable

    @property
    def confirmatory_applicable(self) -> bool:
        return self.confirmatory_claim_applicable

    @property
    def low_reliability(self) -> bool:
        return not self.main_gate_passed


@dataclass
class DonorReconciliation:
    """Distinct-event/game/player donor audit reconciliation."""

    event_rows: pd.DataFrame
    detail_rows: pd.DataFrame
    event_game: pd.DataFrame
    event_player: pd.DataFrame
    checks: pd.DataFrame
    summary: pd.DataFrame
    issues: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def passed(self) -> bool:
        return self.ok

    def raise_for_issues(self) -> None:
        if self.issues:
            raise AnalysisSchemaError(
                "donor audit reconciliation failed: " + "; ".join(self.issues)
            )


@dataclass
class RecoveryAnalysisResult:
    """Primary, exploratory, and secondary recovery statistics."""

    primary: pd.DataFrame
    primary_holm_check: pd.DataFrame
    exploratory: pd.DataFrame
    exploratory_holm_check: pd.DataFrame
    secondary: pd.DataFrame
    primary_family: RecoveryFamilyResult
    exploratory_family: RecoveryFamilyResult
    stats_config: StatsConfig
    #: Addendum-bound competitor families (``None`` without an addendum).
    mechanism_family: "CompetitorFamilyResult | None" = None
    runtime_family: "CompetitorFamilyResult | None" = None
    solver_trace_check: pd.DataFrame | None = None

    @property
    def primary_stats(self) -> pd.DataFrame:
        return self.primary

    @property
    def exploratory_stats(self) -> pd.DataFrame:
        return self.exploratory

    @property
    def secondary_stats(self) -> pd.DataFrame:
        return self.secondary

    @property
    def claim_supported(self) -> bool:
        return recovery_success_rule(self.primary)


def recovery_primary_pairs(
    main_id: str = "S9-Recovery-Main",
) -> tuple[tuple[str, str, str], ...]:
    """Exactly four primary comparisons at p=0.30."""

    return tuple(
        (RECOVERY_PRIMARY_CONFIG_ID, main_id, comparator)
        for comparator in RECOVERY_COMPARATORS
    )


def recovery_exploratory_pairs(
    main_id: str = "S9-Recovery-Main",
) -> tuple[tuple[str, str, str], ...]:
    """The same four comparison definitions at p=0.20, exploratory only."""

    return tuple(
        (RECOVERY_EXPLORATORY_CONFIG_ID, main_id, comparator)
        for comparator in RECOVERY_COMPARATORS
    )


def recovery_family_specs(
    main_id: str = "S9-Recovery-Main",
    *,
    config_id: str = RECOVERY_PRIMARY_CONFIG_ID,
) -> tuple[PairSpec, ...]:
    """Build the four-member recovery family for one pre-registered cell."""

    if config_id in RECOVERY_PRIMARY_CONFIG_IDS:
        family_id = "S9_RECOVERY_PRIMARY"
        role = "primary"
        pairs = tuple(
            (config_id, main_id, comparator)
            for comparator in RECOVERY_COMPARATORS
        )
    elif config_id in RECOVERY_EXPLORATORY_CONFIG_IDS:
        family_id = "S9_RECOVERY_EXPLORATORY"
        role = "exploratory"
        pairs = tuple(
            (config_id, main_id, comparator)
            for comparator in RECOVERY_COMPARATORS
        )
    else:
        raise FamilyDefinitionError(
            "recovery families are only defined at the p=0.30/p=0.20 "
            f"recovery config ids {RECOVERY_ACTIVE_CONFIG_IDS}; got {config_id!r}"
        )
    return tuple(
        PairSpec(
            config_id=config_id,
            method_a=method_a,
            method_b=method_b,
            metric="recovery_rate",
            family_id=family_id,
            comparison_role=role,
        )
        for config_id, method_a, method_b in pairs
    )


# ---------------------------------------------------------------------------
# Defined recovery values and reliability gates
# ---------------------------------------------------------------------------
def recovery_defined_frame(
    df: pd.DataFrame,
    config_id: str,
    *,
    metric: str = "recovery_rate",
) -> pd.DataFrame:
    """Return a copy with ``__defined_value`` for defined recovery rows.

    ``lost_games > 0`` is the definition.  A row with ``lost_games == 0`` is
    undefined even if a numeric rate was accidentally written; a row with a
    missing rate is also undefined.  If ``lost_games`` is absent (a minimal
    fixture), the rate's own NaN/blank state is the definition.
    """

    config_col = _config_column(df)
    if metric not in df.columns:
        raise AnalysisSchemaError(f"recovery metric column {metric!r} is absent")
    sub = df[df[config_col] == config_id].copy()
    rate = pd.to_numeric(sub[metric], errors="coerce")
    if "lost_games" in sub.columns:
        lost = pd.to_numeric(sub["lost_games"], errors="coerce")
        rate = rate.where(lost > 0)
    sub["__defined_value"] = rate.to_numpy(dtype=float)
    return sub


def recovery_defined_counts(
    df: pd.DataFrame,
    config_id: str,
    methods: Sequence[str],
    *,
    metric: str = "recovery_rate",
) -> dict[str, tuple[int, ...]]:
    """Defined seed tuple per method (``lost_games>0`` and rate present)."""

    defined = recovery_defined_frame(df, config_id, metric=metric)
    result: dict[str, tuple[int, ...]] = {}
    for method in methods:
        sub = defined[defined["method"] == method]
        seeds = tuple(
            sorted(
                int(seed)
                for seed in sub.loc[
                    sub["__defined_value"].notna(), "seed"
                ].tolist()
            )
        )
        result[method] = seeds
    return result


def recovery_gate(
    df: pd.DataFrame,
    config_id: str,
    method: str,
    *,
    n_planned: int = 200,
    metric: str = "recovery_rate",
) -> RecoveryGate:
    """Compute the D17 planned-cell gate for one method from raw rows."""

    min_required = recovery_gate_min_required(config_id, n_planned)
    seeds = recovery_defined_counts(df, config_id, (method,), metric=metric)[
        method
    ]
    return RecoveryGate(
        config_id=config_id,
        method=method,
        n_planned=n_planned,
        n_defined=len(seeds),
        min_required=min_required,
        gate_rule=f"{n_planned}:{min_required}",
        gate_passed=len(seeds) >= min_required,
        defined_seed_list_hash=seed_set_hash(seeds),
    )


def _parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(int(value))
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes"}:
            return True
        if text in {"false", "0", "no"}:
            return False
    return None


def _reliability_row(
    reliability: pd.DataFrame | None,
    config_id: str,
    method: str,
) -> Mapping[str, Any] | None:
    if reliability is None or len(reliability) == 0:
        return None
    config_col = (
        "config_id"
        if "config_id" in reliability.columns
        else "configuration"
        if "configuration" in reliability.columns
        else None
    )
    if config_col is None or "method" not in reliability.columns:
        return None
    sub = reliability[
        (reliability[config_col] == config_id)
        & (reliability["method"] == method)
    ]
    if sub.empty:
        return None
    if len(sub) > 1:
        raise AnalysisSchemaError(
            f"duplicate reliability rows for {config_id}/{method}"
        )
    return sub.iloc[0].to_dict()


def _gate_for_method(
    df: pd.DataFrame,
    config_id: str,
    method: str,
    *,
    reliability: pd.DataFrame | None,
    n_planned: int,
) -> RecoveryGate:
    row = _reliability_row(reliability, config_id, method)
    if row is None:
        return recovery_gate(df, config_id, method, n_planned=n_planned)
    n_defined = int(row.get("n_defined", 0) or 0)
    min_required = int(
        row.get("min_required", recovery_gate_min_required(config_id, n_planned))
        or recovery_gate_min_required(config_id, n_planned)
    )
    gate_rule = str(
        row.get("gate_rule", f"{n_planned}:{min_required}")
        or f"{n_planned}:{min_required}"
    )
    gate_passed = _parse_bool(row.get("gate_passed"))
    if gate_passed is None:
        gate_passed = n_defined >= min_required
    defined_hash = row.get("defined_seed_list_hash")
    if defined_hash is None or str(defined_hash) == "":
        defined_hash = recovery_gate(
            df, config_id, method, n_planned=n_planned
        ).defined_seed_list_hash
    return RecoveryGate(
        config_id=config_id,
        method=method,
        n_planned=int(row.get("n_planned", n_planned) or n_planned),
        n_defined=n_defined,
        min_required=min_required,
        gate_rule=gate_rule,
        gate_passed=bool(gate_passed),
        defined_seed_list_hash=str(defined_hash),
    )


def _recovery_compare_pair(
    df: pd.DataFrame,
    spec: PairSpec,
    stats_cfg: StatsConfig,
    *,
    defined: pd.DataFrame | None = None,
) -> tuple[PairedSeedMatrix, PairResult]:
    """Independent defined-rate pairing plus frozen compare_unadjusted.

    ``defined`` lets the runtime family supply its own ``__defined_value``
    column (non-missing ``runtime_s``) instead of the lost-games rule.
    """

    if defined is None:
        defined = recovery_defined_frame(df, spec.config_id, metric=spec.metric)
    matrix = paired_seed_matrix(
        defined,
        spec.config_id,
        spec.method_a,
        spec.method_b,
        spec.metric,
        value_col="__defined_value",
    )
    config_col = _config_column(defined)
    sub = defined[defined[config_col] == spec.config_id]
    long = pd.DataFrame(
        {
            "seed": sub["seed"].to_numpy(),
            "method": sub["method"].to_numpy(),
            "configuration": spec.config_id,
            "metric": spec.metric,
            "value": sub["__defined_value"].to_numpy(dtype=float),
        }
    )
    with _bca_warning_guard():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", DegenerateDataWarning)
        part = compare_unadjusted(
            long,
            spec.config_id,
            spec.metric,
            [spec.method_a, spec.method_b],
            stats_cfg,
            seed_col="seed",
            method_col="method",
            config_col="configuration",
            metric_col="metric",
            value_col="value",
        )
    if part.n != matrix.n or part.seeds_excluded != matrix.seeds_excluded:
        raise AnalysisSchemaError(
            "independent recovery pairing does not match _paired_matrix: "
            f"{spec.raw_method_pair}: n {matrix.n}/{part.n}, "
            f"excluded {matrix.seeds_excluded}/{part.seeds_excluded}"
        )
    if part.pairs:
        if len(part.pairs) != 1:
            raise AnalysisSchemaError("k=2 recovery comparison must have one pair")
        pair = part.pairs[0]
    else:
        pair = _insufficient_pair(spec, matrix)
    if pair.n != matrix.n:
        raise AnalysisSchemaError("recovery PairResult.n differs from paired seeds")
    return matrix, pair


def _recovery_stats_row(
    spec: PairSpec,
    matrix: PairedSeedMatrix,
    pair: PairResult,
    *,
    resolved_a: str,
    resolved_b: str,
    gate_a: RecoveryGate,
    gate_b: RecoveryGate,
    stats_cfg: StatsConfig,
) -> dict[str, Any]:
    base = _stats_row(
        spec,
        matrix,
        pair,
        resolved_a=resolved_a,
        resolved_b=resolved_b,
        primary_failure_count=0,
        full_seed_rule_met=False,
        paired_seed_exact=False,
        stats_cfg=stats_cfg,
    )
    row = {column: base.get(column) for column in S9_RECOVERY_STATISTICS_COLUMNS}
    row.update(
        {
            "family_id": spec.family_id,
            "config_id": spec.config_id,
            "comparison_role": spec.comparison_role,
            "raw_method_pair": spec.raw_method_pair,
            "resolved_method_pair": f"{resolved_a} vs {resolved_b}",
            "wins": base["wins"],
            "ties": base["ties"],
            "losses": base["losses"],
            "defined_seeds_main": int(gate_a.n_defined),
            "defined_seeds_comparator": int(gate_b.n_defined),
            "gate_main": bool(gate_a.gate_passed),
            "gate_comparator": bool(gate_b.gate_passed),
            "mean_ci_undefined_reason": base["mean_ci_undefined_reason"],
            "median_ci_undefined_reason": base["median_ci_undefined_reason"],
            "r_ci_undefined_reason": base["r_ci_undefined_reason"],
        }
    )
    return row


def _recovery_holm_check(
    specs: Sequence[PairSpec],
    pair_results: Sequence[PairResult],
    matrices: Sequence[PairedSeedMatrix],
    stats_rows: Sequence[Mapping[str, Any]],
    *,
    family_id: str,
) -> pd.DataFrame:
    raw_p = [
        pair.p_uncorrected if pair.status == "tested" else None
        for pair in pair_results
    ]
    production = [
        pair.p_holm if pair.status == "tested" else None
        for pair in pair_results
    ]
    manual, differences, all_passed = independent_holm_check(raw_p, production)

    rows: list[dict[str, Any]] = []
    for index, (spec, matrix, stats_row) in enumerate(
        zip(specs, matrices, stats_rows)
    ):
        rows.append(
            {
                "family_id": family_id,
                "config_id": spec.config_id,
                "method_pair": spec.raw_method_pair,
                "p_uncorrected": raw_p[index],
                "p_holm_statsmodels": production[index],
                "p_holm_manual": manual[index],
                "abs_difference": differences[index],
                "tolerance": HOLM_TOLERANCE,
                "check_passed": bool(all_passed),
                "n_paired": int(matrix.n),
                "defined_seeds_main": int(stats_row["defined_seeds_main"]),
                "defined_seeds_comparator": int(
                    stats_row["defined_seeds_comparator"]
                ),
                "gate_main": bool(stats_row["gate_main"]),
                "gate_comparator": bool(stats_row["gate_comparator"]),
            }
        )
    return pd.DataFrame.from_records(
        rows, columns=list(RECOVERY_HOLM_CHECK_COLUMNS)
    )


def build_recovery_family(
    df: pd.DataFrame,
    *,
    main_id: str = "S9-Recovery-Main",
    config_id: str = RECOVERY_PRIMARY_CONFIG_ID,
    reliability: pd.DataFrame | None = None,
    stats_cfg: StatsConfig | None = None,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
) -> RecoveryFamilyResult:
    """Build one recovery family (four comparisons) and its Holm audit."""

    assert_unique_raw_keys(df)
    cfg = stats_cfg if stats_cfg is not None else default_stats_config()
    specs = recovery_family_specs(main_id, config_id=config_id)
    n_planned = len(tuple(planned_seeds))
    if n_planned not in RECOVERY_GATE_BY_PLANNED:
        raise FamilyDefinitionError(
            f"unsupported planned recovery cell size {n_planned}"
        )

    methods = [main_id, *RECOVERY_COMPARATORS]
    gates = {
        method: _gate_for_method(
            df,
            config_id,
            method,
            reliability=reliability,
            n_planned=n_planned,
        )
        for method in methods
    }

    matrices: list[PairedSeedMatrix] = []
    raw_pairs: list[PairResult] = []
    for spec in specs:
        matrix, pair = _recovery_compare_pair(df, spec, cfg)
        matrices.append(matrix)
        raw_pairs.append(pair)

    corrected = holm(raw_pairs)

    stats_rows: list[dict[str, Any]] = []
    for spec, matrix, pair in zip(specs, matrices, corrected):
        resolved_a = _resolved_method_id(df, spec.config_id, spec.method_a)
        resolved_b = _resolved_method_id(df, spec.config_id, spec.method_b)
        stats_rows.append(
            _recovery_stats_row(
                spec,
                matrix,
                pair,
                resolved_a=resolved_a,
                resolved_b=resolved_b,
                gate_a=gates[spec.method_a],
                gate_b=gates[spec.method_b],
                stats_cfg=cfg,
            )
        )

    stats = pd.DataFrame.from_records(
        stats_rows, columns=list(S9_RECOVERY_STATISTICS_COLUMNS)
    )
    holm_check = _recovery_holm_check(
        specs,
        corrected,
        matrices,
        stats_rows,
        family_id=specs[0].family_id,
    )
    return RecoveryFamilyResult(
        family_id=specs[0].family_id,
        config_id=config_id,
        comparison_role=specs[0].comparison_role,
        specs=specs,
        pair_results=tuple(corrected),
        matrices=tuple(matrices),
        stats=stats,
        holm_check=holm_check,
        gates=gates,
        stats_config=cfg,
    )


def build_recovery_primary_family(
    df: pd.DataFrame,
    *,
    main_id: str = "S9-Recovery-Main",
    reliability: pd.DataFrame | None = None,
    stats_cfg: StatsConfig | None = None,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
) -> RecoveryFamilyResult:
    """The confirmatory family: exactly main-B1/B2/B3/B4 at p=0.30."""

    return build_recovery_family(
        df,
        main_id=main_id,
        config_id=RECOVERY_PRIMARY_CONFIG_ID,
        reliability=reliability,
        stats_cfg=stats_cfg,
        planned_seeds=planned_seeds,
    )


def build_recovery_exploratory_family(
    df: pd.DataFrame,
    *,
    main_id: str = "S9-Recovery-Main",
    reliability: pd.DataFrame | None = None,
    stats_cfg: StatsConfig | None = None,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
) -> RecoveryFamilyResult:
    """The p=0.20 exploratory family; never a confirmatory Holm claim."""

    return build_recovery_family(
        df,
        main_id=main_id,
        config_id=RECOVERY_EXPLORATORY_CONFIG_ID,
        reliability=reliability,
        stats_cfg=stats_cfg,
        planned_seeds=planned_seeds,
    )


def build_recovery_secondary_stats(
    df: pd.DataFrame,
    *,
    main_id: str = "S9-Recovery-Main",
    stats_cfg: StatsConfig | None = None,
    reliability: pd.DataFrame | None = None,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
) -> pd.DataFrame:
    """Secondary mechanism comparisons against reference/controls.

    These rows are descriptive (``S9_SECONDARY_DESCRIPTIVE``) and never enter
    the primary or exploratory four-test families.
    """

    assert_unique_raw_keys(df)
    cfg = stats_cfg if stats_cfg is not None else default_stats_config()
    config_col = _config_column(df)
    n_planned = len(tuple(planned_seeds))
    rows: list[dict[str, Any]] = []
    metrics = (
        "recovery_rate",
        "post_cancel_formation_rate",
        "same_event_share",
        "recovery_later_mean_min",
        "kickoff_left_min_mean",
        "displaced_per_recovery_mean",
        "handler_wall_s_mean",
        "churn_total",
        "reassignments_total",
        "recruits_total",
        "arrivals",
    )

    present_configs = set(df[config_col].astype(str))
    for config_id in (
        *[c for c in RECOVERY_PRIMARY_CONFIG_IDS if c in present_configs],
        *[c for c in RECOVERY_EXPLORATORY_CONFIG_IDS if c in present_configs],
    ):
        sub = df[df[config_col] == config_id]
        if sub.empty:
            continue
        present = set(sub["method"].astype(str))
        comparators = [
            method for method in RECOVERY_SECONDARY_METHODS if method in present
        ]
        for comparator in comparators:
            for metric in metrics:
                if metric not in df.columns:
                    continue
                spec = PairSpec(
                    config_id=config_id,
                    method_a=main_id,
                    method_b=comparator,
                    metric=metric,
                    family_id="S9_SECONDARY_DESCRIPTIVE",
                    comparison_role="secondary_descriptive",
                )
                if metric == "recovery_rate":
                    matrix, pair = _recovery_compare_pair(df, spec, cfg)
                else:
                    matrix, pair = _compare_pair(df, spec, cfg)
                gate_a = _gate_for_method(
                    df,
                    config_id,
                    main_id,
                    reliability=reliability,
                    n_planned=n_planned,
                )
                gate_b = _gate_for_method(
                    df,
                    config_id,
                    comparator,
                    reliability=reliability,
                    n_planned=n_planned,
                )
                resolved_a = _resolved_method_id(df, config_id, main_id)
                resolved_b = _resolved_method_id(df, config_id, comparator)
                rows.append(
                    _recovery_stats_row(
                        spec,
                        matrix,
                        pair,
                        resolved_a=resolved_a,
                        resolved_b=resolved_b,
                        gate_a=gate_a,
                        gate_b=gate_b,
                        stats_cfg=cfg,
                    )
                )
    return pd.DataFrame.from_records(
        rows, columns=list(S9_RECOVERY_STATISTICS_COLUMNS)
    )


def analyze_recovery(
    df: pd.DataFrame,
    *,
    main_id: str = "S9-Recovery-Main",
    reliability: pd.DataFrame | None = None,
    stats_cfg: StatsConfig | None = None,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
    include_secondary: bool = True,
    primary_config_id: str = RECOVERY_PRIMARY_CONFIG_ID,
    exploratory_config_id: str = RECOVERY_EXPLORATORY_CONFIG_ID,
    competitor_pairs: Sequence[Sequence[str]] | None = None,
    failures: Any = None,
    solver_events: pd.DataFrame | None = None,
) -> RecoveryAnalysisResult:
    """Run the recovery family/statistics analysis on a raw frame.

    ``primary_config_id``/``exploratory_config_id`` are the active ids of the
    run (historical ``S9R_p0xx``, development ``S9R_COMP_p0xx``, or final
    ``S9R_FINAL_p0xx``).  ``competitor_pairs`` are the addendum's ordered
    ``(main, competitor)`` pairs (final ids in a final run, ``S9D-`` ids in a
    development report); when given, the mechanism and runtime families are
    built on ``primary_config_id`` only and ``solver_events`` is validated first.
    """

    assert_unique_raw_keys(df)
    primary_family = build_recovery_family(
        df,
        main_id=main_id,
        config_id=primary_config_id,
        reliability=reliability,
        stats_cfg=stats_cfg,
        planned_seeds=planned_seeds,
    )
    exploratory_family = build_recovery_family(
        df,
        main_id=main_id,
        config_id=exploratory_config_id,
        reliability=reliability,
        stats_cfg=stats_cfg,
        planned_seeds=planned_seeds,
    )
    mechanism_family = runtime_family = trace_check = None
    if competitor_pairs is not None:
        trace_check = validate_solver_events(
            solver_events,
            df,
            config_id=primary_config_id,
            methods=[pair[1] for pair in competitor_pairs],
        )
        mechanism_family = build_competitor_family(
            df,
            kind="mechanism",
            config_id=primary_config_id,
            ordered_pairs=competitor_pairs,
            reliability=reliability,
            stats_cfg=stats_cfg,
            planned_seeds=planned_seeds,
            failures=failures,
        )
        runtime_family = build_competitor_family(
            df,
            kind="runtime",
            config_id=primary_config_id,
            ordered_pairs=competitor_pairs,
            reliability=reliability,
            stats_cfg=stats_cfg,
            planned_seeds=planned_seeds,
            failures=failures,
        )
    secondary = (
        build_recovery_secondary_stats(
            df,
            main_id=main_id,
            stats_cfg=stats_cfg,
            reliability=reliability,
            planned_seeds=planned_seeds,
        )
        if include_secondary
        else pd.DataFrame.from_records(
            [], columns=list(S9_RECOVERY_STATISTICS_COLUMNS)
        )
    )
    return RecoveryAnalysisResult(
        primary=primary_family.stats,
        primary_holm_check=primary_family.holm_check,
        exploratory=exploratory_family.stats,
        exploratory_holm_check=exploratory_family.holm_check,
        secondary=secondary,
        primary_family=primary_family,
        exploratory_family=exploratory_family,
        stats_config=primary_family.stats_config,
        mechanism_family=mechanism_family,
        runtime_family=runtime_family,
        solver_trace_check=trace_check,
    )


analyze_recovery_families = analyze_recovery
run_recovery_analysis = analyze_recovery

# Compatibility aliases for the pre-registered recovery families.
build_primary_family = build_recovery_primary_family
build_exploratory_family = build_recovery_exploratory_family


def recovery_success_rule(
    primary_stats: pd.DataFrame | Sequence[Mapping[str, Any]],
) -> bool:
    """R11.15: all four positive, Holm p<0.05, and every gate passed."""

    if hasattr(primary_stats, "primary"):
        primary_stats = primary_stats.primary
    elif hasattr(primary_stats, "primary_stats"):
        primary_stats = primary_stats.primary_stats

    if isinstance(primary_stats, pd.DataFrame):
        if len(primary_stats) != 4:
            return False
        rows = primary_stats.to_dict(orient="records")
    else:
        rows = list(primary_stats)
        if len(rows) != 4:
            return False

    for row in rows:
        if row.get("config_id") not in RECOVERY_CONFIRMATORY_CONFIG_IDS:
            return False
        if row.get("family_id") != "S9_RECOVERY_PRIMARY":
            return False
        if row.get("status") != "tested":
            return False
        mean_diff = _finite_or_none(row.get("mean_diff"))
        p_holm = _finite_or_none(row.get("p_holm"))
        if mean_diff is None or not mean_diff > 0.0:
            return False
        if p_holm is None or not p_holm < 0.05:
            return False
        if _as_bool(row.get("gate_main")) is not True:
            return False
        if _as_bool(row.get("gate_comparator")) is not True:
            return False
    return True


recovery_claim_supported = recovery_success_rule


def _analysis_script_hashes() -> dict[str, str]:
    here = Path(__file__).resolve()
    return {
        str(here.relative_to(here.parents[2])): hashlib.sha256(
            here.read_bytes()
        ).hexdigest()
    }


def _write_recovery_frame(
    path: Path,
    frame: pd.DataFrame,
    *,
    family_id: str,
    stats_cfg: StatsConfig,
    sources: Sequence[Any],
    extra: Mapping[str, Any] | None = None,
    seeds: Sequence[int] = RECOVERY_SEEDS,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    payload: dict[str, Any] = {
        "family_id": family_id,
        "family_definitions": RECOVERY_FAMILY_DEFINITIONS,
        "analysis_script_sha256": _analysis_script_hashes(),
        "source_csv": [str(source) for source in sources],
        "row_filter": (
            "unique (config_id, method, seed); recovery_rate defined only "
            "when lost_games>0; family members only"
        ),
        "derivation": (
            "evaluation.stats.compare_unadjusted + evaluation.stats.holm on "
            "defined per-seed recovery rates; independent manual Holm audit"
        ),
    }
    if extra:
        payload.update(dict(extra))
    write_manifest(
        path,
        seeds=tuple(seeds),
        sources=list(sources),
        stats={
            "decimals": stats_cfg.decimals,
            "zero_method": stats_cfg.zero_method,
            "n_resamples": stats_cfg.n_resamples,
            "ci_method": stats_cfg.ci_method,
            "rng_seed": stats_cfg.rng_seed,
            "n_permutations": stats_cfg.n_permutations,
            "perm_seed": stats_cfg.perm_seed,
        },
        extra=payload,
    )
    return path


def write_recovery_analysis(
    result: RecoveryAnalysisResult,
    output_dir: str | Path,
    *,
    sources: Sequence[Any] = (),
) -> dict[str, Path]:
    """Write primary, exploratory, and secondary recovery statistics."""

    out = Path(output_dir)
    return {
        "primary": _write_recovery_frame(
            out / "s9r_recovery_primary_stats.csv",
            result.primary,
            family_id="S9_RECOVERY_PRIMARY",
            stats_cfg=result.stats_config,
            sources=sources,
        ),
        "holm_check": _write_recovery_frame(
            out / "s9r_recovery_primary_holm_check.csv",
            result.primary_holm_check,
            family_id="S9_RECOVERY_PRIMARY",
            stats_cfg=result.stats_config,
            sources=sources,
        ),
        "exploratory": _write_recovery_frame(
            out / "s9r_recovery_exploratory_stats.csv",
            result.exploratory,
            family_id="S9_RECOVERY_EXPLORATORY",
            stats_cfg=result.stats_config,
            sources=sources,
        ),
        "secondary": _write_recovery_frame(
            out / "s9r_recovery_secondary_stats.csv",
            result.secondary,
            family_id="S9_SECONDARY_DESCRIPTIVE",
            stats_cfg=result.stats_config,
            sources=sources,
        ),
        **write_competitor_family_outputs(
            result, out, sources=sources
        ),
    }


write_recovery_family_outputs = write_recovery_analysis


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for a recovery raw CSV (families + task-14 tables)."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="S9 recovery raw CSV")
    parser.add_argument("--reliability", default=None, help="recovery reliability CSV")
    parser.add_argument("--failures", default=None, help="failures CSV")
    parser.add_argument("--donor-events", default=None, help="donor events CSV")
    parser.add_argument("--donor-audit", default=None, help="donor detail CSV")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--main-id", default="S9-Recovery-Main")
    parser.add_argument("--planned-seed-start", type=int, default=1500)
    parser.add_argument("--planned-count", type=int, default=200)
    args = parser.parse_args(argv)

    raw = pd.read_csv(args.raw)
    reliability = pd.read_csv(args.reliability) if args.reliability else None
    result = analyze_recovery(
        raw, main_id=args.main_id, reliability=reliability
    )
    write_recovery_analysis(result, args.output_dir, sources=[args.raw])
    failures = pd.read_csv(args.failures) if args.failures else None
    donor_events = (
        pd.read_csv(args.donor_events) if args.donor_events else None
    )
    donor_audit = (
        pd.read_csv(args.donor_audit) if args.donor_audit else None
    )
    planned = tuple(
        range(args.planned_seed_start, args.planned_seed_start + args.planned_count)
    )
    write_recovery_outputs(
        raw,
        args.output_dir,
        failures=failures,
        donor_events=donor_events,
        donor_audit=donor_audit,
        planned_seeds=planned,
        source_csv=args.raw,
        sources=[args.raw],
    )
    return 0


# ---------------------------------------------------------------------------
# D17 reliability from independent raw rows (task 14)
# ---------------------------------------------------------------------------
def _cancel_prob_for(config_id: str) -> float | None:
    return RECOVERY_CONFIG_CANCEL_PROB.get(str(config_id))


def _ordered_config_ids(
    df: pd.DataFrame, config_ids: Sequence[str] | None
) -> tuple[str, ...]:
    if config_ids is not None:
        return tuple(str(config_id) for config_id in config_ids)
    if df.empty:
        return ()
    config_col = _config_column(df)
    present = list(dict.fromkeys(str(value) for value in df[config_col]))
    canonical = [
        config_id
        for config_id in (
            RECOVERY_EXPLORATORY_CONFIG_IDS + RECOVERY_PRIMARY_CONFIG_IDS
        )
        if config_id in present
    ]
    return tuple(canonical + sorted(set(present) - set(canonical)))


def _ordered_methods(
    df: pd.DataFrame, methods: Sequence[str] | None
) -> tuple[str, ...]:
    if methods is not None:
        return tuple(dict.fromkeys(str(method) for method in methods))
    if df.empty or "method" not in df.columns:
        return ()
    present = list(dict.fromkeys(str(value) for value in df["method"]))
    canonical = [
        method for method in RECOVERY_METHOD_IDS if method in present
    ]
    return tuple(canonical + sorted(set(present) - set(canonical)))


def recovery_undefined_reason(row: Mapping[str, Any] | None) -> str:
    """Return the D17 undefined reason for one raw row (or a missing row).

    A recovery rate is defined only when ``lost_games > 0`` and a finite rate
    is present.  A numeric rate written on a zero-loss row is still undefined.
    """

    if row is None:
        return "missing_replication"
    lost = _finite_or_none(row.get("lost_games"))
    if lost is None:
        return "missing_lost_games"
    if lost <= 0:
        return "zero_lost_games"
    if _parse_bool(row.get("recovery_rate_undefined")) is True:
        return "recovery_rate_undefined_flag"
    rate = _finite_or_none(row.get("recovery_rate"))
    if rate is None:
        return "missing_recovery_rate"
    return "defined"


def _failure_frame(failures: Any) -> pd.DataFrame:
    if failures is None:
        return pd.DataFrame(
            columns=["config_id", "method", "seed", "failure_type"]
        )
    if isinstance(failures, pd.DataFrame):
        frame = failures.copy()
    else:
        frame = pd.DataFrame(list(failures))
    if frame.empty:
        return pd.DataFrame(
            columns=["config_id", "method", "seed", "failure_type"]
        )
    if "config_id" not in frame.columns and "configuration" in frame.columns:
        frame = frame.rename(columns={"configuration": "config_id"})
    for column in ("config_id", "method", "seed", "failure_type"):
        if column not in frame.columns:
            frame[column] = ""
    frame["seed"] = pd.to_numeric(frame["seed"], errors="coerce")
    return frame


def method_failure_counts(
    failures: Any,
    config_id: str,
    method: str,
) -> dict[str, Any]:
    """Failure/timeout counts for one method only (never another method)."""

    frame = _failure_frame(failures)
    if frame.empty:
        return {
            "n_failures": 0,
            "n_timeouts": 0,
            "failure_types": {},
        }
    sub = frame[
        (frame["config_id"].astype(str) == str(config_id))
        & (frame["method"].astype(str) == str(method))
    ]
    types = [
        str(value).strip().lower()
        for value in sub["failure_type"].tolist()
        if str(value).strip()
    ]
    counts: dict[str, int] = {}
    for failure_type in types:
        counts[failure_type] = counts.get(failure_type, 0) + 1
    n_timeouts = counts.get("timeout", 0)
    n_failures = sum(
        count for name, count in counts.items() if name != "timeout"
    )
    return {
        "n_failures": int(n_failures),
        "n_timeouts": int(n_timeouts),
        "failure_types": counts,
    }


def classify_recovery_rows(
    df: pd.DataFrame,
    *,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
    config_ids: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    failures: Any = None,
) -> pd.DataFrame:
    """Classify every planned method/seed independently of the raw rows.

    The returned frame has one row per ``(config_id, method, seed)`` in the
    planned cell.  It records raw presence, lost/restored/rate values,
    defined status, a named undefined reason, and method-only failure/timeout
    evidence.  Duplicate raw keys are a schema failure, never an extra
    replication.
    """

    if len(df.columns):
        assert_unique_raw_keys(df)
    planned = tuple(int(seed) for seed in planned_seeds)
    planned_set = set(planned)
    config_col = _config_column(df) if len(df.columns) else "config_id"
    configs = _ordered_config_ids(df, config_ids)
    method_ids = _ordered_methods(df, methods)

    raw_lookup: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    if not df.empty:
        for record in df.to_dict(orient="records"):
            key = (
                str(record.get(config_col, "")),
                str(record.get("method", "")),
                int(record.get("seed")),
            )
            raw_lookup[key] = record
        extras = sorted(
            {key for key in raw_lookup if key[2] not in planned_set}
        )
        if extras:
            raise AnalysisSchemaError(
                "recovery raw rows fall outside the planned cell: "
                f"{extras[:5]}"
            )

    failure_frame = _failure_frame(failures)
    failure_lookup: dict[tuple[str, str, int], list[str]] = {}
    if not failure_frame.empty:
        for record in failure_frame.to_dict(orient="records"):
            seed_value = record.get("seed")
            if seed_value is None or not math.isfinite(float(seed_value)):
                continue
            key = (
                str(record.get("config_id", "")),
                str(record.get("method", "")),
                int(seed_value),
            )
            failure_type = str(record.get("failure_type", "")).strip().lower()
            if failure_type:
                failure_lookup.setdefault(key, []).append(failure_type)

    records: list[dict[str, Any]] = []
    for config_id in configs:
        for method in method_ids:
            failure_counts = method_failure_counts(
                failure_frame, config_id, method
            )
            for seed in planned:
                raw = raw_lookup.get((config_id, method, seed))
                types = tuple(
                    dict.fromkeys(
                        failure_lookup.get((config_id, method, seed), ())
                    )
                )
                present = raw is not None
                if present:
                    reason = recovery_undefined_reason(raw)
                elif "timeout" in types:
                    reason = "timeout"
                elif types:
                    reason = "failure"
                else:
                    reason = "missing_replication"
                defined = reason == "defined"
                records.append(
                    {
                        "config_id": config_id,
                        "cancel_prob": _cancel_prob_for(config_id),
                        "method": method,
                        "seed": int(seed),
                        "raw_present": bool(present),
                        "lost_games": (
                            raw.get("lost_games") if present else None
                        ),
                        "restored_games": (
                            raw.get("restored_games") if present else None
                        ),
                        "recovery_rate": (
                            raw.get("recovery_rate") if present else None
                        ),
                        "defined": bool(defined),
                        "classification": (
                            "defined" if defined else reason
                        ),
                        "undefined_reason": (
                            "" if defined else reason
                        ),
                        "failure_types": ";".join(types),
                        "is_failure": bool(
                            any(name != "timeout" for name in types)
                        ),
                        "is_timeout": "timeout" in types,
                        "n_failures_method": failure_counts["n_failures"],
                        "n_timeouts_method": failure_counts["n_timeouts"],
                    }
                )

    detail = pd.DataFrame.from_records(records)
    if detail.empty:
        detail = pd.DataFrame(
            columns=[
                "config_id",
                "cancel_prob",
                "method",
                "seed",
                "raw_present",
                "lost_games",
                "restored_games",
                "recovery_rate",
                "defined",
                "classification",
                "undefined_reason",
                "failure_types",
                "is_failure",
                "is_timeout",
                "n_failures_method",
                "n_timeouts_method",
            ]
        )
    counts = (
        detail.groupby(["config_id", "method"], sort=False)
        .agg(
            n_planned=("seed", "size"),
            n_raw=("raw_present", "sum"),
            n_defined=("defined", "sum"),
        )
        .reset_index()
    )
    counts["n_missing"] = counts["n_planned"] - counts["n_raw"]
    detail = detail.merge(counts, on=["config_id", "method"], how="left")
    return detail


classify_recovery_reliability = classify_recovery_rows


def _defined_seed_tuple(detail: pd.DataFrame) -> tuple[int, ...]:
    if detail.empty:
        return ()
    return tuple(
        sorted(
            int(seed)
            for seed in detail.loc[detail["defined"], "seed"].tolist()
        )
    )


def build_recovery_reliability_detail(
    df: pd.DataFrame,
    *,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
    config_ids: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    failures: Any = None,
) -> pd.DataFrame:
    """Per-seed D17 classification with planned/raw/missing/defined counts."""

    return classify_recovery_rows(
        df,
        planned_seeds=planned_seeds,
        config_ids=config_ids,
        methods=methods,
        failures=failures,
    )


def build_recovery_reliability(
    df: pd.DataFrame,
    *,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
    config_ids: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    failures: Any = None,
) -> pd.DataFrame:
    """Build the canonical ``s9r_recovery_reliability.csv`` rows.

    D17's denominator is always the planned cell size.  Missing replications
    count against the gate through ``n_missing``; available zero-loss rows stay
    undefined rather than becoming zero rates.
    """

    detail = classify_recovery_rows(
        df,
        planned_seeds=planned_seeds,
        config_ids=config_ids,
        methods=methods,
        failures=failures,
    )
    if detail.empty:
        return pd.DataFrame(
            [], columns=list(S9_RECOVERY_RELIABILITY_COLUMNS)
        )

    rows: list[dict[str, Any]] = []
    for (config_id, method), group in detail.groupby(
        ["config_id", "method"], sort=False
    ):
        n_planned = int(group["n_planned"].iloc[0])
        min_required = recovery_gate_min_required(str(config_id), n_planned)
        n_raw = int(group["n_raw"].iloc[0])
        n_missing = int(group["n_missing"].iloc[0])
        n_defined = int(group["n_defined"].iloc[0])
        defined_seeds = _defined_seed_tuple(group)
        gate_passed = n_defined >= min_required
        if config_id in RECOVERY_DEVELOPMENT_CONFIG_IDS:
            evidence_status = "development-only"
        elif config_id in RECOVERY_EXPLORATORY_CONFIG_IDS:
            evidence_status = "exploratory"
        elif config_id in RECOVERY_CONFIRMATORY_CONFIG_IDS:
            evidence_status = "confirmatory" if gate_passed else "exploratory"
        else:
            evidence_status = "exploratory"
        rows.append(
            {
                "config_id": config_id,
                "cancel_prob": _cancel_prob_for(config_id),
                "method": method,
                "n_planned": n_planned,
                "n_raw": n_raw,
                "n_missing": n_missing,
                "n_defined": n_defined,
                "min_required": int(min_required),
                "gate_rule": f"{n_planned}:{min_required}",
                "gate_passed": bool(gate_passed),
                "evidence_status": evidence_status,
                "defined_seed_list_hash": seed_set_hash(defined_seeds),
            }
        )
    reliability = pd.DataFrame.from_records(
        rows, columns=list(S9_RECOVERY_RELIABILITY_COLUMNS)
    )
    reliability.attrs["detail"] = detail
    try:
        reliability.attrs["applicability"] = {
            config_id: recovery_applicability(
                reliability, config_id=str(config_id)
            )
            for config_id in reliability["config_id"].astype(str).unique()
        }
    except Exception:
        reliability.attrs["applicability"] = {}
    return reliability


recovery_reliability_rows = build_recovery_reliability


def _metric_values(
    rows: Sequence[Mapping[str, Any]], metric: str
) -> list[float]:
    values: list[float] = []
    flag = f"{metric}_undefined"
    for row in rows:
        if flag in row and _parse_bool(row.get(flag)) is True:
            continue
        value = _finite_or_none(row.get(metric))
        if value is None:
            continue
        values.append(value)
    return values


def _metric_mean(rows: Sequence[Mapping[str, Any]], metric: str) -> float:
    values = _metric_values(rows, metric)
    return float(np.mean(values)) if values else float("nan")


def _finite_sum(rows: Sequence[Mapping[str, Any]], metric: str) -> float:
    total = 0.0
    for row in rows:
        value = _finite_or_none(row.get(metric))
        if value is not None:
            total += value
    return total


def build_recovery_summary(
    df: pd.DataFrame,
    *,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
    config_ids: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    failures: Any = None,
    reliability: pd.DataFrame | None = None,
    source_csv: str = "",
) -> pd.DataFrame:
    """Build the canonical per-config/method recovery summary.

    Full-cell pooled recovery and available-row partial pooled recovery are
    separate values with separate undefined reasons.  Incomplete replications
    and a zero total-lost-games denominator are distinct conditions.
    """

    detail = classify_recovery_rows(
        df,
        planned_seeds=planned_seeds,
        config_ids=config_ids,
        methods=methods,
        failures=failures,
    )
    if reliability is None:
        reliability = build_recovery_reliability(
            df,
            planned_seeds=planned_seeds,
            config_ids=config_ids,
            methods=methods,
            failures=failures,
        )
    config_col = _config_column(df) if len(df.columns) else "config_id"
    raw_records = df.to_dict(orient="records") if not df.empty else []

    rows: list[dict[str, Any]] = []
    for (config_id, method), group in detail.groupby(
        ["config_id", "method"], sort=False
    ):
        n_planned = int(group["n_planned"].iloc[0])
        n_raw = int(group["n_raw"].iloc[0])
        n_missing = int(group["n_missing"].iloc[0])
        n_defined = int(group["n_defined"].iloc[0])
        full_cell_complete = n_raw == n_planned
        method_rows = [
            row
            for row in raw_records
            if str(row.get(config_col, "")) == str(config_id)
            and str(row.get("method", "")) == str(method)
        ]
        defined_rows = [
            row
            for row in method_rows
            if recovery_undefined_reason(row) == "defined"
        ]
        defined_rates = [
            float(value)
            for value in (
                _finite_or_none(row.get("recovery_rate"))
                for row in defined_rows
            )
            if value is not None
        ]
        total_lost = _finite_sum(method_rows, "lost_games")
        total_restored = _finite_sum(method_rows, "restored_games")
        available_reason = (
            "" if total_lost > 0 else "total_lost_games_zero"
        )
        pooled_available = (
            total_restored / total_lost
            if total_lost > 0
            else float("nan")
        )
        if not full_cell_complete:
            pooled_recovery = float("nan")
            pooled_reason = "incomplete_replications"
        elif total_lost <= 0:
            pooled_recovery = float("nan")
            pooled_reason = "total_lost_games_zero"
        else:
            pooled_recovery = pooled_available
            pooled_reason = ""
        rows.append(
            {
                "config_id": config_id,
                "cancel_prob": _cancel_prob_for(config_id),
                "method": method,
                "n_planned": n_planned,
                "n_raw": n_raw,
                "n_missing": n_missing,
                "n_defined": n_defined,
                "full_cell_complete": bool(full_cell_complete),
                "mean_per_seed_recovery": (
                    float(np.mean(defined_rates))
                    if defined_rates
                    else float("nan")
                ),
                "total_lost_games": total_lost,
                "total_restored_games": total_restored,
                "pooled_recovery": pooled_recovery,
                "pooled_undefined_reason": pooled_reason,
                "pooled_recovery_available_rows": pooled_available,
                "available_rows_pooled_undefined_reason": available_reason,
                "post_cancel_formation_rate_mean": _metric_mean(
                    method_rows, "post_cancel_formation_rate"
                ),
                "same_event_share_mean": _metric_mean(
                    method_rows, "same_event_share"
                ),
                "recovery_later_mean_min_mean": _metric_mean(
                    method_rows, "recovery_later_mean_min"
                ),
                "kickoff_left_min_mean_mean": _metric_mean(
                    method_rows, "kickoff_left_min_mean"
                ),
                "displaced_per_recovery_mean_mean": _metric_mean(
                    method_rows, "displaced_per_recovery_mean"
                ),
                "handler_wall_s_mean_mean": _metric_mean(
                    method_rows, "handler_wall_s_mean"
                ),
                "churn_total_mean": _metric_mean(
                    method_rows, "churn_total"
                ),
                "reassignments_total_mean": _metric_mean(
                    method_rows, "reassignments_total"
                ),
                "recruits_total_mean": _metric_mean(
                    method_rows, "recruits_total"
                ),
                "arrivals_mean": _metric_mean(method_rows, "arrivals"),
                "source_csv": str(source_csv),
            }
        )
    summary = pd.DataFrame.from_records(
        rows, columns=list(S9_RECOVERY_SUMMARY_COLUMNS)
    )
    summary.attrs["detail"] = detail
    summary.attrs["reliability"] = reliability
    try:
        summary.attrs["applicability"] = {
            config_id: recovery_applicability(
                reliability, config_id=str(config_id)
            )
            for config_id in summary["config_id"].astype(str).unique()
        }
    except Exception:
        summary.attrs["applicability"] = {}
    return summary


recovery_summary_rows = build_recovery_summary


def build_lost_game_rows(
    df: pd.DataFrame,
    *,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
    config_ids: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    source_csv: str = "",
) -> pd.DataFrame:
    """Per-seed lost/restored/rate evidence and identity-domain flags."""

    detail = classify_recovery_rows(
        df,
        planned_seeds=planned_seeds,
        config_ids=config_ids,
        methods=methods,
    )
    rows: list[dict[str, Any]] = []
    for record in detail.to_dict(orient="records"):
        if not record["raw_present"]:
            continue
        lost = _finite_or_none(record.get("lost_games"))
        restored = _finite_or_none(record.get("restored_games"))
        rate = _finite_or_none(record.get("recovery_rate"))
        applicable = lost is not None and lost > 0
        if not applicable:
            passed: Any = "not_applicable"
        elif lost is None or restored is None or rate is None:
            passed = False
        else:
            passed = abs(rate * lost - restored) <= 1e-12
        rows.append(
            {
                "config_id": record["config_id"],
                "cancel_prob": record["cancel_prob"],
                "method": record["method"],
                "seed": int(record["seed"]),
                "lost_games": record.get("lost_games"),
                "restored_games": record.get("restored_games"),
                "recovery_rate": record.get("recovery_rate"),
                "recovery_rate_undefined_reason": record[
                    "undefined_reason"
                ],
                "identity_applicable": bool(applicable),
                "identity_passed": passed,
                "source_csv": str(source_csv),
            }
        )
    return pd.DataFrame.from_records(
        rows, columns=list(S9_RECOVERY_LOST_GAME_COLUMNS)
    )


def recovery_applicability(
    reliability: pd.DataFrame,
    *,
    config_id: str = RECOVERY_PRIMARY_CONFIG_ID,
    main_id: str = "S9-Recovery-Main",
    comparators: Sequence[str] = RECOVERY_COMPARATORS,
) -> RecoveryApplicability:
    """Resolve low-reliability semantics without dropping baseline summaries.

    At p=0.30 a failed main gate makes candidate recovery inapplicable; the
    baseline reliability/summary rows remain available and are still reported.
    At p=0.20 the cell is always exploratory.
    """

    if reliability is None or len(reliability) == 0:
        return RecoveryApplicability(
            config_id=config_id,
            main_id=main_id,
            main_gate_passed=False,
            baseline_gates={comparator: False for comparator in comparators},
            candidate_recovery_applicable=False,
            confirmatory_claim_applicable=False,
            evidence_status="exploratory",
            reason="missing_reliability",
            baseline_summaries_available=True,
        )
    config_col = (
        "config_id"
        if "config_id" in reliability.columns
        else "configuration"
        if "configuration" in reliability.columns
        else None
    )
    if config_col is None:
        raise AnalysisSchemaError("reliability rows have no config_id")
    sub = reliability[reliability[config_col] == config_id]
    if sub.empty:
        return RecoveryApplicability(
            config_id=config_id,
            main_id=main_id,
            main_gate_passed=False,
            baseline_gates={comparator: False for comparator in comparators},
            candidate_recovery_applicable=False,
            confirmatory_claim_applicable=False,
            evidence_status="exploratory",
            reason="missing_reliability",
            baseline_summaries_available=True,
        )
    by_method = {
        str(row["method"]): row for row in sub.to_dict(orient="records")
    }
    if main_id not in by_method:
        return RecoveryApplicability(
            config_id=config_id,
            main_id=main_id,
            main_gate_passed=False,
            baseline_gates={comparator: False for comparator in comparators},
            candidate_recovery_applicable=False,
            confirmatory_claim_applicable=False,
            evidence_status="exploratory",
            reason="missing_main_reliability",
            baseline_summaries_available=True,
        )
    main_gate = _parse_bool(by_method[main_id].get("gate_passed")) is True
    baseline_gates = {
        comparator: (
            _parse_bool(by_method[comparator].get("gate_passed")) is True
            if comparator in by_method
            else False
        )
        for comparator in comparators
    }
    all_baselines = all(baseline_gates.values()) if baseline_gates else True
    if config_id in RECOVERY_EXPLORATORY_CONFIG_IDS:
        return RecoveryApplicability(
            config_id=config_id,
            main_id=main_id,
            main_gate_passed=main_gate,
            baseline_gates=baseline_gates,
            candidate_recovery_applicable=main_gate,
            confirmatory_claim_applicable=False,
            evidence_status="exploratory",
            reason=(
                "p0.20_exploratory"
                if main_gate
                else "low_main_reliability; p0.20_exploratory"
            ),
            baseline_summaries_available=True,
        )
    if config_id in RECOVERY_PRIMARY_CONFIG_IDS:
        if not main_gate:
            reason = "low_main_reliability"
        elif not all_baselines:
            reason = "baseline_reliability"
        else:
            reason = ""
        claim = bool(main_gate and all_baselines)
        if config_id in RECOVERY_DEVELOPMENT_CONFIG_IDS:
            # Development-only evidence never supports a confirmatory claim.
            return RecoveryApplicability(
                config_id=config_id,
                main_id=main_id,
                main_gate_passed=main_gate,
                baseline_gates=baseline_gates,
                candidate_recovery_applicable=main_gate,
                confirmatory_claim_applicable=False,
                evidence_status="development-only",
                reason=reason or "development_only",
                baseline_summaries_available=True,
            )
        return RecoveryApplicability(
            config_id=config_id,
            main_id=main_id,
            main_gate_passed=main_gate,
            baseline_gates=baseline_gates,
            candidate_recovery_applicable=main_gate,
            confirmatory_claim_applicable=claim,
            evidence_status="confirmatory" if claim else "exploratory",
            reason=reason,
            baseline_summaries_available=True,
        )
    return RecoveryApplicability(
        config_id=config_id,
        main_id=main_id,
        main_gate_passed=main_gate,
        baseline_gates=baseline_gates,
        candidate_recovery_applicable=False,
        confirmatory_claim_applicable=False,
        evidence_status="exploratory",
        reason="unsupported_recovery_config",
        baseline_summaries_available=True,
    )


recovery_claim_applicability = recovery_applicability


def annotate_recovery_applicability(
    stats: pd.DataFrame,
    reliability: pd.DataFrame,
    *,
    main_id: str = "S9-Recovery-Main",
) -> pd.DataFrame:
    """Add analysis-only applicability columns to recovery statistics."""

    annotated = stats.copy()
    if annotated.empty:
        annotated["candidate_recovery_applicable"] = pd.Series(dtype=bool)
        annotated["recovery_evidence_status"] = pd.Series(dtype=object)
        return annotated
    applicability = {
        config_id: recovery_applicability(
            reliability, config_id=config_id, main_id=main_id
        )
        for config_id in annotated["config_id"].astype(str).unique()
    }
    annotated["candidate_recovery_applicable"] = [
        applicability[str(config_id)].candidate_recovery_applicable
        for config_id in annotated["config_id"]
    ]
    annotated["recovery_evidence_status"] = [
        applicability[str(config_id)].evidence_status
        for config_id in annotated["config_id"]
    ]
    return annotated


# ---------------------------------------------------------------------------
# Per-seed matched pairs
# ---------------------------------------------------------------------------
def build_per_seed_matched_pairs(
    df: pd.DataFrame,
    *,
    config_id: str = RECOVERY_PRIMARY_CONFIG_ID,
    main_id: str = "S9-Recovery-Main",
    comparators: Sequence[str] = RECOVERY_COMPARATORS,
    metric: str = "recovery_rate",
) -> pd.DataFrame:
    """Return one row per paired defined seed for each primary comparison."""

    if df.empty and metric not in df.columns:
        return pd.DataFrame(
            [], columns=list(S9_RECOVERY_MATCHED_PAIR_COLUMNS)
        )
    assert_unique_raw_keys(df)
    defined = recovery_defined_frame(df, config_id, metric=metric)
    config_col = _config_column(defined)
    sub = defined[defined[config_col] == config_id]
    lost_lookup: dict[tuple[str, int], Any] = {}
    for record in sub.to_dict(orient="records"):
        lost_lookup[(str(record.get("method", "")), int(record["seed"]))] = (
            record.get("lost_games")
        )
    family_id = (
        "S9_RECOVERY_EXPLORATORY"
        if config_id in RECOVERY_EXPLORATORY_CONFIG_IDS
        else "S9_RECOVERY_PRIMARY"
    )
    rows: list[dict[str, Any]] = []
    for comparator in comparators:
        matrix = paired_seed_matrix(
            defined,
            config_id,
            main_id,
            comparator,
            metric,
            value_col="__defined_value",
        )
        for seed, value_a, value_b in zip(
            matrix.seeds, matrix.values_a, matrix.values_b
        ):
            difference = float(value_a - value_b)
            rows.append(
                {
                    "config_id": config_id,
                    "cancel_prob": _cancel_prob_for(config_id),
                    "family_id": family_id,
                    "method_a": main_id,
                    "method_b": comparator,
                    "seed": int(seed),
                    "value_a": float(value_a),
                    "value_b": float(value_b),
                    "difference": difference,
                    "rounded_difference": float(
                        np.round(difference, 6)
                    ),
                    "lost_games_a": lost_lookup.get((main_id, int(seed))),
                    "lost_games_b": lost_lookup.get(
                        (comparator, int(seed))
                    ),
                }
            )
    return pd.DataFrame.from_records(
        rows, columns=list(S9_RECOVERY_MATCHED_PAIR_COLUMNS)
    )


recovery_pair_seed_rows = build_per_seed_matched_pairs


def summarize_matched_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed matched pairs without changing their orientation."""

    if pairs.empty:
        return pd.DataFrame(
            [], columns=list(S9_RECOVERY_PAIR_SUMMARY_COLUMNS)
        )
    rows: list[dict[str, Any]] = []
    group_columns = [
        "config_id",
        "cancel_prob",
        "family_id",
        "method_a",
        "method_b",
    ]
    for keys, group in pairs.groupby(group_columns, sort=False):
        differences = pd.to_numeric(
            group["rounded_difference"], errors="coerce"
        ).dropna()
        values_a = pd.to_numeric(group["value_a"], errors="coerce").dropna()
        values_b = pd.to_numeric(group["value_b"], errors="coerce").dropna()
        rows.append(
            {
                "config_id": keys[0],
                "cancel_prob": keys[1],
                "family_id": keys[2],
                "method_a": keys[3],
                "method_b": keys[4],
                "n": int(len(differences)),
                "mean_a": (
                    float(values_a.mean()) if len(values_a) else float("nan")
                ),
                "mean_b": (
                    float(values_b.mean()) if len(values_b) else float("nan")
                ),
                "mean_diff": (
                    float(differences.mean())
                    if len(differences)
                    else float("nan")
                ),
                "median_diff": (
                    float(differences.median())
                    if len(differences)
                    else float("nan")
                ),
                "wins": int((differences > 0).sum()),
                "ties": int((differences == 0).sum()),
                "losses": int((differences < 0).sum()),
            }
        )
    return pd.DataFrame.from_records(
        rows, columns=list(S9_RECOVERY_PAIR_SUMMARY_COLUMNS)
    )


def build_matched_pair_outputs(
    df: pd.DataFrame,
    *,
    main_id: str = "S9-Recovery-Main",
    comparators: Sequence[str] = RECOVERY_COMPARATORS,
    metric: str = "recovery_rate",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matched per-seed rows and their pair summary for p=0.30 and p=0.20."""

    if df.empty and not (
        "config_id" in df.columns or "configuration" in df.columns
    ):
        pairs = pd.DataFrame(
            [], columns=list(S9_RECOVERY_MATCHED_PAIR_COLUMNS)
        )
        return pairs, summarize_matched_pairs(pairs)
    config_col = _config_column(df)
    present = set(df[config_col].astype(str)) if len(df) else set()
    pair_frames: list[pd.DataFrame] = []
    for config_id in (
        *RECOVERY_PRIMARY_CONFIG_IDS,
        *RECOVERY_EXPLORATORY_CONFIG_IDS,
    ):
        if config_id not in present:
            continue
        pair_frames.append(
            build_per_seed_matched_pairs(
                df,
                config_id=config_id,
                main_id=main_id,
                comparators=comparators,
                metric=metric,
            )
        )
    pairs = (
        pd.concat(pair_frames, ignore_index=True)
        if pair_frames
        else pd.DataFrame([], columns=list(S9_RECOVERY_MATCHED_PAIR_COLUMNS))
    )
    return pairs, summarize_matched_pairs(pairs)


# ---------------------------------------------------------------------------
# Donor audit reconciliation (distinct event/game and event/player)
# ---------------------------------------------------------------------------
def _as_frame(rows: Any, columns: Sequence[str]) -> pd.DataFrame:
    if rows is None:
        frame = pd.DataFrame()
    elif isinstance(rows, pd.DataFrame):
        frame = rows.copy()
    else:
        frame = pd.DataFrame(list(rows))
    for column in columns:
        if column not in frame.columns:
            frame[column] = pd.Series(dtype=object)
    return frame


def _truth(value: Any) -> bool:
    parsed = _parse_bool(value)
    return bool(parsed) if parsed is not None else False


def reconcile_donor_audit(
    donor_events: Any,
    donor_audit: Any,
    *,
    raw: pd.DataFrame | None = None,
    source_csv: str = "",
) -> DonorReconciliation:
    """Reconcile event-level donor rows against per-donor detail.

    Repeated detail rows must not inflate totals: exact duplicate detail rows
    are removed, and event totals use distinct ``donor_game`` and
    ``donor_player`` values.  A conflicting duplicate key, an event/detail
    mismatch, a donor below L_j, or an inconsistent replay is an issue.
    """

    events = _as_frame(donor_events, S9_DONOR_EVENT_COLUMNS)
    detail = _as_frame(donor_audit, S9_DONOR_AUDIT_COLUMNS)
    issues: list[str] = []

    detail_columns = list(S9_DONOR_AUDIT_COLUMNS)
    if not detail.empty:
        detail = detail.drop_duplicates(subset=detail_columns).reset_index(
            drop=True
        )
        key_columns = [
            "config_id",
            "method",
            "seed",
            "event_index",
            "donor_game",
            "donor_player",
        ]
        conflicts = (
            detail.groupby(key_columns, dropna=False)
            .agg(
                n_before=("donor_n_before", "nunique"),
                n_after=("donor_n_after", "nunique"),
                lower=("donor_lower", "nunique"),
                viable=("donor_viable", "nunique"),
            )
            .reset_index()
        )
        conflict_mask = (
            (conflicts["n_before"] > 1)
            | (conflicts["n_after"] > 1)
            | (conflicts["lower"] > 1)
            | (conflicts["viable"] > 1)
        )
        if bool(conflict_mask.any()):
            bad = conflicts.loc[conflict_mask, key_columns].head(5)
            issues.append(
                "conflicting duplicate donor detail keys: "
                f"{bad.to_dict(orient='records')}"
            )
            detail = detail.drop_duplicates(
                subset=key_columns, keep="first"
            ).reset_index(drop=True)

    event_key = ["config_id", "method", "seed", "event_index"]
    if not detail.empty:
        detail["donor_viable"] = [
            _truth(value) for value in detail["donor_viable"]
        ]
        detail["replay_consistent"] = [
            _truth(value) for value in detail["replay_consistent"]
        ]
        # Move-time source rule: only a game that was formed (>= L) after the
        # event's B3 direct effect is a protected donor.  A legacy detail row
        # with no flag keeps the strict reading (formed).
        if "donor_formed_after_direct" not in detail.columns:
            detail["donor_formed_after_direct"] = True
        detail["donor_formed_after_direct"] = [
            True if (value is None or (isinstance(value, float) and math.isnan(value)))
            else _truth(value)
            for value in detail["donor_formed_after_direct"]
        ]
        event_game = (
            detail.groupby(
                event_key + ["donor_game"],
                dropna=False,
                sort=False,
            )
            .agg(
                event_time_s=("event_time_s", "first"),
                event_kind=("event_kind", "first"),
                target_game=("target_game", "first"),
                donor_n_before=("donor_n_before", "first"),
                donor_n_after=("donor_n_after", "first"),
                donor_lower=("donor_lower", "first"),
                donor_kickoff_s=("donor_kickoff_s", "first"),
                donor_viable=("donor_viable", "first"),
                donor_formed_after_direct=("donor_formed_after_direct", "first"),
                n_donor_players=("donor_player", "nunique"),
                replay_consistent=("replay_consistent", "all"),
            )
            .reset_index()
        )
        event_player = (
            detail.groupby(
                event_key + ["donor_player"],
                dropna=False,
                sort=False,
            )
            .agg(
                event_time_s=("event_time_s", "first"),
                event_kind=("event_kind", "first"),
                target_game=("target_game", "first"),
                donor_games=("donor_game", "nunique"),
                replay_consistent=("replay_consistent", "all"),
            )
            .reset_index()
        )
        grouped = (
            detail.groupby(event_key, dropna=False, sort=False)
            .agg(
                donor_games_used=("donor_game", "nunique"),
                displaced_players=("donor_player", "nunique"),
                replay_consistent=("replay_consistent", "all"),
            )
            .reset_index()
        )
        viability = (
            event_game.assign(
                failed=~event_game["donor_viable"]
                | (
                    (
                        pd.to_numeric(
                            event_game["donor_n_after"], errors="coerce"
                        )
                        < pd.to_numeric(
                            event_game["donor_lower"], errors="coerce"
                        )
                    )
                    & event_game["donor_formed_after_direct"]
                )
            )
            .groupby(event_key, dropna=False, sort=False)["failed"]
            .sum()
            .reset_index(name="donor_viability_failures")
        )
        grouped = grouped.merge(viability, on=event_key, how="left")
    else:
        event_game = pd.DataFrame(
            columns=event_key
            + [
                "donor_game",
                "event_time_s",
                "event_kind",
                "target_game",
                "donor_n_before",
                "donor_n_after",
                "donor_lower",
                "donor_kickoff_s",
                "donor_viable",
                "donor_formed_after_direct",
                "n_donor_players",
                "replay_consistent",
            ]
        )
        event_player = pd.DataFrame(
            columns=event_key
            + [
                "donor_player",
                "event_time_s",
                "event_kind",
                "target_game",
                "donor_games",
                "replay_consistent",
            ]
        )
        grouped = pd.DataFrame(
            columns=event_key
            + [
                "donor_games_used",
                "displaced_players",
                "replay_consistent",
                "donor_viability_failures",
            ]
        )

    grouped_lookup = {
        tuple(record[column] for column in event_key): record
        for record in grouped.to_dict(orient="records")
    }
    check_rows: list[dict[str, Any]] = []
    for event in events.to_dict(orient="records"):
        key = tuple(event.get(column) for column in event_key)
        aggregate = grouped_lookup.get(key)
        expected_games = int(aggregate["donor_games_used"]) if aggregate else 0
        expected_players = (
            int(aggregate["displaced_players"]) if aggregate else 0
        )
        expected_failures = (
            int(aggregate["donor_viability_failures"])
            if aggregate
            else 0
        )
        expected_replay = (
            bool(aggregate["replay_consistent"]) if aggregate else True
        )
        actual_games = int(
            _finite_or_none(event.get("donor_games_used")) or 0
        )
        actual_players = int(
            _finite_or_none(event.get("displaced_players")) or 0
        )
        actual_failures = int(
            _finite_or_none(event.get("donor_viability_failures")) or 0
        )
        actual_replay = _truth(event.get("replay_consistent"))
        passed = (
            expected_games == actual_games
            and expected_players == actual_players
            and expected_failures == actual_failures
            and expected_replay == actual_replay
        )
        if not passed:
            issues.append(
                "event/detail donor mismatch at "
                f"{key}: expected games/players/failures/replay="
                f"{(expected_games, expected_players, expected_failures, expected_replay)} "
                f"actual={(actual_games, actual_players, actual_failures, actual_replay)}"
            )
        check_rows.append(
            {
                "config_id": event.get("config_id"),
                "method": event.get("method"),
                "seed": event.get("seed"),
                "event_index": event.get("event_index"),
                "expected_donor_games": expected_games,
                "actual_donor_games": actual_games,
                "expected_displaced_players": expected_players,
                "actual_displaced_players": actual_players,
                "expected_viability_failures": expected_failures,
                "actual_viability_failures": actual_failures,
                "expected_replay_consistent": expected_replay,
                "actual_replay_consistent": actual_replay,
                "check_passed": bool(passed),
            }
        )
    checks = pd.DataFrame.from_records(check_rows)

    summary_rows: list[dict[str, Any]] = []
    if not events.empty:
        event_groups = events.groupby(
            ["config_id", "method"], sort=False, dropna=False
        )
    else:
        event_groups = []
    raw_candidate_totals: dict[tuple[str, str], float] = {}
    if raw is not None and not raw.empty and "donor_candidate_events" in raw.columns:
        config_col = _config_column(raw)
        for (config_id, method), group in raw.groupby(
            [config_col, "method"], sort=False
        ):
            raw_candidate_totals[(str(config_id), str(method))] = _finite_sum(
                group.to_dict(orient="records"), "donor_candidate_events"
            )
    for keys, group in event_groups:
        config_id, method = keys
        event_records = group.to_dict(orient="records")
        n_events = len(event_records)
        n_with_donors = sum(
            1
            for record in event_records
            if (_finite_or_none(record.get("donor_games_used")) or 0) > 0
        )
        donor_games = sum(
            int(_finite_or_none(record.get("donor_games_used")) or 0)
            for record in event_records
        )
        displaced = sum(
            int(_finite_or_none(record.get("displaced_players")) or 0)
            for record in event_records
        )
        viability_failures = sum(
            int(_finite_or_none(record.get("donor_viability_failures")) or 0)
            for record in event_records
        )
        replay_consistent = all(
            _truth(record.get("replay_consistent"))
            for record in event_records
        )
        summary_rows.append(
            {
                "config_id": config_id,
                "method": method,
                "n_events": int(n_events),
                "n_events_with_donors": int(n_with_donors),
                "donor_games_used": int(donor_games),
                "displaced_players": int(displaced),
                "donor_viability_failures": int(viability_failures),
                "replay_consistent": bool(replay_consistent),
                "donor_candidate_events_total": raw_candidate_totals.get(
                    (str(config_id), str(method)), 0.0
                ),
                "rare_backup_events": int(n_with_donors),
                "d31_comparator": D31_COMPARATOR,
                "source_csv": str(source_csv),
            }
        )
    summary = pd.DataFrame.from_records(
        summary_rows, columns=list(S9_DONOR_SUMMARY_COLUMNS)
    )
    if not summary.empty and not bool(summary["replay_consistent"].all()):
        issues.append("donor detail contains an inconsistent replay event")
    if not summary.empty and int(summary["donor_viability_failures"].sum()) > 0:
        issues.append("donor game(s) fell below L_j")
    return DonorReconciliation(
        event_rows=events,
        detail_rows=detail,
        event_game=event_game,
        event_player=event_player,
        checks=checks,
        summary=summary,
        issues=tuple(dict.fromkeys(issues)),
    )


donor_audit_reconciliation = reconcile_donor_audit


def build_donor_summary(
    raw: pd.DataFrame | None,
    donor_events: Any,
    donor_audit: Any,
    *,
    source_csv: str = "",
) -> pd.DataFrame:
    """D31/rare-backup/donor diagnostics from reconciled audit rows."""

    return reconcile_donor_audit(
        donor_events,
        donor_audit,
        raw=raw,
        source_csv=source_csv,
    ).summary


# D31 is the B3-repair comparator; in recovery diagnostics the donor-backed
# events are the rare "backup" events.  Keep both spellings discoverable.
build_repair_backup_diagnostics = build_donor_summary


# ---------------------------------------------------------------------------
# Event-stream verification
# ---------------------------------------------------------------------------
def verify_event_stream_hashes(
    hashes: Any,
    *,
    expected_hashes: Mapping[tuple[str, int], str] | None = None,
) -> pd.DataFrame:
    """Verify one pre-sampled event-stream hash per seed across methods."""

    frame = _as_frame(
        hashes,
        ("config_id", "seed", "method", "event_stream_sha256"),
    )
    rows: list[dict[str, Any]] = []
    if frame.empty:
        return pd.DataFrame(
            [], columns=list(S9_RECOVERY_EVENT_STREAM_COLUMNS)
        )
    for (config_id, seed), group in frame.groupby(
        ["config_id", "seed"], sort=False
    ):
        values = [
            str(value)
            for value in group["event_stream_sha256"].tolist()
            if not (
                value is None
                or (isinstance(value, float) and math.isnan(value))
                or str(value) == ""
            )
        ]
        if not values:
            continue
        reference = (
            str(expected_hashes[(str(config_id), int(seed))])
            if expected_hashes is not None
            and (str(config_id), int(seed)) in expected_hashes
            else values[0]
        )
        for record in group.to_dict(orient="records"):
            actual = str(record.get("event_stream_sha256", ""))
            rows.append(
                {
                    "config_id": config_id,
                    "seed": int(seed),
                    "method": record.get("method"),
                    "event_stream_sha256": actual,
                    "reference_event_stream_sha256": reference,
                    "matches_seed_reference": bool(
                        actual == reference
                    ),
                }
            )
    return pd.DataFrame.from_records(
        rows, columns=list(S9_RECOVERY_EVENT_STREAM_COLUMNS)
    )


def assert_event_stream_consistency(
    hashes: Any,
    *,
    expected_hashes: Mapping[tuple[str, int], str] | None = None,
) -> pd.DataFrame:
    """Return the verification rows or raise on any within-seed mismatch."""

    verified = verify_event_stream_hashes(
        hashes, expected_hashes=expected_hashes
    )
    if verified.empty:
        return verified
    if not bool(verified["matches_seed_reference"].all()):
        bad = verified.loc[~verified["matches_seed_reference"]]
        raise AnalysisSchemaError(
            "pre-sampled event-stream hash mismatch: "
            f"{bad.to_dict(orient='records')[:5]}"
        )
    return verified


def assert_recovery_schema(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    label: str = "recovery frame",
) -> bool:
    """Assert an exact ordered S9 recovery schema."""

    assert_columns_equal(tuple(frame.columns), tuple(columns), label=label)
    return True


# ---------------------------------------------------------------------------
# Combined output builders/writers
# ---------------------------------------------------------------------------
def build_recovery_outputs(
    raw: pd.DataFrame,
    *,
    failures: Any = None,
    donor_events: Any = None,
    donor_audit: Any = None,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
    methods: Sequence[str] | None = None,
    source_csv: str = "",
) -> dict[str, pd.DataFrame]:
    """Build every task-14 recovery table from independent raw rows."""

    reliability = build_recovery_reliability(
        raw,
        planned_seeds=planned_seeds,
        methods=methods,
        failures=failures,
    )
    summary = build_recovery_summary(
        raw,
        planned_seeds=planned_seeds,
        methods=methods,
        failures=failures,
        reliability=reliability,
        source_csv=source_csv,
    )
    pairs, pair_summary = build_matched_pair_outputs(raw)
    result = {
        "reliability": reliability,
        "reliability_detail": reliability.attrs.get(
            "detail", pd.DataFrame()
        ),
        "summary": summary,
        "lost_games": build_lost_game_rows(
            raw,
            planned_seeds=planned_seeds,
            methods=methods,
            source_csv=source_csv,
        ),
        "matched_pairs": pairs,
        "pair_summary": pair_summary,
    }
    if donor_events is not None or donor_audit is not None:
        reconciliation = reconcile_donor_audit(
            donor_events,
            donor_audit,
            raw=raw,
            source_csv=source_csv,
        )
        result["donor_reconciliation"] = reconciliation
        result["donor_summary"] = reconciliation.summary
        result["donor_events"] = reconciliation.event_rows
        result["donor_audit"] = reconciliation.detail_rows
        result["donor_reconciliation_checks"] = reconciliation.checks
    return result


def write_recovery_reliability_summary(
    outputs: Mapping[str, pd.DataFrame],
    output_dir: str | Path,
    *,
    stats_cfg: StatsConfig | None = None,
    sources: Sequence[Any] = (),
) -> dict[str, Path]:
    """Write the task-14 reliability/summary/lost/pair tables + Manifests."""

    cfg = stats_cfg if stats_cfg is not None else default_stats_config()
    out = Path(output_dir)
    written: dict[str, Path] = {}
    file_map = {
        "reliability": "s9r_recovery_reliability.csv",
        "summary": "s9r_recovery_summary.csv",
        "lost_games": "s9r_recovery_lost_games.csv",
        "matched_pairs": "s9r_recovery_matched_pairs.csv",
        "pair_summary": "s9r_recovery_pair_summary.csv",
        "donor_events": "s9r_recovery_donor_events.csv",
        "donor_audit": "s9r_recovery_donor_audit.csv",
        "donor_reconciliation_checks": (
            "s9r_recovery_donor_reconciliation.csv"
        ),
    }
    for key, filename in file_map.items():
        if key not in outputs:
            continue
        written[key] = _write_recovery_frame(
            out / filename,
            outputs[key],
            family_id="S9_RECOVERY_PRIMARY",
            stats_cfg=cfg,
            sources=sources,
        )
    if "donor_summary" in outputs:
        written["donor_summary"] = _write_recovery_frame(
            out / "s9r_recovery_donor_summary.csv",
            outputs["donor_summary"],
            family_id="S9_SECONDARY_DESCRIPTIVE",
            stats_cfg=cfg,
            sources=sources,
        )
    return written


def write_recovery_outputs(
    raw: pd.DataFrame,
    output_dir: str | Path,
    *,
    failures: Any = None,
    donor_events: Any = None,
    donor_audit: Any = None,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
    methods: Sequence[str] | None = None,
    source_csv: str = "",
    stats_cfg: StatsConfig | None = None,
    sources: Sequence[Any] = (),
) -> dict[str, Path]:
    """Build and write the task-14 recovery tables."""

    outputs = build_recovery_outputs(
        raw,
        failures=failures,
        donor_events=donor_events,
        donor_audit=donor_audit,
        planned_seeds=planned_seeds,
        methods=methods,
        source_csv=source_csv,
    )
    return write_recovery_reliability_summary(
        outputs,
        output_dir,
        stats_cfg=stats_cfg,
        sources=sources,
    )


# ---------------------------------------------------------------------------
# Discoverability aliases and extended reliability detail (task 14)
# ---------------------------------------------------------------------------
def build_recovery_reliability_extended(
    df: pd.DataFrame,
    *,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
    config_ids: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    failures: Any = None,
) -> pd.DataFrame:
    """Canonical reliability plus method-only failures and undefined counts.

    The CSV schema stays the design's canonical one; this analysis-only view
    additionally exposes ``n_failures``, ``n_timeouts``, and one count column
    per undefined reason so low-reliability causes are auditable.
    """

    reliability = build_recovery_reliability(
        df,
        planned_seeds=planned_seeds,
        config_ids=config_ids,
        methods=methods,
        failures=failures,
    )
    detail = reliability.attrs.get("detail")
    if detail is None:
        detail = classify_recovery_rows(
            df,
            planned_seeds=planned_seeds,
            config_ids=config_ids,
            methods=methods,
            failures=failures,
        )
    extended = reliability.copy()
    failure_counts: dict[tuple[str, str], dict[str, Any]] = {}
    reason_counts: dict[tuple[str, str], dict[str, int]] = {}
    for (config_id, method), group in detail.groupby(
        ["config_id", "method"], sort=False
    ):
        failure_counts[(str(config_id), str(method))] = {
            "n_failures": int(group["n_failures_method"].iloc[0]),
            "n_timeouts": int(group["n_timeouts_method"].iloc[0]),
        }
        reasons: dict[str, int] = {}
        for reason in group["undefined_reason"]:
            if not str(reason):
                continue
            reasons[str(reason)] = reasons.get(str(reason), 0) + 1
        reason_counts[(str(config_id), str(method))] = reasons
    extended["n_failures"] = [
        failure_counts.get(
            (str(row["config_id"]), str(row["method"])),
            {"n_failures": 0},
        )["n_failures"]
        for row in extended.to_dict(orient="records")
    ]
    extended["n_timeouts"] = [
        failure_counts.get(
            (str(row["config_id"]), str(row["method"])),
            {"n_timeouts": 0},
        )["n_timeouts"]
        for row in extended.to_dict(orient="records")
    ]
    for reason in RECOVERY_UNDEFINED_REASONS:
        if reason == "defined":
            continue
        column = f"n_undefined_{reason}"
        extended[column] = [
            reason_counts.get(
                (str(row["config_id"]), str(row["method"])), {}
            ).get(reason, 0)
            for row in extended.to_dict(orient="records")
        ]
    return extended


# "Donor attack" is a common shorthand for the reverse/replay donor audit.
donor_attack_reverse_replay = reconcile_donor_audit
donor_reverse_replay_reconciliation = reconcile_donor_audit
build_rare_backup_diagnostics = build_donor_summary
D31_COMPARATOR_ID = D31_COMPARATOR

__all__.extend(
    [
        "build_recovery_reliability_extended",
        "donor_attack_reverse_replay",
        "donor_reverse_replay_reconciliation",
        "build_rare_backup_diagnostics",
        "D31_COMPARATOR_ID",
    ]
)


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())

# ---------------------------------------------------------------------------
# Addendum-bound mechanism and runtime families (task 18; R11.22-R11.25)
# ---------------------------------------------------------------------------
#: Competitor method-id fragments (final and development spellings).
_COMPETITOR_PREFIXES: tuple[str, ...] = ("S9-Recovery-", "S9D-Recovery-")
_SOLVE_REASONS: tuple[str, ...] = (
    "optimal_applied",
    "feasible_non_exact_applied",
    "solver_failed_post_direct_retained",
)
_TRACE_REASONS: tuple[str, ...] = _SOLVE_REASONS + (
    "timeout",
    "worker_error",
    "no_solve_attempted",
)
_TRACE_KEY = ("config_id", "method", "seed", "event_index", "solver_status", "reason")
COMPETITOR_FAMILY_IDS: dict[str, str] = {
    "mechanism": "S9_RECOVERY_MECHANISM",
    "runtime": "S9_RECOVERY_RUNTIME",
}
COMPETITOR_FAMILY_METRICS: dict[str, str] = {
    "mechanism": "recovery_rate",
    "runtime": "runtime_s",
}
COMPETITOR_COMPARISON_ROLE = "mechanism_competitor"
__all__.extend(
    [
        "RECOVERY_PRIMARY_CONFIG_IDS",
        "RECOVERY_EXPLORATORY_CONFIG_IDS",
        "RECOVERY_DEVELOPMENT_CONFIG_IDS",
        "RECOVERY_CONFIRMATORY_CONFIG_IDS",
        "RECOVERY_ACTIVE_CONFIG_IDS",
        "COMPETITOR_FAMILY_IDS",
        "COMPETITOR_FAMILY_METRICS",
        "CompetitorFamilyResult",
        "SolverTraceError",
        "competitor_pairs_from_addendum",
        "is_solver_competitor_method",
        "validate_solver_events",
        "build_competitor_family",
        "write_competitor_family_outputs",
    ]
)


class SolverTraceError(AnalysisSchemaError):
    """A CP-SAT/rolling replication lacks, or duplicates, its solver trace."""


@dataclass
class CompetitorFamilyResult:
    """One addendum-bound competitor family with its independent Holm audit."""

    kind: str
    family_id: str
    config_id: str
    specs: tuple[PairSpec, ...]
    stats: pd.DataFrame
    holm_check: pd.DataFrame
    family_wide_claim_allowed: bool
    stats_config: StatsConfig

    def __len__(self) -> int:
        return len(self.stats)


def competitor_pairs_from_addendum(
    addendum: Any, *, development: bool = False
) -> tuple[tuple[str, str], ...]:
    """Ordered ``(main, competitor)`` pairs from the approved addendum.

    The pair list comes only from the addendum (never from row order or the
    methods present in a raw file).  Both families must name the same ordered
    pairs.  ``development=True`` maps the final ids to their ``S9D-`` ids for a
    development report, which is development-only evidence.
    """

    data = addendum.data if hasattr(addendum, "data") else addendum
    families = data["families"]
    mechanism = [tuple(pair) for pair in families["S9_RECOVERY_MECHANISM"]["ordered_pairs"]]
    runtime = [tuple(pair) for pair in families["S9_RECOVERY_RUNTIME"]["ordered_pairs"]]
    if mechanism != runtime:
        raise FamilyDefinitionError(
            "the mechanism and runtime families must name the same ordered pairs"
        )
    if not mechanism:
        raise FamilyDefinitionError("the addendum names no competitor pair")
    if development:
        inverse = {
            final: dev for dev, final in data["development_to_final_id_map"].items()
        }
        mechanism = [(inverse[a], inverse[b]) for a, b in mechanism]
    return tuple((str(a), str(b)) for a, b in mechanism)


def is_solver_competitor_method(method: str) -> bool:
    """True for CPSAT, Rolling, and every rolling grid id (either spelling)."""
    for prefix in _COMPETITOR_PREFIXES:
        if str(method).startswith(prefix):
            tail = str(method)[len(prefix):]
            return tail == "CPSAT" or tail == "Rolling" or tail.startswith("Rolling-H")
    return False


def validate_solver_events(
    events: pd.DataFrame | None,
    raw: pd.DataFrame,
    *,
    config_id: str,
    methods: Sequence[str],
) -> pd.DataFrame:
    """Validate the solver-event trace before mechanism/runtime analysis.

    Requires: controlled ``reason`` values, no duplicate
    ``(config_id, method, seed, event_index, solver_status, reason)`` key, and
    at least one trace row (a solve record or the ``no_solve_attempted``
    marker) for every published CP-SAT/rolling replication.  A missing trace
    is a measurement failure; it is never imputed.  Returns one check row per
    published solver-competitor replication.
    """

    solver_methods = [m for m in dict.fromkeys(methods) if is_solver_competitor_method(m)]
    columns = ["config_id", "method", "seed", "n_trace_rows", "n_solves", "has_trace"]
    if not solver_methods:
        return pd.DataFrame([], columns=columns)
    config_col = _config_column(raw)
    published = raw[
        (raw[config_col].astype(str) == config_id) & raw["method"].isin(solver_methods)
    ]
    if events is None:
        events = pd.DataFrame(columns=list(_TRACE_KEY))
    if len(events):
        missing = [c for c in ("config_id", "method", "seed", "reason") if c not in events.columns]
        if missing:
            raise SolverTraceError(f"solver events lack columns {missing}")
        bad = sorted(set(map(str, events["reason"])) - set(_TRACE_REASONS))
        if bad:
            raise SolverTraceError(f"uncontrolled solver-event reason(s): {bad}")
        key = [c for c in _TRACE_KEY if c in events.columns]
        frame = events.copy()
        for column in ("event_index", "solver_status"):
            if column in frame.columns:
                frame[column] = frame[column].astype(object).where(
                    frame[column].notna(), ""
                )
        if frame.duplicated(key, keep=False).any():
            raise SolverTraceError(
                "duplicate solver-event key (config_id, method, seed, "
                "event_index, solver_status, reason)"
            )
        events = events[events["config_id"].astype(str) == config_id]
    rows: list[dict[str, Any]] = []
    for method, seed in sorted(
        {(str(r["method"]), int(r["seed"])) for r in published.to_dict(orient="records")}
    ):
        sub = events[(events["method"] == method) & (events["seed"].astype(int) == seed)] if len(events) else events
        n_solves = int(sub["reason"].isin(_SOLVE_REASONS).sum()) if len(sub) else 0
        has_marker = bool((sub["reason"] == "no_solve_attempted").any()) if len(sub) else False
        rows.append(
            {
                "config_id": config_id,
                "method": method,
                "seed": seed,
                "n_trace_rows": int(len(sub)),
                "n_solves": n_solves,
                "has_trace": bool(n_solves or has_marker),
            }
        )
    check = pd.DataFrame.from_records(rows, columns=columns)
    if len(check) and not bool(check["has_trace"].all()):
        absent = check[~check["has_trace"]].iloc[0]
        raise SolverTraceError(
            "published CP-SAT/rolling replication has no solver trace: "
            f"{absent['config_id']}/{absent['method']}/{int(absent['seed'])}"
        )
    return check


def _runtime_defined_frame(df: pd.DataFrame, config_id: str) -> pd.DataFrame:
    """``__defined_value`` = finite end-to-end ``runtime_s`` (never imputed)."""

    config_col = _config_column(df)
    if "runtime_s" not in df.columns:
        raise AnalysisSchemaError("runtime column 'runtime_s' is absent")
    sub = df[df[config_col] == config_id].copy()
    values = pd.to_numeric(sub["runtime_s"], errors="coerce").to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, np.nan)
    sub["__defined_value"] = values
    return sub


def _failure_counts_for(
    failures: Any, config_id: str, method: str
) -> tuple[int, int]:
    """``(failure rows, timeouts)`` for one config/method, timeouts included."""

    frame = _failure_frame(failures)
    if frame.empty:
        return 0, 0
    sub = frame[(frame["config_id"] == config_id) & (frame["method"] == method)]
    return int(len(sub)), int((sub["failure_type"] == "timeout").sum())


def _method_completeness(
    df: pd.DataFrame, config_id: str, method: str, planned: Sequence[int]
) -> tuple[bool, bool, int]:
    """``(raw_complete, runtime_defined, n_raw)`` for one planned cell."""

    config_col = _config_column(df)
    sub = df[(df[config_col] == config_id) & (df["method"] == method)]
    seeds = {int(seed) for seed in sub["seed"]}
    raw_complete = seeds == {int(seed) for seed in planned} and len(sub) == len(seeds)
    runtime_defined = False
    if raw_complete and "runtime_s" in sub.columns:
        values = pd.to_numeric(sub["runtime_s"], errors="coerce").to_numpy(dtype=float)
        runtime_defined = bool(np.isfinite(values).all())
    return raw_complete, runtime_defined, len(seeds)


def build_competitor_family(
    df: pd.DataFrame,
    *,
    kind: str,
    config_id: str,
    ordered_pairs: Sequence[Sequence[str]],
    reliability: pd.DataFrame | None = None,
    stats_cfg: StatsConfig | None = None,
    planned_seeds: Sequence[int] = RECOVERY_SEEDS,
    failures: Any = None,
) -> CompetitorFamilyResult:
    """Build ``S9_RECOVERY_MECHANISM`` or ``S9_RECOVERY_RUNTIME``.

    Exactly the addendum-ordered ``(main, competitor)`` pairs form the family;
    no baseline, control, NER/GR/BLR, p=0.20 or extra solver pair can enter
    (the pairs come only from ``ordered_pairs``).  One Holm correction is
    applied over those pairs, independently re-derived by the manual
    step-down.  A gate or completeness failure blocks only that pair's claim,
    leaves it visible, and is not a competitor loss.  Development configs
    never allow a confirmatory claim.
    """

    if kind not in COMPETITOR_FAMILY_IDS:
        raise FamilyDefinitionError(f"unknown competitor family kind {kind!r}")
    if config_id not in RECOVERY_PRIMARY_CONFIG_IDS:
        raise FamilyDefinitionError(
            f"{COMPETITOR_FAMILY_IDS[kind]} is defined only at a p=0.30 recovery "
            f"config id {RECOVERY_PRIMARY_CONFIG_IDS}; got {config_id!r}"
        )
    assert_unique_raw_keys(df)
    pairs = [tuple(pair) for pair in ordered_pairs]
    if not pairs or len(set(pairs)) != len(pairs):
        raise FamilyDefinitionError("competitor family needs distinct ordered pairs")
    cfg = stats_cfg if stats_cfg is not None else default_stats_config()
    n_planned = len(tuple(planned_seeds))
    if n_planned not in RECOVERY_GATE_BY_PLANNED:
        raise FamilyDefinitionError(f"unsupported planned recovery cell size {n_planned}")
    metric = COMPETITOR_FAMILY_METRICS[kind]
    family_id = COMPETITOR_FAMILY_IDS[kind]
    specs = tuple(
        PairSpec(
            config_id=config_id,
            method_a=main,
            method_b=competitor,
            metric=metric,
            family_id=family_id,
            comparison_role=COMPETITOR_COMPARISON_ROLE,
        )
        for main, competitor in pairs
    )

    matrices: list[PairedSeedMatrix] = []
    raw_pairs: list[PairResult] = []
    for spec in specs:
        if kind == "runtime":
            matrix, pair = _recovery_compare_pair(
                df, spec, cfg, defined=_runtime_defined_frame(df, config_id)
            )
        else:
            matrix, pair = _recovery_compare_pair(df, spec, cfg)
        matrices.append(matrix)
        raw_pairs.append(pair)
    corrected = holm(raw_pairs)

    raw_p = [p.p_uncorrected if p.status == "tested" else None for p in corrected]
    production = [p.p_holm if p.status == "tested" else None for p in corrected]
    manual, differences, holm_ok = independent_holm_check(raw_p, production)
    confirmatory = config_id in RECOVERY_CONFIRMATORY_CONFIG_IDS
    stats_columns = (
        S9_RECOVERY_MECHANISM_STATISTICS_COLUMNS
        if kind == "mechanism"
        else S9_RECOVERY_RUNTIME_STATISTICS_COLUMNS
    )
    holm_columns = (
        S9_RECOVERY_MECHANISM_HOLM_CHECK_COLUMNS
        if kind == "mechanism"
        else S9_RECOVERY_RUNTIME_HOLM_CHECK_COLUMNS
    )

    stats_rows: list[dict[str, Any]] = []
    holm_rows: list[dict[str, Any]] = []
    for index, (spec, matrix, pair) in enumerate(zip(specs, matrices, corrected)):
        gate_a = _gate_for_method(df, config_id, spec.method_a, reliability=reliability, n_planned=n_planned)
        gate_b = _gate_for_method(df, config_id, spec.method_b, reliability=reliability, n_planned=n_planned)
        base = _recovery_stats_row(
            spec,
            matrix,
            pair,
            resolved_a=_resolved_method_id(df, config_id, spec.method_a),
            resolved_b=_resolved_method_id(df, config_id, spec.method_b),
            gate_a=gate_a,
            gate_b=gate_b,
            stats_cfg=cfg,
        )
        row = {column: base.get(column) for column in stats_columns}
        row["defined_seeds_competitor"] = base["defined_seeds_comparator"]
        row["gate_competitor"] = base["gate_comparator"]
        mean_diff = _finite_or_none(base.get("mean_diff"))
        p_holm = _finite_or_none(base.get("p_holm"))
        tested = base.get("status") == "tested"
        reasons: list[str] = []
        if not tested:
            reasons.append(f"pair_{base.get('status')}")
        if not confirmatory:
            reasons.append("development_or_exploratory_config")
        if kind == "mechanism":
            gates_ok = bool(gate_a.gate_passed) and bool(gate_b.gate_passed)
            if not gate_a.gate_passed:
                reasons.append("gate_main_failed")
            if not gate_b.gate_passed:
                reasons.append("gate_competitor_failed")
            positive = mean_diff is not None and mean_diff > 0.0
            significant = p_holm is not None and p_holm < 0.05
            claim = bool(tested and positive and significant and gates_ok and confirmatory)
            row["pair_claim_allowed"] = claim
            row["undefined_reason"] = ";".join(reasons)
            holm_extra = {
                "gate_main": bool(gate_a.gate_passed),
                "gate_competitor": bool(gate_b.gate_passed),
                "pair_claim_allowed": claim,
            }
        else:
            complete_a, defined_a, n_raw_a = _method_completeness(df, config_id, spec.method_a, planned_seeds)
            complete_b, defined_b, n_raw_b = _method_completeness(df, config_id, spec.method_b, planned_seeds)
            fail_a, to_a = _failure_counts_for(failures, config_id, spec.method_a)
            fail_b, to_b = _failure_counts_for(failures, config_id, spec.method_b)
            if not complete_a:
                reasons.append("raw_incomplete_main")
            if not complete_b:
                reasons.append("raw_incomplete_competitor")
            if not defined_a:
                reasons.append("runtime_undefined_main")
            if not defined_b:
                reasons.append("runtime_undefined_competitor")
            negative = mean_diff is not None and mean_diff < 0.0
            significant = p_holm is not None and p_holm < 0.05
            claim = bool(
                tested and negative and significant and complete_a and complete_b
                and defined_a and defined_b and confirmatory
            )
            row.update(
                {
                    "raw_complete_main": complete_a,
                    "raw_complete_competitor": complete_b,
                    "runtime_defined_main": defined_a,
                    "runtime_defined_competitor": defined_b,
                    "failures_main": fail_a,
                    "failures_competitor": fail_b,
                    "n_raw_main": n_raw_a,
                    "n_raw_competitor": n_raw_b,
                    "n_timeouts_main": to_a,
                    "n_timeouts_competitor": to_b,
                    "complete_200_main": complete_a,
                    "complete_200_competitor": complete_b,
                    "runtime_claim_allowed": claim,
                    "undefined_reason": ";".join(reasons),
                }
            )
            holm_extra = {
                "raw_complete_main": complete_a,
                "raw_complete_competitor": complete_b,
                "runtime_defined_main": defined_a,
                "runtime_defined_competitor": defined_b,
                "failures_main": fail_a,
                "failures_competitor": fail_b,
                "runtime_claim_allowed": claim,
            }
        stats_rows.append(row)

        # Independent contributing-seed check: seeds where both values are finite.
        defined = (
            _runtime_defined_frame(df, config_id)
            if kind == "runtime"
            else recovery_defined_frame(df, config_id, metric=metric)
        )
        by_method = {
            method: {
                int(r["seed"])
                for r in defined[defined["method"] == method].to_dict(orient="records")
                if math.isfinite(float(r["__defined_value"]))
            }
            for method in (spec.method_a, spec.method_b)
        }
        expected_seeds = tuple(sorted(by_method[spec.method_a] & by_method[spec.method_b]))
        holm_rows.append(
            {
                "family_id": family_id,
                "config_id": config_id,
                "comparison_role": COMPETITOR_COMPARISON_ROLE,
                "raw_method_pair": spec.raw_method_pair,
                "resolved_method_pair": row["resolved_method_pair"],
                "method_pair": spec.raw_method_pair,
                "p_uncorrected": raw_p[index],
                "p_holm_statsmodels": production[index],
                "p_holm_manual": manual[index],
                "abs_difference": differences[index],
                "tolerance": HOLM_TOLERANCE,
                "paired_seed_set_hash": matrix.paired_seed_set_hash,
                "n_paired": int(matrix.n),
                "seed_set_check_passed": tuple(matrix.seeds) == expected_seeds,
                "check_passed": bool(holm_ok),
                **holm_extra,
            }
        )

    if kind == "mechanism":
        family_wide = bool(
            len(stats_rows) == len(pairs)
            and all(bool(row["pair_claim_allowed"]) for row in stats_rows)
        )
        for row, holm_row in zip(stats_rows, holm_rows):
            row["family_wide_claim_allowed"] = family_wide
            holm_row["family_wide_claim_allowed"] = family_wide
    else:
        family_wide = bool(all(bool(row["runtime_claim_allowed"]) for row in stats_rows))
    stats = pd.DataFrame.from_records(stats_rows, columns=list(stats_columns))
    holm_check = pd.DataFrame.from_records(holm_rows, columns=list(holm_columns))
    return CompetitorFamilyResult(
        kind=kind,
        family_id=family_id,
        config_id=config_id,
        specs=specs,
        stats=stats,
        holm_check=holm_check,
        family_wide_claim_allowed=family_wide,
        stats_config=cfg,
    )


def write_competitor_family_outputs(
    result: RecoveryAnalysisResult,
    output_dir: str | Path,
    *,
    sources: Sequence[Any] = (),
    seeds: Sequence[int] = RECOVERY_SEEDS,
) -> dict[str, Path]:
    """Write mechanism/runtime statistics and Holm checks (when present)."""

    out = Path(output_dir)
    written: dict[str, Path] = {}
    for kind, family in (
        ("mechanism", result.mechanism_family),
        ("runtime", result.runtime_family),
    ):
        if family is None:
            continue
        written[f"{kind}"] = _write_recovery_frame(
            out / f"s9r_recovery_{kind}_stats.csv",
            family.stats,
            family_id=family.family_id,
            stats_cfg=family.stats_config,
            sources=sources,
            seeds=seeds,
        )
        written[f"{kind}_holm_check"] = _write_recovery_frame(
            out / f"s9r_recovery_{kind}_holm_check.csv",
            family.holm_check,
            family_id=family.family_id,
            stats_cfg=family.stats_config,
            sources=sources,
            seeds=seeds,
        )
    return written
