"""S9 static confirmatory families and independent statistical audits.

This module implements the family/statistics portion of the S9 static
analysis (task 7).  It deliberately does **not** call the generic v3
``run_stats_over_raw_csvs`` orchestration: a primary S9 family is exactly two
pre-registered paired comparisons, so pooling every method/metric in a raw
file would contaminate the family.

Frozen statistics are reused, not redefined:

* per-seed differences are rounded to 6 decimals;
* the two-sided Wilcoxon signed-rank test uses ``zero_method="wilcox"``;
* BCa intervals use 9,999 resamples and the frozen RNG seeds;
* production Holm adjustment uses
  ``statsmodels.stats.multitest.multipletests(method="holm")`` through
  :func:`evaluation.stats.holm`.

Family definitions are supplied only here:

* candidate primary: ``S9-Static-Main - B3-repair`` at
  ``S9C_STATIC_500x10`` and ``S9C_STATIC_250x25``;
* fallback primary: ``S9-Static-Main (resolved B3-repair) - Proposed`` at the
  same two sizes;
* every other comparison is secondary/descriptive.

Before analysis, ``(config_id, method, seed)`` must be unique.  Duplicate raw
keys are a schema failure, never an extra replication, and are never averaged
away by ``reduce_replications`` or hidden by a pivot.  The contributing paired
seed set is rebuilt independently of :func:`evaluation.stats._paired_matrix`
(ascending seed order, NaN filtering, and pivot-compatible all-NaN row
handling), hashed, and checked against the exact 1400-1499 confirmatory set.

The Holm audit is a second code path: it applies the manual step-down formula
to the *available* family p-values and requires agreement with statsmodels to
within ``1e-15``.  Adding baseline rows to the raw CSV cannot change family
membership because only the pre-registered methods/configs are selected.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import DegenerateDataWarning

from evaluation.manifest import write_manifest
from evaluation.s9.config import (
    CONFIRMATORY_SEEDS,
    FROZEN_STATS,
    S9ConfigError,
    load_stats,
    verify_frozen_stats,
)
from evaluation.s9.schemas import (
    S9_STATISTICS_COLUMNS,
    is_blank,
)
from evaluation.s9.seed_guard import paired_seed_set_hash, seed_set_hash
from evaluation.stats import (
    PairResult,
    StatsConfig,
    compare_unadjusted,
    holm,
)

__all__ = [
    # Errors
    "AnalysisError",
    "S9AnalysisError",
    "AnalysisSchemaError",
    "DuplicateRawKeyError",
    "FamilyDefinitionError",
    # Constants / family specs
    "STATIC_PRIMARY_CONFIG_IDS",
    "STATIC_PRIMARY_SIZES",
    "STATIC_PRIMARY_METRIC",
    "PRIMARY_STATIC_PAIRS",
    "FALLBACK_STATIC_PAIRS",
    "FALLBACK_RESOLVED_PAIRS",
    "STATIC_HOLM_CHECK_COLUMNS",
    "S9_STATIC_HOLM_CHECK_COLUMNS",
    "HOLM_TOLERANCE",
    "PRIMARY_FAILURE_TYPES",
    "REASON_ALL_ZERO",
    "REASON_INSUFFICIENT",
    "REASON_BCA_UNDEFINED",
    "FROZEN_STATS_CONFIG",
    "STATIC_FAMILY_DEFINITIONS",
    "RECOVERY_FAMILY_DEFINITIONS",
    # Stats settings
    "default_stats_config",
    "frozen_stats_config",
    # Key / pairing audits
    "assert_unique_raw_keys",
    "reject_duplicate_raw_keys",
    "paired_seed_matrix",
    "independent_paired_seed_matrix",
    "paired_seed_set_hash",
    "seed_set_hash",
    "compute_paired_seed_hash",
    "paired_seed_hash",
    "exact_seed_set",
    "full_100_seed_rule",
    "full_seed_rule",
    # Manual Holm audit
    "manual_holm_adjustments",
    "manual_holm",
    "independent_holm_check",
    # Family builders
    "static_primary_pairs",
    "fallback_primary_pairs",
    "fallback_resolved_pairs",
    "static_family_specs",
    "build_static_primary_family",
    "build_primary_family",
    "build_fallback_family",
    "build_static_secondary_stats",
    "analyze_static",
    "run_static_analysis",
    "static_success_rule",
    "static_improvement_claim",
    "write_static_analysis",
    # Result types
    "PairSpec",
    "PairedSeedMatrix",
    "StaticFamilyResult",
    "StaticAnalysisResult",
]

STATIC_PRIMARY_CONFIG_IDS: tuple[str, ...] = (
    "S9C_STATIC_500x10",
    "S9C_STATIC_250x25",
)
STATIC_PRIMARY_SIZES: tuple[tuple[str, int, int], ...] = (
    ("S9C_STATIC_500x10", 500, 10),
    ("S9C_STATIC_250x25", 250, 25),
)
STATIC_PRIMARY_METRIC = "formation_rate"

#: Pre-registered pair tuples (config_id, method_a, method_b) with the stable
#: S9 alias.  ``method_a`` is the minuend in both families.
PRIMARY_STATIC_PAIRS: tuple[tuple[str, str, str], ...] = tuple(
    (config_id, "S9-Static-Main", "B3-repair")
    for config_id in STATIC_PRIMARY_CONFIG_IDS
)
FALLBACK_STATIC_PAIRS: tuple[tuple[str, str, str], ...] = tuple(
    (config_id, "S9-Static-Main", "Proposed")
    for config_id in STATIC_PRIMARY_CONFIG_IDS
)
FALLBACK_RESOLVED_PAIRS: tuple[tuple[str, str, str], ...] = tuple(
    (config_id, "B3-repair", "Proposed")
    for config_id in STATIC_PRIMARY_CONFIG_IDS
)

#: Independent Holm audit columns.  The order follows the design exactly.
STATIC_HOLM_CHECK_COLUMNS: tuple[str, ...] = (
    "family_id",
    "config_id",
    "method_pair",
    "p_uncorrected",
    "p_holm_statsmodels",
    "p_holm_manual",
    "abs_difference",
    "tolerance",
    "check_passed",
    "paired_seed_set_hash",
    "n_paired",
    "paired_seed_set_exact",
    "primary_failure_count",
    "full_100_seed_rule_met",
    "seed_set_check_passed",
)
S9_STATIC_HOLM_CHECK_COLUMNS = STATIC_HOLM_CHECK_COLUMNS

HOLM_TOLERANCE = 1e-15

#: Failure types that count against a primary method.  B5 ``solver_failed``
#: is not a primary static method failure; the primary pairs contain no B5.
PRIMARY_FAILURE_TYPES: frozenset[str] = frozenset(
    {"error", "timeout", "constraint_violation"}
)

REASON_ALL_ZERO = "all_zero_differences"
REASON_INSUFFICIENT = "insufficient_data"
REASON_BCA_UNDEFINED = "bca_endpoint_undefined"

#: Frozen statistics loaded from the S9 copy, which is test-verified equal to
#: ``evaluation/configs/stats.toml``.
FROZEN_STATS_CONFIG = StatsConfig(**FROZEN_STATS["stats"])

STATIC_FAMILY_DEFINITIONS: dict[str, str] = {
    "S9_PRIMARY_STATIC": (
        "S9-Static-Main - B3-repair at S9C_STATIC_500x10 and "
        "S9C_STATIC_250x25, formation_rate, paired by seed"
    ),
    "S9_FALLBACK_STATIC": (
        "S9-Static-Main (resolved B3-repair) - Proposed at "
        "S9C_STATIC_500x10 and S9C_STATIC_250x25, formation_rate, "
        "paired by seed"
    ),
}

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


class S9AnalysisError(ValueError):
    """Base class for S9 analysis failures."""


AnalysisError = S9AnalysisError


class AnalysisSchemaError(S9AnalysisError):
    """A raw/analysis input violates the S9 schema."""


class DuplicateRawKeyError(S9AnalysisError):
    """Duplicate ``(config_id, method, seed)`` raw keys."""


class FamilyDefinitionError(S9AnalysisError):
    """A requested family is not one of the pre-registered S9 families."""


# ---------------------------------------------------------------------------
# Frozen stats settings
# ---------------------------------------------------------------------------
def default_stats_config() -> StatsConfig:
    """Return the frozen S9 statistics settings after verifying the copy.

    The S9 ``stats.toml`` is a byte-for-byte copy of the frozen v3 values.
    Loading it through the S9 config module keeps the analysis on the frozen
    path; a mismatch is refused rather than silently changing a test.
    """

    try:
        verify_frozen_stats()
        raw = load_stats()
    except S9ConfigError:
        raise
    values = raw.get("stats")
    if not isinstance(values, Mapping):
        raise S9ConfigError("S9 stats config has no [stats] table")
    if dict(values) != dict(FROZEN_STATS["stats"]):
        raise S9ConfigError("S9 stats values differ from the frozen settings")
    return StatsConfig(**dict(values))


frozen_stats_config = default_stats_config


# ---------------------------------------------------------------------------
# Raw-key and independent paired-seed audits
# ---------------------------------------------------------------------------
def _resolve_config_column(df: pd.DataFrame, config_col: str) -> str:
    if config_col in df.columns:
        return config_col
    if config_col == "config_id" and "configuration" in df.columns:
        return "configuration"
    raise AnalysisSchemaError(
        f"raw frame has no {config_col!r} column; columns={list(df.columns)!r}"
    )


def assert_unique_raw_keys(
    df: pd.DataFrame,
    *,
    config_col: str = "config_id",
    method_col: str = "method",
    seed_col: str = "seed",
) -> bool:
    """Reject duplicate ``(config_id, method, seed)`` keys before analysis.

    The check is intentionally performed on the raw frame before any pivot or
    reduction.  A duplicate is a schema failure, not an extra replication.
    """

    config_col = _resolve_config_column(df, config_col)
    missing = [
        column
        for column in (config_col, method_col, seed_col)
        if column not in df.columns
    ]
    if missing:
        raise AnalysisSchemaError(f"raw frame is missing key columns: {missing}")
    keys = df[[config_col, method_col, seed_col]]
    if keys.isnull().any(axis=None):
        raise AnalysisSchemaError("raw key columns contain null values")
    duplicate_mask = keys.duplicated(keep=False)
    if bool(duplicate_mask.any()):
        duplicates = (
            keys.loc[duplicate_mask]
            .drop_duplicates()
            .head(10)
            .to_records(index=False)
            .tolist()
        )
        raise DuplicateRawKeyError(
            "duplicate (config_id, method, seed) raw key(s): "
            f"{duplicates}; n_duplicate_rows={int(duplicate_mask.sum())}"
        )
    return True


reject_duplicate_raw_keys = assert_unique_raw_keys


@dataclass(frozen=True)
class PairedSeedMatrix:
    """The independently reconstructed paired seed set and values."""

    config_id: str
    metric: str
    method_a: str
    method_b: str
    seeds: tuple[int, ...]
    values_a: np.ndarray
    values_b: np.ndarray
    n: int
    seeds_excluded: int
    total_seeds: int

    @property
    def a(self) -> np.ndarray:
        return self.values_a

    @property
    def b(self) -> np.ndarray:
        return self.values_b

    @property
    def paired_seed_set_hash(self) -> str:
        return paired_seed_set_hash(self.seeds)

    def rounded_differences(self, decimals: int = 6) -> np.ndarray:
        return np.round(self.values_a - self.values_b, decimals)


def paired_seed_matrix(
    df: pd.DataFrame,
    config_id: str,
    method_a: str,
    method_b: str,
    metric: str,
    *,
    config_col: str = "config_id",
    method_col: str = "method",
    seed_col: str = "seed",
    value_col: str | None = None,
) -> PairedSeedMatrix:
    """Independently reproduce ``_paired_matrix`` NaN filtering and ordering.

    This is a separate implementation from
    :func:`evaluation.stats._paired_matrix`.  It uses an outer seed join and
    explicit NaN masks rather than the v3 pivot helper, then applies the same
    observable rules:

    * seeds are ordered ascending;
    * a seed whose value is NaN for either method is excluded;
    * a seed that is NaN for *both* methods is absent from the pivot and is
      therefore not counted in ``total_seeds`` (the pivot's all-NaN row drop);
    * if a method is absent entirely, its seeds are excluded because the
      missing column is NaN.

    Duplicate ``(config_id, method, seed)`` rows are rejected first so an
    outer join can never multiply rows or silently average them.
    """

    config_col = _resolve_config_column(df, config_col)
    value_col = metric if value_col is None else value_col
    if metric not in df.columns:
        raise AnalysisSchemaError(f"metric column {metric!r} is absent")
    if value_col not in df.columns:
        raise AnalysisSchemaError(f"value column {value_col!r} is absent")

    sub = df[df[config_col] == config_id]
    if sub.empty:
        return PairedSeedMatrix(
            config_id=config_id,
            metric=metric,
            method_a=method_a,
            method_b=method_b,
            seeds=(),
            values_a=np.asarray([], dtype=float),
            values_b=np.asarray([], dtype=float),
            n=0,
            seeds_excluded=0,
            total_seeds=0,
        )

    key_cols = [config_col, method_col, seed_col]
    if sub.duplicated(key_cols, keep=False).any():
        raise DuplicateRawKeyError(
            f"duplicate raw keys in paired matrix for {config_id!r}"
        )

    left = sub[sub[method_col] == method_a][[seed_col, value_col]].rename(
        columns={seed_col: "seed", value_col: "__a"}
    )
    right = sub[sub[method_col] == method_b][[seed_col, value_col]].rename(
        columns={seed_col: "seed", value_col: "__b"}
    )
    wide = left.merge(right, on="seed", how="outer", sort=False)
    wide = wide.sort_values("seed", kind="mergesort").reset_index(drop=True)

    a_values = pd.to_numeric(wide["__a"], errors="coerce").to_numpy(dtype=float)
    b_values = pd.to_numeric(wide["__b"], errors="coerce").to_numpy(dtype=float)
    a_missing = np.isnan(a_values)
    b_missing = np.isnan(b_values)

    # pandas pivot_table(dropna=True) drops rows that are entirely NaN before
    # _paired_matrix counts them.  Reproduce that observable total here.
    both_missing = a_missing & b_missing
    total_seeds = int((~both_missing).sum())
    keep = ~a_missing & ~b_missing

    seeds = tuple(int(seed) for seed in wide.loc[keep, "seed"].tolist())
    kept_a = a_values[keep]
    kept_b = b_values[keep]
    n = len(seeds)
    return PairedSeedMatrix(
        config_id=config_id,
        metric=metric,
        method_a=method_a,
        method_b=method_b,
        seeds=seeds,
        values_a=kept_a,
        values_b=kept_b,
        n=n,
        seeds_excluded=total_seeds - n,
        total_seeds=total_seeds,
    )


independent_paired_seed_matrix = paired_seed_matrix


def exact_seed_set(
    seeds: Sequence[int], expected_seeds: Sequence[int] = CONFIRMATORY_SEEDS
) -> bool:
    """True only when ``seeds`` is exactly the configured seed set."""

    expected = tuple(sorted(int(seed) for seed in expected_seeds))
    actual = tuple(sorted(int(seed) for seed in seeds))
    return actual == expected


def full_100_seed_rule(
    seeds: Sequence[int],
    primary_failure_count: int,
    *,
    expected_seeds: Sequence[int] = CONFIRMATORY_SEEDS,
) -> bool:
    """The static full-seed rule: exact 1400-1499, n=100, zero failures."""

    return bool(
        len(expected_seeds) == 100
        and len(seeds) == 100
        and exact_seed_set(seeds, expected_seeds)
        and int(primary_failure_count) == 0
    )


# ---------------------------------------------------------------------------
# Independent manual Holm step-down
# ---------------------------------------------------------------------------
def manual_holm_adjustments(
    p_values: Sequence[float | None],
) -> list[float | None]:
    """Manual Holm step-down over the available p-values.

    For sorted available p-values ``p_(1) <= ... <= p_(m)``::

        adjusted_(i) = min(1, max_{j <= i} ((m - j + 1) * p_(j)))

    The result is mapped back to the input positions.  ``None`` and non-finite
    entries are not available p-values and receive ``None``; importantly they
    do not increase ``m``.  This is a separate code path from
    :func:`evaluation.stats.holm` and is used only for the independent audit.
    """

    available: list[tuple[int, float]] = []
    for index, value in enumerate(p_values):
        if value is None:
            continue
        as_float = float(value)
        if not math.isfinite(as_float):
            continue
        available.append((index, as_float))

    adjusted: list[float | None] = [None] * len(p_values)
    m = len(available)
    if m == 0:
        return adjusted

    ordered = sorted(available, key=lambda item: item[1])
    running = 0.0
    for rank, (original_index, p_value) in enumerate(ordered):
        scaled = (m - rank) * p_value
        scaled = min(1.0, scaled)
        running = max(running, scaled)
        adjusted[original_index] = float(running)
    return adjusted


manual_holm = manual_holm_adjustments


def independent_holm_check(
    p_values: Sequence[float | None],
    statsmodels_adjusted: Sequence[float | None],
    *,
    tolerance: float = HOLM_TOLERANCE,
) -> tuple[list[float | None], list[float | None], bool]:
    """Compare the manual step-down with the production statsmodels result.

    Returns ``(manual, absolute_differences, all_passed)``.  Untested family
    members are checked for consistent absence in both implementations.
    """

    if len(p_values) != len(statsmodels_adjusted):
        raise AnalysisSchemaError("Holm audit inputs have different lengths")
    manual = manual_holm_adjustments(p_values)
    differences: list[float | None] = []
    passed = True
    for raw_p, production, manual_p in zip(p_values, statsmodels_adjusted, manual):
        if raw_p is None or not math.isfinite(float(raw_p)):
            differences.append(None)
            if production is not None or manual_p is not None:
                passed = False
            continue
        if production is None or manual_p is None:
            differences.append(None)
            passed = False
            continue
        difference = abs(float(production) - float(manual_p))
        differences.append(difference)
        if not difference <= tolerance:
            passed = False
    return manual, differences, passed


# ---------------------------------------------------------------------------
# Pair specifications and result containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PairSpec:
    """One pre-registered paired comparison."""

    config_id: str
    method_a: str
    method_b: str
    metric: str
    family_id: str
    comparison_role: str = "primary"

    @property
    def raw_method_pair(self) -> str:
        return f"{self.method_a} vs {self.method_b}"

    @property
    def methods(self) -> tuple[str, str]:
        return (self.method_a, self.method_b)


@dataclass
class StaticFamilyResult:
    """Primary static family rows, pair results, and the independent audit."""

    family_id: str
    selection_path: str
    selected_id: str
    specs: tuple[PairSpec, ...]
    pair_results: tuple[PairResult, ...]
    matrices: tuple[PairedSeedMatrix, ...]
    primary: pd.DataFrame
    holm_check: pd.DataFrame
    primary_failure_counts: dict[str, int]
    stats_config: StatsConfig

    @property
    def primary_stats(self) -> pd.DataFrame:
        return self.primary

    @property
    def primary_holm_check(self) -> pd.DataFrame:
        return self.holm_check

    @property
    def stats(self) -> pd.DataFrame:
        return self.primary

    def __len__(self) -> int:
        return len(self.primary)


@dataclass
class StaticAnalysisResult:
    """Complete static analysis result (primary + descriptive secondary)."""

    family_id: str
    selection_path: str
    selected_id: str
    primary: pd.DataFrame
    holm_check: pd.DataFrame
    secondary: pd.DataFrame
    family: StaticFamilyResult
    stats_config: StatsConfig

    @property
    def primary_stats(self) -> pd.DataFrame:
        return self.primary

    @property
    def primary_holm_check(self) -> pd.DataFrame:
        return self.holm_check

    @property
    def secondary_stats(self) -> pd.DataFrame:
        return self.secondary

    @property
    def pair_results(self) -> tuple[PairResult, ...]:
        return self.family.pair_results

    @property
    def matrices(self) -> tuple[PairedSeedMatrix, ...]:
        return self.family.matrices

    @property
    def specs(self) -> tuple[PairSpec, ...]:
        return self.family.specs

    @property
    def improvement_claim(self) -> bool:
        return static_success_rule(self.primary)

    def __len__(self) -> int:
        return len(self.primary)


def static_primary_pairs(
    selected_id: str = "S9-Static-Main",
    selection_path: str = "candidate",
) -> tuple[tuple[str, str, str], ...]:
    """Return exactly the two primary ``(config_id, A, B)`` comparisons."""

    path = selection_path.strip().lower()
    if path == "candidate":
        return tuple(
            (config_id, selected_id, "B3-repair")
            for config_id in STATIC_PRIMARY_CONFIG_IDS
        )
    if path == "fallback":
        return tuple(
            (config_id, selected_id, "Proposed")
            for config_id in STATIC_PRIMARY_CONFIG_IDS
        )
    raise FamilyDefinitionError(
        f"unknown selection_path {selection_path!r}; expected candidate/fallback"
    )


def fallback_primary_pairs(
    selected_id: str = "S9-Static-Main",
) -> tuple[tuple[str, str, str], ...]:
    """The fallback family: exactly B3-repair minus Proposed at two sizes."""

    return static_primary_pairs(selected_id, "fallback")


def fallback_resolved_pairs() -> tuple[tuple[str, str, str], ...]:
    """The fallback family after resolving the stable alias to B3-repair."""

    return FALLBACK_RESOLVED_PAIRS


def static_family_specs(
    selected_id: str = "S9-Static-Main",
    selection_path: str = "candidate",
) -> tuple[PairSpec, ...]:
    """Build the immutable primary-family specifications."""

    path = selection_path.strip().lower()
    family_id = (
        "S9_PRIMARY_STATIC" if path == "candidate" else "S9_FALLBACK_STATIC"
    )
    if path not in {"candidate", "fallback"}:
        raise FamilyDefinitionError(
            f"unknown selection_path {selection_path!r}; expected candidate/fallback"
        )
    return tuple(
        PairSpec(
            config_id=config_id,
            method_a=method_a,
            method_b=method_b,
            metric=STATIC_PRIMARY_METRIC,
            family_id=family_id,
            comparison_role="primary",
        )
        for config_id, method_a, method_b in static_primary_pairs(
            selected_id, path
        )
    )


# ---------------------------------------------------------------------------
# Internal row construction
# ---------------------------------------------------------------------------
def _config_column(df: pd.DataFrame) -> str:
    return _resolve_config_column(df, "config_id")


def _long_for_compare(
    df: pd.DataFrame, config_id: str, metric: str
) -> pd.DataFrame:
    """Long-form input for ``compare_unadjusted`` (one row per seed/method)."""

    config_col = _config_column(df)
    sub = df[df[config_col] == config_id]
    return pd.DataFrame(
        {
            "seed": sub["seed"].to_numpy(),
            "method": sub["method"].to_numpy(),
            "configuration": config_id,
            "metric": metric,
            "value": pd.to_numeric(sub[metric], errors="coerce").to_numpy(
                dtype=float
            ),
        }
    )


def _bca_warning_guard():
    """Suppress known degenerate-BCa warnings from the frozen stats path.

    A constant rank-biserial bootstrap statistic (for example every resample
    has the same sign) makes SciPy's BCa acceleration divide by zero.  The
    frozen ``rank_biserial_ci`` correctly returns ``(None, None)`` for that
    undefined interval; the S9 row then records the blank endpoints and a
    named reason.  Suppressing the warning here keeps ``-W error`` gate runs
    from turning an explicitly reported undefined interval into a crash.
    """

    return warnings.catch_warnings()


def _resolved_method_id(
    df: pd.DataFrame, config_id: str, method_id: str
) -> str:
    if "resolved_method_id" not in df.columns:
        return method_id
    config_col = _config_column(df)
    sub = df[(df[config_col] == config_id) & (df["method"] == method_id)]
    values: list[str] = []
    for value in sub["resolved_method_id"].tolist():
        if is_blank(value):
            continue
        # pandas' nullable scalar pd.NA is not reliably caught by the shared
        # is_blank helper; treat it as a blank resolved id too.
        try:
            if bool(pd.isna(value)):
                continue
        except (TypeError, ValueError):
            pass
        text = str(value)
        if text not in values:
            values.append(text)
    if len(values) > 1:
        raise AnalysisSchemaError(
            f"inconsistent resolved_method_id for {config_id}/{method_id}: {values}"
        )
    return values[0] if values else method_id


def _failure_count(
    failures: pd.DataFrame | None,
    config_id: str,
    methods: Sequence[str],
) -> int:
    """Count primary replication failures/timeouts for the paired methods."""

    if failures is None or len(failures) == 0:
        return 0
    config_col = (
        "config_id"
        if "config_id" in failures.columns
        else "configuration"
        if "configuration" in failures.columns
        else None
    )
    if config_col is None or "method" not in failures.columns:
        return 0
    sub = failures[
        (failures[config_col] == config_id)
        & (failures["method"].isin(tuple(methods)))
    ]
    if "failure_type" in sub.columns:
        sub = sub[
            sub["failure_type"].astype(str).str.strip().str.lower().isin(
                PRIMARY_FAILURE_TYPES
            )
        ]
    return int(len(sub))


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return None
    return as_float if math.isfinite(as_float) else None


def _as_bool(value: Any) -> bool:
    """Parse Python/NumPy/CSV boolean spellings for success-rule gates."""

    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return bool(int(value))
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes"}:
            return True
        if text in {"false", "0", "no", ""}:
            return False
    try:
        return bool(value)
    except (TypeError, ValueError):
        return False


def _win_tie_loss(differences: np.ndarray) -> tuple[int, int, int]:
    if differences.size == 0:
        return (0, 0, 0)
    return (
        int(np.count_nonzero(differences > 0.0)),
        int(np.count_nonzero(differences == 0.0)),
        int(np.count_nonzero(differences < 0.0)),
    )


def _insufficient_pair(
    spec: PairSpec, matrix: PairedSeedMatrix
) -> PairResult:
    """A PairResult-shaped record for the v3 ``insufficient data`` branch."""

    diffs = matrix.rounded_differences()
    return PairResult(
        method_a=spec.method_a,
        method_b=spec.method_b,
        status="insufficient data",
        statistic=None,
        p_uncorrected=None,
        p_holm=None,
        r=float("nan"),
        ci_low=float("nan"),
        ci_high=float("nan"),
        mean_diff=float(np.mean(diffs)) if diffs.size else float("nan"),
        median_diff=float(np.median(diffs)) if diffs.size else float("nan"),
        n=matrix.n,
        r_ci_low=None,
        r_ci_high=None,
        median_ci_low=None,
        median_ci_high=None,
    )


def _compare_pair(
    df: pd.DataFrame,
    spec: PairSpec,
    stats_cfg: StatsConfig,
) -> tuple[PairedSeedMatrix, PairResult]:
    """Independent pairing plus frozen ``compare_unadjusted`` for one pair."""

    matrix = paired_seed_matrix(
        df,
        spec.config_id,
        spec.method_a,
        spec.method_b,
        spec.metric,
    )
    long = _long_for_compare(df, spec.config_id, spec.metric)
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
    if part.n != matrix.n:
        raise AnalysisSchemaError(
            "independent paired seed count does not match compare_unadjusted: "
            f"{spec.config_id} {spec.raw_method_pair}: "
            f"{matrix.n} != {part.n}"
        )
    if part.seeds_excluded != matrix.seeds_excluded:
        raise AnalysisSchemaError(
            "independent NaN filtering does not match _paired_matrix: "
            f"{spec.config_id} {spec.raw_method_pair}: "
            f"{matrix.seeds_excluded} != {part.seeds_excluded}"
        )
    if part.pairs:
        if len(part.pairs) != 1:
            raise AnalysisSchemaError("k=2 comparison must produce one pair")
        pair = part.pairs[0]
    else:
        pair = _insufficient_pair(spec, matrix)
    if pair.n != matrix.n:
        raise AnalysisSchemaError("PairResult.n differs from the paired seed set")
    return matrix, pair


def _interval_reasons(
    status: str,
    ci_low: float | None,
    ci_high: float | None,
    median_low: float | None,
    median_high: float | None,
    r_low: float | None,
    r_high: float | None,
) -> tuple[str, str, str]:
    if status == "insufficient data":
        return (REASON_INSUFFICIENT, REASON_INSUFFICIENT, REASON_INSUFFICIENT)
    if status == "no difference":
        # v3 defines the mean and rank-biserial intervals as [0, 0] but leaves
        # the median interval undefined.
        median_reason = (
            REASON_ALL_ZERO if median_low is None or median_high is None else ""
        )
        return ("", median_reason, "")
    return (
        "" if ci_low is not None and ci_high is not None else REASON_BCA_UNDEFINED,
        (
            ""
            if median_low is not None and median_high is not None
            else REASON_BCA_UNDEFINED
        ),
        "" if r_low is not None and r_high is not None else REASON_BCA_UNDEFINED,
    )


def _statistic_label(status: str, seeds_excluded: int) -> str:
    if status == "no difference":
        return "no_difference"
    if status == "insufficient data":
        return "undefined_seeds" if seeds_excluded > 0 else "insufficient_data"
    if seeds_excluded > 0:
        return "undefined_seeds"
    return ""


def _stats_row(
    spec: PairSpec,
    matrix: PairedSeedMatrix,
    pair: PairResult,
    *,
    resolved_a: str,
    resolved_b: str,
    primary_failure_count: int,
    full_seed_rule_met: bool,
    paired_seed_exact: bool,
    stats_cfg: StatsConfig,
) -> dict[str, Any]:
    """Build one S9 statistics row in the frozen v3-plus-append schema."""

    status = pair.status
    diffs = matrix.rounded_differences(stats_cfg.decimals)
    wins, ties, losses = _win_tie_loss(diffs)

    if status == "insufficient data":
        statistic = None
        p_uncorrected = None
        p_holm = None
        effect_size = None
        effect_type = ""
        ci_low = ci_high = None
        mean_diff = median_diff = None
        r_ci_low = r_ci_high = None
        median_ci_low = median_ci_high = None
    else:
        statistic = _finite_or_none(pair.statistic)
        p_uncorrected = _finite_or_none(pair.p_uncorrected)
        p_holm = _finite_or_none(pair.p_holm)
        effect_size = _finite_or_none(pair.r)
        effect_type = "rank_biserial"
        ci_low = _finite_or_none(pair.ci_low)
        ci_high = _finite_or_none(pair.ci_high)
        mean_diff = _finite_or_none(pair.mean_diff)
        median_diff = _finite_or_none(pair.median_diff)
        r_ci_low = _finite_or_none(pair.r_ci_low)
        r_ci_high = _finite_or_none(pair.r_ci_high)
        median_ci_low = _finite_or_none(pair.median_ci_low)
        median_ci_high = _finite_or_none(pair.median_ci_high)

    mean_reason, median_reason, r_reason = _interval_reasons(
        status,
        ci_low,
        ci_high,
        median_ci_low,
        median_ci_high,
        r_ci_low,
        r_ci_high,
    )

    row: dict[str, Any] = {column: None for column in S9_STATISTICS_COLUMNS}
    row.update(
        {
            # Frozen v3 prefix.
            "configuration": spec.config_id,
            "metric": spec.metric,
            "test": "wilcoxon",
            "method_pair": spec.raw_method_pair,
            "statistic": statistic,
            "p_uncorrected": p_uncorrected,
            "p_holm": p_holm,
            "effect_size": effect_size,
            "effect_type": effect_type,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "mean_diff": mean_diff,
            "median_diff": median_diff,
            "n": int(matrix.n),
            "k": 2,
            "seeds_excluded": int(matrix.seeds_excluded),
            "status": status,
            "aggregation_rule": "mean",
            "reliable": None,
            "p_perm": None,
            "p_used": None,
            "r_ci_low": r_ci_low,
            "r_ci_high": r_ci_high,
            "median_ci_low": median_ci_low,
            "median_ci_high": median_ci_high,
            "statistic_label": _statistic_label(status, matrix.seeds_excluded),
            # S9 append.
            "family_id": spec.family_id,
            "comparison_role": spec.comparison_role,
            "config_id": spec.config_id,
            "raw_method_pair": spec.raw_method_pair,
            "resolved_method_pair": f"{resolved_a} vs {resolved_b}",
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "mean_ci_undefined_reason": mean_reason,
            "median_ci_undefined_reason": median_reason,
            "r_ci_undefined_reason": r_reason,
            "paired_seed_set_hash": matrix.paired_seed_set_hash,
            "paired_seed_set_exact": bool(paired_seed_exact),
            "primary_failure_count": int(primary_failure_count),
            "full_100_seed_rule_met": bool(full_seed_rule_met),
        }
    )
    return row


def _holm_audit_rows(
    specs: Sequence[PairSpec],
    pair_results: Sequence[PairResult],
    matrices: Sequence[PairedSeedMatrix],
    stats_rows: Sequence[Mapping[str, Any]],
    *,
    family_id: str,
    expected_seeds: Sequence[int],
) -> pd.DataFrame:
    """Independent manual-Holm and contributing-seed audit."""

    raw_p = [
        pair.p_uncorrected if pair.status == "tested" else None
        for pair in pair_results
    ]
    production = [
        pair.p_holm if pair.status == "tested" else None
        for pair in pair_results
    ]
    manual, differences, holm_passed = independent_holm_check(raw_p, production)
    expected_hash = paired_seed_set_hash(expected_seeds)

    rows: list[dict[str, Any]] = []
    for index, (spec, matrix, stats_row) in enumerate(
        zip(specs, matrices, stats_rows)
    ):
        exact = exact_seed_set(matrix.seeds, expected_seeds)
        n_paired = int(matrix.n)
        primary_failure_count = int(stats_row["primary_failure_count"])
        full_rule = bool(stats_row["full_100_seed_rule_met"])
        recomputed_full = full_100_seed_rule(
            matrix.seeds,
            primary_failure_count,
            expected_seeds=expected_seeds,
        )
        seed_set_check = bool(
            exact
            and matrix.paired_seed_set_hash == expected_hash
            and n_paired == 100
            and recomputed_full
            and full_rule == recomputed_full
            and stats_row["paired_seed_set_hash"] == expected_hash
            and int(stats_row["n"]) == n_paired
            and bool(stats_row["paired_seed_set_exact"]) == exact
        )
        row_passed = bool(holm_passed)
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
                "check_passed": row_passed,
                "paired_seed_set_hash": matrix.paired_seed_set_hash,
                "n_paired": n_paired,
                "paired_seed_set_exact": exact,
                "primary_failure_count": primary_failure_count,
                "full_100_seed_rule_met": recomputed_full,
                "seed_set_check_passed": seed_set_check,
            }
        )
    return pd.DataFrame.from_records(rows, columns=list(STATIC_HOLM_CHECK_COLUMNS))


# ---------------------------------------------------------------------------
# Public family builders
# ---------------------------------------------------------------------------
def build_static_primary_family(
    df: pd.DataFrame,
    *,
    selected_id: str = "S9-Static-Main",
    selection_path: str = "candidate",
    failures: pd.DataFrame | None = None,
    stats_cfg: StatsConfig | None = None,
    expected_seeds: Sequence[int] = CONFIRMATORY_SEEDS,
) -> StaticFamilyResult:
    """Build exactly the two primary static comparisons.

    Additional baselines/methods in ``df`` are ignored by the primary family.
    """

    assert_unique_raw_keys(df)
    cfg = stats_cfg if stats_cfg is not None else default_stats_config()
    specs = static_family_specs(selected_id, selection_path)

    matrices: list[PairedSeedMatrix] = []
    raw_pairs: list[PairResult] = []
    for spec in specs:
        matrix, pair = _compare_pair(df, spec, cfg)
        matrices.append(matrix)
        raw_pairs.append(pair)

    # Holm is applied to exactly these family members.  ``holm`` excludes
    # all-zero/insufficient rows and never multiplies a lone p-value by two.
    corrected = holm(raw_pairs)

    stats_rows: list[dict[str, Any]] = []
    failure_counts: dict[str, int] = {}
    for spec, matrix, pair in zip(specs, matrices, corrected):
        resolved_a = _resolved_method_id(df, spec.config_id, spec.method_a)
        resolved_b = _resolved_method_id(df, spec.config_id, spec.method_b)
        failure_count = _failure_count(failures, spec.config_id, spec.methods)
        failure_counts[spec.config_id] = failure_count
        exact = exact_seed_set(matrix.seeds, expected_seeds)
        full_rule = full_100_seed_rule(
            matrix.seeds,
            failure_count,
            expected_seeds=expected_seeds,
        )
        stats_rows.append(
            _stats_row(
                spec,
                matrix,
                pair,
                resolved_a=resolved_a,
                resolved_b=resolved_b,
                primary_failure_count=failure_count,
                full_seed_rule_met=full_rule,
                paired_seed_exact=exact,
                stats_cfg=cfg,
            )
        )

    primary = pd.DataFrame.from_records(
        stats_rows, columns=list(S9_STATISTICS_COLUMNS)
    )
    holm_check = _holm_audit_rows(
        specs,
        corrected,
        matrices,
        stats_rows,
        family_id=specs[0].family_id,
        expected_seeds=expected_seeds,
    )
    return StaticFamilyResult(
        family_id=specs[0].family_id,
        selection_path=selection_path.strip().lower(),
        selected_id=selected_id,
        specs=specs,
        pair_results=tuple(corrected),
        matrices=tuple(matrices),
        primary=primary,
        holm_check=holm_check,
        primary_failure_counts=failure_counts,
        stats_config=cfg,
    )


def build_static_secondary_stats(
    df: pd.DataFrame,
    *,
    selected_id: str = "S9-Static-Main",
    stats_cfg: StatsConfig | None = None,
) -> pd.DataFrame:
    """Build secondary/descriptive rows for every non-primary comparison.

    These rows carry ``family_id=S9_SECONDARY_DESCRIPTIVE`` and no
    confirmatory Holm claim.  They never enter either primary family.
    """

    assert_unique_raw_keys(df)
    cfg = stats_cfg if stats_cfg is not None else default_stats_config()
    config_col = _config_column(df)
    rows: list[dict[str, Any]] = []
    metrics = (
        "formation_rate",
        "quality",
        "fill_rate",
        "runtime_s",
    )

    for config_id in STATIC_PRIMARY_CONFIG_IDS:
        sub = df[df[config_col] == config_id]
        if sub.empty:
            continue
        methods = tuple(dict.fromkeys(sub["method"].astype(str).tolist()))
        comparators = tuple(m for m in methods if m != selected_id)
        for comparator in comparators:
            for metric in metrics:
                if metric not in df.columns:
                    continue
                spec = PairSpec(
                    config_id=config_id,
                    method_a=selected_id,
                    method_b=comparator,
                    metric=metric,
                    family_id="S9_SECONDARY_DESCRIPTIVE",
                    comparison_role="secondary_descriptive",
                )
                matrix, pair = _compare_pair(df, spec, cfg)
                resolved_a = _resolved_method_id(
                    df, config_id, selected_id
                )
                resolved_b = _resolved_method_id(df, config_id, comparator)
                rows.append(
                    _stats_row(
                        spec,
                        matrix,
                        pair,
                        resolved_a=resolved_a,
                        resolved_b=resolved_b,
                        primary_failure_count=0,
                        full_seed_rule_met=False,
                        paired_seed_exact=exact_seed_set(
                            matrix.seeds, CONFIRMATORY_SEEDS
                        ),
                        stats_cfg=cfg,
                    )
                )
    return pd.DataFrame.from_records(rows, columns=list(S9_STATISTICS_COLUMNS))


def analyze_static(
    df: pd.DataFrame,
    *,
    selected_id: str = "S9-Static-Main",
    selection_path: str = "candidate",
    failures: pd.DataFrame | None = None,
    stats_cfg: StatsConfig | None = None,
    expected_seeds: Sequence[int] = CONFIRMATORY_SEEDS,
    include_secondary: bool = True,
) -> StaticAnalysisResult:
    """Run the S9 static family analysis on a raw frame."""

    assert_unique_raw_keys(df)
    family = build_static_primary_family(
        df,
        selected_id=selected_id,
        selection_path=selection_path,
        failures=failures,
        stats_cfg=stats_cfg,
        expected_seeds=expected_seeds,
    )
    secondary = (
        build_static_secondary_stats(
            df, selected_id=selected_id, stats_cfg=stats_cfg
        )
        if include_secondary
        else pd.DataFrame.from_records([], columns=list(S9_STATISTICS_COLUMNS))
    )
    return StaticAnalysisResult(
        family_id=family.family_id,
        selection_path=family.selection_path,
        selected_id=selected_id,
        primary=family.primary,
        holm_check=family.holm_check,
        secondary=secondary,
        family=family,
        stats_config=family.stats_config,
    )


run_static_analysis = analyze_static

# Compatibility aliases for callers that use the shorter family names.
build_primary_family = build_static_primary_family
build_fallback_family = build_static_primary_family
compute_paired_seed_hash = paired_seed_set_hash
paired_seed_hash = paired_seed_set_hash
full_seed_rule = full_100_seed_rule


# ---------------------------------------------------------------------------
# Success rule and output writers
# ---------------------------------------------------------------------------
def _row_undefined_reconciled(row: Mapping[str, Any]) -> bool:
    """True when every blank interval endpoint has a named reason."""

    for value_key, reason_key in (
        ("ci_low", "mean_ci_undefined_reason"),
        ("ci_high", "mean_ci_undefined_reason"),
        ("median_ci_low", "median_ci_undefined_reason"),
        ("median_ci_high", "median_ci_undefined_reason"),
        ("r_ci_low", "r_ci_undefined_reason"),
        ("r_ci_high", "r_ci_undefined_reason"),
    ):
        value = row.get(value_key)
        if _finite_or_none(value) is None:
            reason = row.get(reason_key)
            if reason is None or str(reason) == "":
                return False
    return True


def static_success_rule(
    primary_stats: pd.DataFrame | Sequence[Mapping[str, Any]],
) -> bool:
    """Evaluate the R9.7 static improvement rule on primary rows.

    Both sizes must have a strictly positive mean paired difference, a
    Holm-adjusted ``p < 0.05``, the exact 100-seed set with no primary
    failures/timeouts, and no unreconciled undefined primary value.
    """

    if hasattr(primary_stats, "primary"):
        primary_stats = primary_stats.primary
    elif hasattr(primary_stats, "primary_stats"):
        primary_stats = primary_stats.primary_stats

    if isinstance(primary_stats, pd.DataFrame):
        if len(primary_stats) != 2:
            return False
        rows = primary_stats.to_dict(orient="records")
    else:
        rows = list(primary_stats)
        if len(rows) != 2:
            return False

    for row in rows:
        status = row.get("status")
        mean_diff = _finite_or_none(row.get("mean_diff"))
        p_holm = _finite_or_none(row.get("p_holm"))
        n = row.get("n")
        if status != "tested":
            return False
        if mean_diff is None or not mean_diff > 0.0:
            return False
        if p_holm is None or not p_holm < 0.05:
            return False
        if n != 100:
            return False
        if not _as_bool(row.get("paired_seed_set_exact")):
            return False
        if not _as_bool(row.get("full_100_seed_rule_met")):
            return False
        if int(row.get("primary_failure_count") or 0) != 0:
            return False
        if not _row_undefined_reconciled(row):
            return False
    return True


static_improvement_claim = static_success_rule


def _analysis_script_hashes() -> dict[str, str]:
    here = Path(__file__).resolve()
    return {
        str(here.relative_to(here.parents[2])): hashlib.sha256(
            here.read_bytes()
        ).hexdigest()
    }


def _write_analysis_frame(
    path: Path,
    frame: pd.DataFrame,
    *,
    family_id: str,
    stats_cfg: StatsConfig,
    sources: Sequence[Any] = (),
    seed_range: Sequence[int] = CONFIRMATORY_SEEDS,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    payload: dict[str, Any] = {
        "family_id": family_id,
        "family_definitions": {
            **STATIC_FAMILY_DEFINITIONS,
            **RECOVERY_FAMILY_DEFINITIONS,
        },
        "analysis_script_sha256": _analysis_script_hashes(),
        "source_csv": [str(source) for source in sources],
        "row_filter": "unique (config_id, method, seed); primary family only",
        "derivation": (
            "evaluation.stats.compare_unadjusted + evaluation.stats.holm; "
            "independent manual Holm step-down and independent paired seed set"
        ),
    }
    if extra:
        payload.update(dict(extra))
    write_manifest(
        path,
        seeds=seed_range,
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


def write_static_analysis(
    result: StaticAnalysisResult,
    output_dir: str | Path,
    *,
    sources: Sequence[Any] = (),
) -> dict[str, Path]:
    """Write the three static CSVs with sibling Manifests."""

    out = Path(output_dir)
    return {
        "primary": _write_analysis_frame(
            out / "s9c_static_primary_stats.csv",
            result.primary,
            family_id=result.family_id,
            stats_cfg=result.stats_config,
            sources=sources,
        ),
        "holm_check": _write_analysis_frame(
            out / "s9c_static_primary_holm_check.csv",
            result.holm_check,
            family_id=result.family_id,
            stats_cfg=result.stats_config,
            sources=sources,
        ),
        "secondary": _write_analysis_frame(
            out / "s9c_static_secondary_stats.csv",
            result.secondary,
            family_id="S9_SECONDARY_DESCRIPTIVE",
            stats_cfg=result.stats_config,
            sources=sources,
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for a static raw CSV (development/confirmatory)."""

    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="S9 static raw CSV")
    parser.add_argument("--failures", default=None, help="S9 failures CSV")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--selected-id", default="S9-Static-Main")
    parser.add_argument(
        "--selection-path", choices=("candidate", "fallback"), default="candidate"
    )
    args = parser.parse_args(argv)

    raw = pd.read_csv(args.raw)
    failures = pd.read_csv(args.failures) if args.failures else None
    result = analyze_static(
        raw,
        selected_id=args.selected_id,
        selection_path=args.selection_path,
        failures=failures,
    )
    write_static_analysis(result, args.output_dir, sources=[args.raw])
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())