"""Stage 6 unit tests for the median-difference interval and the Friedman p choice.

Part A: each pairwise Wilcoxon row carries a 95% BCa interval on the median paired
difference (median_ci_low, median_ci_high), built with the same StatsConfig method,
resample count, and rng seed as the mean interval (Req 15.6).

Part B: the Friedman row names the p-value used (Req 15.12, 15.13). The permutation
p is used unless the chi-square reliability condition holds. SciPy documents that
condition as N > 10 and more than 6 samples, so k = 3, 4, 5 and 6 all use the
permutation p here. Requirement 20.7 says "five or fewer Methods" for the
permutation p, which does not match SciPy's k > 6 rule for k = 6. The k = 6 test
pins the SciPy rule the code implements.

These tests use in-memory samples only: no files, no network, no skips, no mocks.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from evaluation.stats import (
    CSV_COLUMNS,
    StatsConfig,
    bootstrap_ci,
    compare,
    friedman,
    friedman_permutation_p,
    rows_to_dataframe,
    wilcoxon_pair,
)

# Twelve paired seeds with mixed-sign offsets, so the median difference is
# nonzero and the bootstrap has spread. Decimals 6, zero rule "wilcox".
_A = [1.00, 0.90, 1.20, 0.70, 1.10, 0.80, 1.30, 0.60, 1.00, 0.95, 1.15, 0.85]
_OFFSETS = [0.30, -0.10, 0.25, 0.05, -0.40, 0.15, 0.20, -0.35, 0.10, 0.30, -0.05, 0.25]
_B = [a - d for a, d in zip(_A, _OFFSETS)]
_N_RESAMPLES = 9_999
_SEED = 20250602
_N_PERM = 9_999
_PERM_SEED = 0

# The statistics CSV columns before this change. Every one must still be present
# and in the same position.
_ORIGINAL_COLUMNS = (
    "configuration",
    "metric",
    "test",
    "method_pair",
    "statistic",
    "p_uncorrected",
    "p_holm",
    "effect_size",
    "effect_type",
    "ci_low",
    "ci_high",
    "mean_diff",
    "median_diff",
    "n",
    "k",
    "seeds_excluded",
    "status",
    "aggregation_rule",
    "reliable",
    "p_perm",
    "p_used",
    "r_ci_low",
    "r_ci_high",
)


def _pair(seed: int = _SEED):
    return wilcoxon_pair(
        _A,
        _B,
        decimals=6,
        zero_method="wilcox",
        method_a="A",
        method_b="B",
        n_resamples=_N_RESAMPLES,
        ci_method="BCa",
        rng_seed=seed,
    )


def _samples(k: int, n: int = 12, seed: int = 7) -> dict[str, np.ndarray]:
    """k Methods, n seeds, continuous values (no ties) with a small per-Method shift."""
    rng = np.random.default_rng(seed)
    return {f"M{i}": rng.normal(size=n) + 0.2 * i for i in range(k)}


def _long_frame(samples: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for m, values in samples.items():
        for seed, value in enumerate(values):
            rows.append(
                {"seed": seed, "method": m, "configuration": "C1", "metric": "m", "value": float(value)}
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part A: median-difference interval (Req 15.6)
# ---------------------------------------------------------------------------
def test_median_interval_brackets_median_difference() -> None:
    """The 95% BCa interval on the median difference contains the median difference."""
    pair = _pair()
    assert pair.status == "tested"
    assert pair.median_ci_low is not None and pair.median_ci_high is not None
    assert math.isfinite(pair.median_ci_low) and math.isfinite(pair.median_ci_high)
    assert pair.median_ci_low <= pair.median_diff <= pair.median_ci_high
    assert pair.median_ci_low < pair.median_ci_high


def test_median_interval_is_reproducible_with_same_seed() -> None:
    """Two runs with the same rng_seed match, and match a direct median bootstrap."""
    first = _pair(_SEED)
    second = _pair(_SEED)
    assert (first.median_ci_low, first.median_ci_high) == (
        second.median_ci_low,
        second.median_ci_high,
    )
    diffs = np.round(np.asarray(_A) - np.asarray(_B), 6)
    direct = bootstrap_ci(
        diffs,
        stat="median",
        n_resamples=_N_RESAMPLES,
        method="BCa",
        rng_seed=_SEED,
    )
    assert direct == (first.median_ci_low, first.median_ci_high)


def test_median_interval_is_blank_when_all_differences_are_zero() -> None:
    """An all-zero pair is "no difference", so its median interval is None (blank)."""
    pair = wilcoxon_pair(_A, list(_A), decimals=6, zero_method="wilcox")
    assert pair.status == "no difference"
    assert pair.median_ci_low is None and pair.median_ci_high is None


def test_median_interval_cells_are_blank_in_csv_for_zero_pair() -> None:
    """The CSV Wilcoxon row for an all-zero pair has empty median interval cells."""
    cfg = StatsConfig(n_resamples=_N_RESAMPLES, rng_seed=_SEED, n_permutations=199)
    df = _long_frame({"A": np.asarray(_A), "B": np.asarray(_A)})
    out = rows_to_dataframe(compare(df, "C1", "m", ["A", "B"], cfg))
    wil = out[out["test"] == "wilcoxon"].iloc[0]
    assert pd.isna(wil["median_ci_low"])
    assert pd.isna(wil["median_ci_high"])


def test_csv_columns_append_median_interval_and_keep_existing() -> None:
    """The median interval columns are appended; no existing column moved or removed.

    median_diff already names the median difference, so no median_difference
    column is added.
    """
    assert CSV_COLUMNS[: len(_ORIGINAL_COLUMNS)] == _ORIGINAL_COLUMNS
    assert CSV_COLUMNS[len(_ORIGINAL_COLUMNS) :] == (
        "median_ci_low",
        "median_ci_high",
        "statistic_label",
    )
    assert "median_difference" not in CSV_COLUMNS
    assert "median_diff" in CSV_COLUMNS


# ---------------------------------------------------------------------------
# Part B: Friedman p-value selection (Req 15.12, 15.13)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [3, 4, 5])
def test_five_or_fewer_methods_use_permutation_p(k: int) -> None:
    """With k <= 5 the reported p-value is the permutation p, not chi-square."""
    s = _samples(k)
    res = friedman(s, _N_PERM, _PERM_SEED)
    assert (res.n, res.k) == (12, k)
    assert res.reliable is False
    assert res.p_used == "permutation"
    x = np.column_stack(list(s.values()))
    assert res.p_perm == friedman_permutation_p(x, _N_PERM, _PERM_SEED)


def test_six_methods_with_twelve_seeds_still_use_permutation_p() -> None:
    """k = 6 is not reliable under SciPy's documented rule (k > 6), so permutation is used."""
    res = friedman(_samples(6), _N_PERM, _PERM_SEED)
    assert (res.n, res.k) == (12, 6)
    assert res.reliable is False
    assert res.p_used == "permutation"


def test_chi_square_p_used_only_when_n_above_ten_and_k_above_six() -> None:
    """chi-square is used only when N > 10 and k > 6; N <= 10 keeps the permutation p."""
    reliable = friedman(_samples(7, n=12), _N_PERM, _PERM_SEED)
    assert reliable.reliable is True
    assert reliable.p_used == "chi2"

    small_n = friedman(_samples(7, n=8), _N_PERM, _PERM_SEED)
    assert small_n.reliable is False
    assert small_n.p_used == "permutation"


def test_friedman_csv_row_names_permutation_p_for_three_methods() -> None:
    """The Friedman CSV row for k = 3 reports the permutation p and reliable = False."""
    cfg = StatsConfig(
        n_resamples=_N_RESAMPLES,
        rng_seed=_SEED,
        n_permutations=_N_PERM,
        perm_seed=_PERM_SEED,
    )
    out = rows_to_dataframe(compare(_long_frame(_samples(3)), "C1", "m", ["M0", "M1", "M2"], cfg))
    fr = out[out["test"] == "friedman"].iloc[0]
    assert fr["p_used"] == "permutation"
    assert bool(fr["reliable"]) is False
    assert fr["p_perm"] == pytest.approx(
        friedman_permutation_p(np.column_stack(list(_samples(3).values())), _N_PERM, _PERM_SEED)
    )
