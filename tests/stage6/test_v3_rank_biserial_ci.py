"""Stage 6 unit tests for the 95% BCa interval on the rank-biserial r (Req 20.5).

Each pairwise Wilcoxon row carries a BCa interval on its matched-pairs
rank-biserial correlation, computed from the same rounded per-seed differences
and zero rule as r itself. These tests use a small in-memory paired sample. They
use no files and no network, and they never skip.
"""

from __future__ import annotations

import math

import pandas as pd

from evaluation.stats import (
    CSV_COLUMNS,
    StatsConfig,
    compare,
    rank_biserial_ci,
    rows_to_dataframe,
    wilcoxon_pair,
)

# Mixed-sign offsets, so r is strictly between -1 and 1 and the bootstrap has
# real spread. Twelve paired seeds, decimals 6, zero rule "wilcox".
_A = [1.00, 0.90, 1.20, 0.70, 1.10, 0.80, 1.30, 0.60, 1.00, 0.95, 1.15, 0.85]
_OFFSETS = [0.30, -0.10, 0.25, 0.05, -0.40, 0.15, 0.20, -0.35, 0.10, 0.30, -0.05, 0.25]
_B = [a - d for a, d in zip(_A, _OFFSETS)]
_N_RESAMPLES = 9_999
_SEED = 20250602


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


def test_rank_biserial_interval_brackets_r() -> None:
    """The BCa interval on r contains the point estimate r and is finite."""
    pair = _pair()
    assert pair.status == "tested"
    assert pair.r_ci_low is not None and pair.r_ci_high is not None
    assert math.isfinite(pair.r_ci_low) and math.isfinite(pair.r_ci_high)
    assert -1.0 <= pair.r_ci_low <= pair.r <= pair.r_ci_high <= 1.0
    assert pair.r_ci_low < pair.r_ci_high


def test_rank_biserial_interval_is_reproducible_with_same_seed() -> None:
    """Two runs with the same rng_seed give identical r bounds."""
    first = _pair(_SEED)
    second = _pair(_SEED)
    assert (first.r_ci_low, first.r_ci_high) == (second.r_ci_low, second.r_ci_high)

    direct = rank_biserial_ci(
        [round(a - b, 6) for a, b in zip(_A, _B)],
        "wilcox",
        n_resamples=_N_RESAMPLES,
        method="BCa",
        rng_seed=_SEED,
    )
    assert direct == (first.r_ci_low, first.r_ci_high)


def test_all_zero_pair_has_zero_interval() -> None:
    """An all-zero pair is "no difference": r = 0 and its interval is [0, 0]."""
    pair = wilcoxon_pair(_A, list(_A), decimals=6, zero_method="wilcox")
    assert pair.status == "no difference"
    assert (pair.r, pair.r_ci_low, pair.r_ci_high) == (0.0, 0.0, 0.0)


def test_constant_shift_interval_is_point_at_one() -> None:
    """Every difference positive gives r = 1 in every resample, so the interval is [1, 1]."""
    shifted = [a + 0.5 for a in _A]
    pair = wilcoxon_pair(
        shifted, _A, decimals=6, zero_method="wilcox", n_resamples=_N_RESAMPLES
    )
    assert pair.r == 1.0
    assert (pair.r_ci_low, pair.r_ci_high) == (1.0, 1.0)


def test_compare_writes_r_interval_columns_for_pairwise_row() -> None:
    """The statistics CSV carries r_ci_low and r_ci_high on the Wilcoxon row."""
    assert "r_ci_low" in CSV_COLUMNS and "r_ci_high" in CSV_COLUMNS
    rows = []
    for seed, (a, b) in enumerate(zip(_A, _B)):
        rows.append({"seed": seed, "method": "A", "configuration": "C1",
                     "metric": "m", "value": a})
        rows.append({"seed": seed, "method": "B", "configuration": "C1",
                     "metric": "m", "value": b})
    cfg = StatsConfig(n_resamples=_N_RESAMPLES, rng_seed=_SEED, n_permutations=199)
    out = rows_to_dataframe(
        compare(pd.DataFrame(rows), "C1", "m", ["A", "B"], cfg)
    )
    wil = out[out["test"] == "wilcoxon"].iloc[0]
    pair = _pair()
    assert list(out.columns) == list(CSV_COLUMNS)
    assert (wil["r_ci_low"], wil["r_ci_high"]) == (pair.r_ci_low, pair.r_ci_high)
