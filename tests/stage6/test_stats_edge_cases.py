"""Stage 6 hand-example edge-case unit tests for the Stats_Module (Req 15).

The Stats_Module (``evaluation/stats.py``, task 24.1) turns the per-Replication
raw-results table into the paired non-parametric comparison rows the paper
reports. This file pins the *edge-case* branches of that protocol on tiny,
hand-built DataFrames / arrays whose outcome is worked out by hand from the
acceptance criteria, so these are example/edge-case unit tests (no Hypothesis).

Covered here, one requirement per group:

* **15.8 all-zero differences -> "no difference", no SciPy.** A pair whose rounded
  per-seed differences are all zero is recorded with status ``"no difference"``,
  rank-biserial ``r = 0``, CI ``[0, 0]``, and empty (``None``) p-value fields,
  and ``scipy.stats.wilcoxon`` / ``scipy.stats.bootstrap`` are never called.
* **15.10 NaN seed dropping + insufficient data.** A seed that is NaN for *any*
  compared Method is dropped from *every* Method (samples stay paired and equal
  length) and counted in ``seeds_excluded``; when fewer than 10 seeds remain the
  comparison is a single ``"insufficient data"`` row and no SciPy is called.
* **15.11 k = 2 -> no Friedman, Holm == uncorrected.** With exactly two Methods
  there is no Friedman row and the single pair's Holm-corrected p-value equals
  its uncorrected p-value (a family of size 1).
* **15.12 reliable Friedman.** With N > 10 and k > 6 the reliability flag is True
  and ``p_used == "chi2"``.
* **15.13 unreliable Friedman.** With N <= 10 or k <= 6 the reliability flag is
  False, ``p_used == "permutation"``, and the permutation p-value is
  deterministic for a fixed ``perm_seed``.

Each test carries ``@pytest.mark.criteria(...)`` for the Req 19.7 coverage check.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from evaluation.stats import (
    StatsConfig,
    compare,
    friedman,
    friedman_permutation_p,
    wilcoxon_pair,
)

# A tiny permutation/resample budget keeps these hand-example tests fast; the
# real experiment config uses >= 9,999 (Req 15.6, 15.13). Determinism (not the
# count) is what these edge-case tests assert.
_FAST_CFG = StatsConfig(n_resamples=999, n_permutations=199)


def _long_df(values_by_method: dict[str, list[float]], *, cfg: str, metric: str):
    """Build a per-Replication long frame (seed, method, configuration, metric, value).

    Each method's list is indexed by seed (seed = position in the list); one row
    per (seed, method). This is the exact shape ``compare`` consumes.
    """
    rows = []
    for method, vals in values_by_method.items():
        for seed, value in enumerate(vals):
            rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "configuration": cfg,
                    "metric": metric,
                    "value": value,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Req 15.8: all-zero rounded differences -> "no difference", no SciPy
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("15.8")
def test_all_zero_differences_is_no_difference_without_scipy(monkeypatch):
    """Identical paired samples -> "no difference", r = 0, CI [0, 0], no SciPy."""
    import evaluation.stats as stats_mod

    def _boom(*_a, **_k):  # pragma: no cover - must never be reached
        raise AssertionError(
            "scipy must not be called for an all-zero-difference pair (Req 15.8)"
        )

    monkeypatch.setattr(stats_mod.scipy_stats, "wilcoxon", _boom)
    monkeypatch.setattr(stats_mod.scipy_stats, "bootstrap", _boom)

    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    # Method B is identical to A, so every rounded difference is exactly zero.
    pair = wilcoxon_pair(a, list(a), decimals=6, zero_method="wilcox")

    assert pair.status == "no difference"
    assert pair.p_uncorrected is None
    assert pair.p_holm is None
    assert pair.statistic is None
    assert pair.r == 0.0
    assert (pair.ci_low, pair.ci_high) == (0.0, 0.0)


@pytest.mark.criteria("15.8")
def test_all_zero_difference_row_through_compare(monkeypatch):
    """End-to-end: an all-zero pair in ``compare`` is a "no difference" row.

    The Wilcoxon rows for identical Methods carry status "no difference" with
    empty p-value fields; such pairs are left out of the Holm family, so their
    ``p_holm`` stays ``None``.
    """
    import evaluation.stats as stats_mod

    def _boom(*_a, **_k):  # pragma: no cover - must never be reached
        raise AssertionError("scipy must not run on an all-zero pair (Req 15.8)")

    monkeypatch.setattr(stats_mod.scipy_stats, "wilcoxon", _boom)
    monkeypatch.setattr(stats_mod.scipy_stats, "bootstrap", _boom)

    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    df = _long_df({"A": vals, "B": list(vals)}, cfg="C", metric="fill_rate")

    rows = compare(df, "C", "fill_rate", ["A", "B"], _FAST_CFG)

    # k = 2 -> no Friedman row, exactly one Wilcoxon row.
    wil = [r for r in rows if r.test == "wilcoxon"]
    assert [r.test for r in rows] == ["wilcoxon"]
    assert len(wil) == 1
    row = wil[0]
    assert row.status == "no difference"
    assert row.p_uncorrected is None
    assert row.p_holm is None
    assert row.effect_size == 0.0
    assert (row.ci_low, row.ci_high) == (0.0, 0.0)


# --------------------------------------------------------------------------- #
# Req 15.10: NaN seed dropping (paired) + insufficient-data guard
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("15.10")
def test_nan_seed_dropped_from_all_methods_keeps_pairing():
    """A seed NaN for one Method is dropped from every Method and counted.

    Start from 12 seeds (>= 10 so the comparison is testable). One seed is NaN
    for Method B only; it must be dropped from A, B, *and* C, leaving 11 paired
    seeds and ``seeds_excluded == 1``.
    """
    base = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0]
    a = list(base)
    b = list(base)
    c = [v + 0.5 for v in base]
    b[3] = float("nan")  # seed 3 undefined for B only

    df = _long_df({"A": a, "B": b, "C": c}, cfg="C", metric="quality_gap")

    rows = compare(df, "C", "quality_gap", ["A", "B", "C"], _FAST_CFG)

    # Every row reports the same paired N and excluded count.
    assert all(r.seeds_excluded == 1 for r in rows)
    assert all(r.n == 11 for r in rows)
    assert all(r.status != "insufficient data" for r in rows)


@pytest.mark.criteria("15.10")
def test_fewer_than_ten_kept_seeds_is_insufficient_data(monkeypatch):
    """< 10 kept seeds -> a single "insufficient data" row and no SciPy.

    12 seeds are supplied but 3 are NaN for one Method, leaving 9 < 10 paired
    seeds, so the comparison is skipped with status "insufficient data".
    """
    import evaluation.stats as stats_mod

    def _boom(*_a, **_k):  # pragma: no cover - must never be reached
        raise AssertionError(
            "no SciPy for an insufficient-data comparison (Req 15.10)"
        )

    monkeypatch.setattr(stats_mod.scipy_stats, "wilcoxon", _boom)
    monkeypatch.setattr(stats_mod.scipy_stats, "bootstrap", _boom)
    monkeypatch.setattr(stats_mod.scipy_stats, "friedmanchisquare", _boom)

    base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    a = list(base)
    b = list(base)
    for s in (2, 5, 8):  # three seeds undefined for B
        b[s] = float("nan")

    df = _long_df({"A": a, "B": b}, cfg="C", metric="fill_rate")

    rows = compare(df, "C", "fill_rate", ["A", "B"], _FAST_CFG)

    assert len(rows) == 1
    row = rows[0]
    assert row.status == "insufficient data"
    assert row.n == 9
    assert row.seeds_excluded == 3
    assert row.p_uncorrected is None
    assert row.p_holm is None


# --------------------------------------------------------------------------- #
# Req 15.11: k = 2 -> no Friedman, Holm == uncorrected (family of size 1)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("15.11")
def test_k2_has_no_friedman_and_holm_equals_uncorrected():
    """Two Methods: no Friedman row; the single pair's Holm == uncorrected p."""
    a = [0.10, 0.22, 0.31, 0.44, 0.53, 0.66, 0.70, 0.81, 0.92, 1.05, 1.10, 1.23]
    b = [0.09, 0.20, 0.30, 0.40, 0.50, 0.60, 0.68, 0.79, 0.90, 1.00, 1.08, 1.20]

    df = _long_df({"A": a, "B": b}, cfg="C", metric="fill_rate")

    rows = compare(df, "C", "fill_rate", ["A", "B"], _FAST_CFG)

    assert not any(r.test == "friedman" for r in rows)
    wil = [r for r in rows if r.test == "wilcoxon"]
    assert len(wil) == 1
    row = wil[0]
    assert row.status == "tested"
    assert row.p_holm is not None and row.p_uncorrected is not None
    # Family of size 1: Holm leaves the single p-value unchanged (Req 15.11).
    assert row.p_holm == pytest.approx(row.p_uncorrected, abs=1e-12)


# --------------------------------------------------------------------------- #
# Req 15.12: reliable Friedman (N > 10 and k > 6) -> p_used == "chi2"
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("15.12")
def test_reliable_friedman_uses_chi2():
    """N = 12 (> 10), k = 7 (> 6) -> reliability flag True, p_used == "chi2"."""
    n, k = 12, 7
    rng = np.random.default_rng(12345)
    # Distinct per-Method level shifts give non-degenerate within-seed ranks.
    samples = {
        f"M{j}": (rng.normal(size=n) + j * 0.3)
        for j in range(k)
    }

    result = friedman(samples, n_permutations=_FAST_CFG.n_permutations, perm_seed=0)

    assert result.n == 12
    assert result.k == 7
    assert result.reliable is True
    assert result.p_used == "chi2"
    assert not result.skipped


@pytest.mark.criteria("15.12")
def test_reliable_friedman_row_through_compare():
    """``compare`` emits a Friedman "all" row with reliable=True, p_used="chi2"."""
    n, k = 12, 7
    rng = np.random.default_rng(777)
    values_by_method = {
        f"M{j}": list(rng.normal(size=n) + j * 0.3) for j in range(k)
    }
    df = _long_df(values_by_method, cfg="C", metric="fill_rate")

    rows = compare(df, "C", "fill_rate", list(values_by_method), _FAST_CFG)

    fried = [r for r in rows if r.test == "friedman"]
    assert len(fried) == 1
    row = fried[0]
    assert row.method_pair == "all"
    assert row.reliable is True
    assert row.p_used == "chi2"
    assert row.n == 12 and row.k == 7
    assert row.p_perm is not None


# --------------------------------------------------------------------------- #
# Req 15.13: unreliable Friedman -> p_used == "permutation", deterministic p_perm
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("15.13")
def test_unreliable_friedman_uses_permutation_p():
    """k = 3 (<= 6) -> reliability flag False and p_used == "permutation"."""
    n, k = 12, 3  # N > 10 but k <= 6 -> unreliable
    rng = np.random.default_rng(2024)
    samples = {
        f"M{j}": (rng.normal(size=n) + j * 0.4) for j in range(k)
    }

    result = friedman(samples, n_permutations=_FAST_CFG.n_permutations, perm_seed=0)

    assert result.reliable is False
    assert result.p_used == "permutation"


@pytest.mark.criteria("15.13")
def test_permutation_p_is_deterministic_and_in_range():
    """A fixed ``perm_seed`` gives a reproducible permutation p in [1/(B+1), 1]."""
    n, k, b = 12, 3, 199
    rng = np.random.default_rng(99)
    x = np.column_stack([rng.normal(size=n) + j * 0.4 for j in range(k)])

    p1 = friedman_permutation_p(x, n_permutations=b, perm_seed=7)
    p2 = friedman_permutation_p(x, n_permutations=b, perm_seed=7)

    # Byte-identical for a fixed seed (Req 15.13, 16.5).
    assert p1 == p2
    # p_perm = (1 + #{...}) / (B + 1) lies in [1/(B+1), 1].
    assert 1.0 / (b + 1) <= p1 <= 1.0
    assert not math.isnan(p1)

    # A different seed is still a valid probability (and generally differs).
    p3 = friedman_permutation_p(x, n_permutations=b, perm_seed=8)
    assert 1.0 / (b + 1) <= p3 <= 1.0


@pytest.mark.criteria("15.13")
def test_unreliable_friedman_row_uses_permutation_through_compare():
    """``compare`` writes p_used="permutation" with a deterministic p_perm for k=3."""
    n, k = 12, 3
    rng = np.random.default_rng(55)
    values_by_method = {
        f"M{j}": list(rng.normal(size=n) + j * 0.4) for j in range(k)
    }
    df = _long_df(values_by_method, cfg="C", metric="fill_rate")

    rows_1 = compare(df, "C", "fill_rate", list(values_by_method), _FAST_CFG)
    rows_2 = compare(df, "C", "fill_rate", list(values_by_method), _FAST_CFG)

    fried_1 = next(r for r in rows_1 if r.test == "friedman")
    fried_2 = next(r for r in rows_2 if r.test == "friedman")

    assert fried_1.reliable is False
    assert fried_1.p_used == "permutation"
    assert fried_1.p_perm is not None
    # Deterministic for a fixed stats config (fixed perm_seed).
    assert fried_1.p_perm == fried_2.p_perm
