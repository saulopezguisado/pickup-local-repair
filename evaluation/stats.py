"""Statistics protocol for the PitchUp research harness (Requirement 15).

The Stats_Module turns the per-Replication raw-results table into the paired,
non-parametric comparison rows the paper reports: a Friedman omnibus test (with a
deterministic permutation fallback), pairwise two-sided Wilcoxon signed-rank
tests with Holm correction, matched-pairs rank-biserial effect sizes, and 95%
bootstrap confidence intervals on the per-seed paired differences (P18).

It lives in ``evaluation/`` so, unlike the Engine, it may import SciPy,
statsmodels, pandas, and NumPy (Req 1.2 constrains only ``engine/``). Every
randomised step draws from a seeded :class:`numpy.random.Generator` built from
the ``rng_seed`` / ``perm_seed`` recorded in the statistics config, so bootstrap
intervals and permutation p-values are byte-reproducible for a fixed config
(Req 15.6, 15.13; Req 16.5 reproducibility).

Pipeline for one metric in one configuration (``compare``)
----------------------------------------------------------
1. **Reduce** the per-Replication rows to one value per (seed, Method) with the
   configured aggregation rule (mean), recording the rule (Req 15.1).
2. **Pair + drop NaN seeds.** A seed whose value is undefined (NaN) for *any*
   compared Method is dropped from *every* Method, so the samples stay paired and
   equal length; the number dropped is recorded (Req 15.10).
3. **Guard.** Fewer than 10 kept seeds -> status ``"insufficient data"`` and no
   SciPy is called (Req 15.10).
4. **Friedman** (k >= 3) with ``scipy.stats.friedmanchisquare``: chi-square
   statistic, p-value, N, k, Kendall's W = chi2 / (N(k-1)); a permutation p-value
   by within-seed label permutation; a reliability flag (true iff N > 10 and
   k > 6, per the ``friedmanchisquare`` docs); and ``p_used`` = ``"chi2"`` when
   reliable else ``"permutation"`` (Req 15.2, 15.12, 15.13). k = 2 skips Friedman
   (Req 15.11).
5. **Pairwise Wilcoxon** for all k(k-1)/2 pairs on the per-seed differences
   rounded to the configured precision, using the configured ``zero_method``;
   each pair also reports the rank-biserial r = (T+ - T-)/(T+ + T-) computed from
   ``rankdata(|d|)`` under the same zero rule, a 95% bootstrap CI on the mean
   paired difference, and a 95% BCa CI on r (Req 15.3, 15.5, 15.6, 20.5). An all-zero-difference pair is
   recorded as ``"no difference"`` without touching SciPy (Req 15.8).
6. **Holm** over the family of *tested* pairs (``"no difference"`` pairs excluded)
   with ``multipletests(method="holm")``; for k = 2 the single-member family
   leaves the corrected p-value equal to the uncorrected one (Req 15.4, 15.11).

Only the public functions in :data:`__all__` are intended for the
Experiment_Runner. ``compare`` orchestrates the whole pipeline and returns the
CSV rows; the lower-level helpers (``friedman``, ``wilcoxon_pair``, ``holm``,
``bootstrap_ci``, ...) are exposed for unit and property testing.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from statsmodels.stats.multitest import multipletests

__all__ = [
    "StatsConfig",
    "FriedmanResult",
    "PairResult",
    "ComparisonRow",
    "CSV_COLUMNS",
    "reduce_replications",
    "friedman_chisquare",
    "friedman_permutation_p",
    "friedman",
    "wilcoxon_pair",
    "holm",
    "bootstrap_ci",
    "UnadjustedComparison",
    "compare_unadjusted",
    "holm_comparisons",
    "compare",
    "rows_to_dataframe",
]

# Minimum kept seeds before the comparison is treated as testable (Req 15.10).
_MIN_SEEDS = 10

# Status strings written to the CSV (Req 15.7).
_STATUS_TESTED = "tested"
_STATUS_NO_DIFF = "no difference"
_STATUS_INSUFFICIENT = "insufficient data"

# Reason labels for the statistic_label column. A blank statistic cell always has
# one of these; "" marks a normal computed row. "no_difference" sits beside the
# status value "no difference" (Req 15.8), which is kept unchanged.
_LABEL_NO_DIFF = "no_difference"  # Req 15.8: all rounded differences zero
_LABEL_ALL_TIED = "all_tied"  # V3.A29: every seed tied across Methods
_LABEL_UNDEFINED = "undefined_seeds"  # Req 15.10: undefined seeds were dropped
_LABEL_K2 = "k2_family_of_one"  # Req 15.11: k = 2, Holm equals uncorrected p

# Numerical slack for the permutation count comparison (Req 15.13: ">= chi2_obs"
# with a 1e-12 tolerance so a resample that reproduces the observed statistic up
# to floating-point noise still counts).
_PERM_TOL = 1e-12


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StatsConfig:
    """The statistics config (``stats.toml``, task 23.2) as consumed here.

    Every randomised step is seeded, so results are reproducible for a fixed
    config (Req 15.6, 15.13, 16.5):

    - ``decimals`` -- decimal precision the per-seed differences are rounded to
      before the Wilcoxon test and the rank-biserial (Req 15.3).
    - ``zero_method`` -- the SciPy ``wilcoxon`` zero-handling rule (``"wilcox"``,
      ``"pratt"``, or ``"zsplit"``); the same rule drives the rank-biserial
      (Req 15.3, 15.5).
    - ``n_resamples`` -- bootstrap resample count, >= 9,999 (Req 15.6).
    - ``ci_method`` -- bootstrap CI method passed to ``scipy.stats.bootstrap``
      (e.g. ``"BCa"``, ``"percentile"``, ``"basic"``) (Req 15.6).
    - ``rng_seed`` -- seed for the bootstrap ``numpy.random.Generator``
      (Req 15.6).
    - ``n_permutations`` -- Friedman permutation count, >= 9,999 (Req 15.13).
    - ``perm_seed`` -- seed for the permutation ``numpy.random.Generator``
      (Req 15.13).
    """

    decimals: int = 6
    zero_method: str = "wilcox"
    n_resamples: int = 9_999
    ci_method: str = "BCa"
    rng_seed: int = 0
    n_permutations: int = 9_999
    perm_seed: int = 0


# ---------------------------------------------------------------------------
# Result records
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FriedmanResult:
    """Outcome of the Friedman omnibus step for one metric/configuration.

    ``p_used`` names which p-value carries into the Holm interpretation and is
    written to the CSV: ``"chi2"`` when the reliability flag is set (N > 10 and
    k > 6, per the ``friedmanchisquare`` docs, Req 15.12) else ``"permutation"``
    (Req 15.13). For k = 2 the Friedman step is skipped and ``skipped`` is True.
    """

    statistic: float
    p_chi2: float
    p_perm: float
    n: int
    k: int
    w: float
    reliable: bool
    p_used: str  # "chi2" | "permutation"
    skipped: bool = False
    # True when every seed row is fully tied across Methods (V3.A29). The
    # statistic is then 0.0 and p_chi2 is 1.0 by convention, not from SciPy.
    all_tied: bool = False


@dataclass(frozen=True)
class PairResult:
    """Outcome of one pairwise comparison (Method A vs Method B).

    ``status`` is ``"no difference"`` when every rounded difference is zero (no
    SciPy call, Req 15.8), otherwise ``"tested"``. ``p_holm`` is filled in by
    :func:`holm` once the family is known; it is ``None`` until then (and stays
    ``None`` for ``"no difference"`` pairs, which are left out of the family,
    Req 15.4). ``r`` is the matched-pairs rank-biserial correlation (Req 15.5).
    """

    method_a: str
    method_b: str
    status: str
    statistic: float | None
    p_uncorrected: float | None
    p_holm: float | None
    r: float
    ci_low: float
    ci_high: float
    mean_diff: float
    median_diff: float
    n: int
    # 95% BCa interval on r (Req 20.5); None when r's interval is undefined.
    r_ci_low: float | None = None
    r_ci_high: float | None = None
    # 95% BCa interval on the median paired difference (Req 15.6); None when
    # every difference is zero ("no difference" pairs).
    median_ci_low: float | None = None
    median_ci_high: float | None = None


@dataclass(frozen=True)
class ComparisonRow:
    """One CSV row (Req 15.7 columns + aggregation_rule/reliable/p_perm/p_used).

    Covers every Friedman row ("all") and every pairwise row for one metric in
    one configuration. Fields map one-to-one onto :data:`CSV_COLUMNS`.
    """

    configuration: str
    metric: str
    test: str
    method_pair: str
    statistic: float | None
    p_uncorrected: float | None
    p_holm: float | None
    effect_size: float | None
    effect_type: str
    ci_low: float | None
    ci_high: float | None
    mean_diff: float | None
    median_diff: float | None
    n: int
    k: int
    seeds_excluded: int
    status: str
    aggregation_rule: str
    reliable: bool | None
    p_perm: float | None
    p_used: str | None
    r_ci_low: float | None = None
    r_ci_high: float | None = None
    median_ci_low: float | None = None
    median_ci_high: float | None = None
    # Why a statistic cell is blank, or "" for a normal computed row (see _LABEL_*).
    statistic_label: str = ""


# Column order of the statistics CSV: every column named in Req 15.7, then the
# four extra columns the task requires (aggregation_rule, reliable, p_perm,
# p_used), then the BCa interval on r (r_ci_low, r_ci_high; Req 20.5), then the
# BCa interval on the median paired difference (median_ci_low, median_ci_high;
# Req 15.6), then statistic_label (the reason a statistic cell is blank, V3.13).
CSV_COLUMNS: tuple[str, ...] = (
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
    "median_ci_low",
    "median_ci_high",
    "statistic_label",
)


# ---------------------------------------------------------------------------
# Step 1: reduction (Req 15.1)
# ---------------------------------------------------------------------------
def reduce_replications(
    df: pd.DataFrame,
    rule: str = "mean",
    *,
    group_keys: Sequence[str] = ("seed", "method", "configuration", "metric"),
    value_col: str = "value",
) -> pd.DataFrame:
    """Reduce per-Replication rows to one value per group (Req 15.1).

    A Replication may contribute several values for one (seed, Method,
    configuration, metric) group -- e.g. per-event dynamic metrics -- so the rows
    are collapsed with the ``rule`` aggregation (``"mean"``, the only supported
    rule; the arithmetic mean is mandated by Req 15.1). The returned frame has one
    row per group plus an ``aggregation_rule`` column recording the rule used, so
    the orchestration layer can carry it into the CSV.

    ``group_keys`` and ``value_col`` are overridable only to keep the function
    testable against hand frames; the Experiment_Runner uses the defaults.
    """
    if rule != "mean":
        raise ValueError(
            f"unsupported aggregation rule {rule!r}; Req 15.1 mandates the "
            "arithmetic mean ('mean')"
        )
    keys = list(group_keys)
    missing = [c for c in (*keys, value_col) if c not in df.columns]
    if missing:
        raise KeyError(f"reduce_replications: missing columns {missing}")

    # mean(skipna=False) keeps an undefined (NaN) replication contagious: if any
    # value in a group is NaN the group's reduced value is NaN, so the NaN-seed
    # drop in `compare` (Req 15.10) sees it. sort=False / dropna=False keep the
    # grouping deterministic and keep all-NaN groups.
    grouped = df.groupby(keys, sort=False, dropna=False)[value_col]
    reduced = grouped.mean(numeric_only=False)
    out = reduced.reset_index()
    out["aggregation_rule"] = rule
    return out


# ---------------------------------------------------------------------------
# Friedman (Req 15.2, 15.12, 15.13)
# ---------------------------------------------------------------------------
def _friedman_chi2_from_matrix(x: np.ndarray) -> float:
    """Friedman chi-square from an N x k matrix of values (average-rank ties).

    Uses the same statistic SciPy's ``friedmanchisquare`` reports, with the
    tie-correction denominator, so the permutation null is drawn from the same
    statistic as the observed value (Req 15.13). Ranks are assigned within each
    seed row (axis 1) with average ranks for ties, matching
    ``scipy.stats.rankdata`` semantics.
    """
    n, k = x.shape
    ranks = np.apply_along_axis(scipy_stats.rankdata, 1, x)  # within-row ranks
    rank_sums = ranks.sum(axis=0)  # length k
    base = (
        12.0 / (n * k * (k + 1)) * float(np.sum(rank_sums**2))
        - 3.0 * n * (k + 1)
    )
    # Tie correction (same form SciPy uses): divide by 1 - sum(t^3 - t)/(n k (k^2-1)).
    tie_term = 0.0
    for row in ranks:
        _, counts = np.unique(row, return_counts=True)
        tie_term += float(np.sum(counts**3 - counts))
    denom = 1.0 - tie_term / (n * k * (k * k - 1))
    if denom <= 0.0:
        # Every row fully tied -> no information; statistic is 0.
        return 0.0
    return base / denom


def friedman_permutation_p(
    x: np.ndarray, n_permutations: int, perm_seed: int
) -> float:
    """Permutation Friedman p-value by within-seed label permutation (Req 15.13).

    ``x`` is an N (seeds) x k (Methods) matrix. A fixed
    ``numpy.random.default_rng(perm_seed)`` draws ``n_permutations`` independent
    permutations; each independently permutes the k values *within every seed
    row* (``rng.permuted(x, axis=1)``) and recomputes the chi-square statistic
    with the same average-rank formula as the observed value. The p-value is

        p_perm = (1 + #{chi2_b >= chi2_obs - 1e-12}) / (n_permutations + 1)

    so it lies in (0, 1] and is deterministic for a fixed ``perm_seed``.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("friedman_permutation_p needs an N x k matrix, k >= 2")
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")
    chi2_obs = _friedman_chi2_from_matrix(x)
    rng = np.random.default_rng(perm_seed)
    ge = 0
    for _ in range(n_permutations):
        permuted = rng.permuted(x, axis=1)
        if _friedman_chi2_from_matrix(permuted) >= chi2_obs - _PERM_TOL:
            ge += 1
    return (1 + ge) / (n_permutations + 1)


def _is_all_tied(x: np.ndarray) -> bool:
    """True when at least one seed row exists and every row has one distinct value.

    Each row's tie-correction term reaches its maximum exactly when the row is
    fully tied, and the sum of those maxima equals 1 (V3.A29). So this check is
    the same condition under which SciPy's denominator is 0. A row containing NaN
    gives ``ptp`` NaN, which fails the comparison and leaves that case unchanged.
    """
    if x.shape[0] == 0:
        return False
    return bool(np.all(np.ptp(x, axis=1) == 0))


def friedman_chisquare(samples: Sequence[np.ndarray]) -> tuple[float, float]:
    """Chi-square Friedman statistic and p-value via ``friedmanchisquare``.

    Thin wrapper so the orchestration path and tests share one call site. Each
    element of ``samples`` is one Method's length-N sample; samples must be equal
    length and paired by seed (Req 15.2). When every seed is fully tied across
    Methods, returns ``(0.0, 1.0)`` without calling SciPy, which would return NaN
    (V3.A29).
    """
    matrix = np.column_stack([np.asarray(s, dtype=float) for s in samples])
    if _is_all_tied(matrix):
        return 0.0, 1.0
    result = scipy_stats.friedmanchisquare(*samples)
    return float(result.statistic), float(result.pvalue)


def friedman(
    samples: Mapping[str, np.ndarray],
    n_permutations: int,
    perm_seed: int,
) -> FriedmanResult:
    """Full Friedman step for k >= 3 Methods (Req 15.2, 15.12, 15.13).

    ``samples`` maps Method id -> that Method's length-N paired sample. Returns
    the chi-square statistic and p-value, the permutation p-value, N, k, Kendall's
    W = chi2 / (N(k-1)), the reliability flag (true iff N > 10 and k > 6, per the
    ``friedmanchisquare`` docs), and ``p_used`` ("chi2" if reliable else
    "permutation").
    """
    method_ids = list(samples)
    k = len(method_ids)
    if k < 3:
        raise ValueError("friedman requires k >= 3 Methods; use the k=2 path")
    cols = [np.asarray(samples[m], dtype=float) for m in method_ids]
    n = len(cols[0])
    if any(len(c) != n for c in cols):
        raise ValueError("friedman samples must be equal length (paired by seed)")

    statistic, p_chi2 = friedman_chisquare(cols)
    x = np.column_stack(cols)  # N x k
    p_perm = friedman_permutation_p(x, n_permutations, perm_seed)

    w = statistic / (n * (k - 1)) if n * (k - 1) > 0 else 0.0
    # Clamp tiny floating-point overshoot so W stays in [0, 1] (Req 15.2).
    w = min(max(w, 0.0), 1.0)

    reliable = n > 10 and k > 6  # friedmanchisquare reliability condition (Req 15.12)
    p_used = "chi2" if reliable else "permutation"
    return FriedmanResult(
        statistic=statistic,
        p_chi2=p_chi2,
        p_perm=p_perm,
        n=n,
        k=k,
        w=w,
        reliable=reliable,
        p_used=p_used,
        skipped=False,
        all_tied=_is_all_tied(x),
    )


# ---------------------------------------------------------------------------
# Pairwise Wilcoxon + rank-biserial + bootstrap (Req 15.3, 15.5, 15.6, 15.8)
# ---------------------------------------------------------------------------
def _rank_biserial(diffs: np.ndarray, zero_method: str) -> float:
    """Matched-pairs rank-biserial r = (T+ - T-) / (T+ + T-) (Req 15.5).

    T+ / T- are the sums of ranks of positive / negative differences, ranks taken
    from ``rankdata(|d|)`` after the configured ``zero_method`` is applied so r
    matches the Wilcoxon test actually run (design.md): "wilcox" drops zeros
    before ranking; "pratt" ranks with zeros included then drops the zero ranks;
    "zsplit" ranks with zeros then splits each zero's rank evenly between T+ and
    T-. A positive r means Method A tends to exceed Method B.
    """
    d = np.asarray(diffs, dtype=float)
    zero_mask = d == 0.0
    if zero_method == "wilcox":
        nz = d[~zero_mask]
        if nz.size == 0:
            return 0.0
        ranks = scipy_stats.rankdata(np.abs(nz))
        t_plus = float(ranks[nz > 0].sum())
        t_minus = float(ranks[nz < 0].sum())
    elif zero_method == "pratt":
        ranks = scipy_stats.rankdata(np.abs(d))  # zeros included while ranking
        t_plus = float(ranks[d > 0].sum())
        t_minus = float(ranks[d < 0].sum())  # zero ranks dropped from both sums
    elif zero_method == "zsplit":
        ranks = scipy_stats.rankdata(np.abs(d))  # zeros included while ranking
        zero_half = float(ranks[zero_mask].sum()) / 2.0
        t_plus = float(ranks[d > 0].sum()) + zero_half
        t_minus = float(ranks[d < 0].sum()) + zero_half
    else:
        raise ValueError(
            f"unsupported zero_method {zero_method!r}; expected "
            "'wilcox', 'pratt', or 'zsplit'"
        )
    total = t_plus + t_minus
    if total == 0.0:
        return 0.0
    return (t_plus - t_minus) / total


def bootstrap_ci(
    diffs: Sequence[float],
    stat: str = "mean",
    n_resamples: int = 9_999,
    method: str = "BCa",
    rng_seed: int = 0,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """95% bootstrap CI on the per-seed paired differences (Req 15.6).

    A one-sample bootstrap over the paired differences with
    ``scipy.stats.bootstrap((diffs,), statistic, n_resamples=..., method=...,
    rng=...)``; ``paired`` is unnecessary because the pairing is already baked
    into the differences (design.md). ``stat`` selects the statistic the CI is
    built for: ``"mean"`` or ``"median"``. The RNG is a seeded
    ``numpy.random.default_rng(rng_seed)`` so the interval is reproducible.

    When every difference is identical (zero variance, e.g. a constant shift) the
    bootstrap distribution is degenerate and SciPy may yield a NaN endpoint for
    "BCa"; in that case both endpoints collapse to the point statistic.
    """
    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        raise ValueError("bootstrap_ci needs at least one difference")
    if stat == "mean":
        statistic = np.mean
        point = float(np.mean(d))
    elif stat == "median":
        statistic = np.median
        point = float(np.median(d))
    else:
        raise ValueError(f"unsupported stat {stat!r}; expected 'mean' or 'median'")

    # Degenerate (zero-variance) sample: the CI is the point itself. This also
    # avoids a BCa divide-by-zero on the acceleration term.
    if np.ptp(d) == 0.0 or d.size == 1:
        return point, point

    rng = np.random.default_rng(rng_seed)
    res = scipy_stats.bootstrap(
        (d,),
        statistic,
        n_resamples=n_resamples,
        method=method,
        confidence_level=confidence_level,
        rng=rng,
    )
    low = float(res.confidence_interval.low)
    high = float(res.confidence_interval.high)
    if math.isnan(low) or math.isnan(high):
        return point, point
    return low, high


def rank_biserial_ci(
    diffs: Sequence[float],
    zero_method: str,
    n_resamples: int = 9_999,
    method: str = "BCa",
    rng_seed: int = 0,
    confidence_level: float = 0.95,
) -> tuple[float | None, float | None]:
    """95% bootstrap CI on the matched-pairs rank-biserial r (Req 20.5).

    A one-sample ``scipy.stats.bootstrap`` over the rounded paired differences with
    :func:`_rank_biserial` as the statistic, so each resample gets the same
    zero rule as the Wilcoxon test. Returns ``(None, None)`` when r or a CI endpoint
    is undefined (NaN), so the CSV cell is blank rather than a number. When the
    differences are constant, every resample gives the same r, so the interval is
    ``[r, r]``.
    """
    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        raise ValueError("rank_biserial_ci needs at least one difference")
    point = _rank_biserial(d, zero_method)
    if not math.isfinite(point):
        return None, None
    if np.ptp(d) == 0.0:
        return point, point

    def statistic(x: np.ndarray) -> float:
        return _rank_biserial(x, zero_method)

    rng = np.random.default_rng(rng_seed)
    res = scipy_stats.bootstrap(
        (d,),
        statistic,
        n_resamples=n_resamples,
        method=method,
        confidence_level=confidence_level,
        rng=rng,
    )
    low = float(res.confidence_interval.low)
    high = float(res.confidence_interval.high)
    if math.isnan(low) or math.isnan(high):
        return None, None
    return low, high


def wilcoxon_pair(
    a: Sequence[float],
    b: Sequence[float],
    decimals: int,
    zero_method: str,
    *,
    method_a: str = "A",
    method_b: str = "B",
    n_resamples: int = 9_999,
    ci_method: str = "BCa",
    rng_seed: int = 0,
) -> PairResult:
    """One pairwise two-sided Wilcoxon signed-rank comparison (Req 15.3/5/6/8).

    The per-seed differences ``round(a - b, decimals)`` drive everything, so the
    test, the rank-biserial, and the bootstrap all see the same rounded values
    (Req 15.3). If every rounded difference is zero the pair is recorded as
    ``"no difference"`` with empty p-values, r = 0, and CI [0, 0], without calling
    ``scipy.stats.wilcoxon`` or ``scipy.stats.bootstrap`` (Req 15.8). Otherwise the
    two-sided Wilcoxon test runs with the configured ``zero_method``, the
    rank-biserial is computed under the same zero rule (Req 15.5), and a 95%
    bootstrap CI on the mean paired difference is attached (Req 15.6). ``p_holm``
    is left ``None`` here and filled in by :func:`holm`.
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape:
        raise ValueError("wilcoxon_pair samples must have equal length")
    n = a_arr.size
    diffs = np.round(a_arr - b_arr, decimals)
    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(diffs))

    if np.all(diffs == 0.0):
        # Req 15.8: all-zero rounded differences -> "no difference", no SciPy.
        return PairResult(
            method_a=method_a,
            method_b=method_b,
            status=_STATUS_NO_DIFF,
            statistic=None,
            p_uncorrected=None,
            p_holm=None,
            r=0.0,
            ci_low=0.0,
            ci_high=0.0,
            mean_diff=mean_diff,
            median_diff=median_diff,
            n=n,
            r_ci_low=0.0,
            r_ci_high=0.0,
            median_ci_low=None,
            median_ci_high=None,
        )

    res = scipy_stats.wilcoxon(
        diffs, zero_method=zero_method, alternative="two-sided"
    )
    statistic = float(res.statistic)
    p_uncorrected = float(res.pvalue)
    r = _rank_biserial(diffs, zero_method)
    ci_low, ci_high = bootstrap_ci(
        diffs,
        stat="mean",
        n_resamples=n_resamples,
        method=ci_method,
        rng_seed=rng_seed,
    )
    r_ci_low, r_ci_high = rank_biserial_ci(
        diffs,
        zero_method,
        n_resamples=n_resamples,
        method=ci_method,
        rng_seed=rng_seed,
    )
    median_ci_low, median_ci_high = bootstrap_ci(
        diffs,
        stat="median",
        n_resamples=n_resamples,
        method=ci_method,
        rng_seed=rng_seed,
    )
    return PairResult(
        method_a=method_a,
        method_b=method_b,
        status=_STATUS_TESTED,
        statistic=statistic,
        p_uncorrected=p_uncorrected,
        p_holm=None,
        r=r,
        ci_low=ci_low,
        ci_high=ci_high,
        mean_diff=mean_diff,
        median_diff=median_diff,
        n=n,
        r_ci_low=r_ci_low,
        r_ci_high=r_ci_high,
        median_ci_low=median_ci_low,
        median_ci_high=median_ci_high,
    )


# ---------------------------------------------------------------------------
# Holm correction over the family of tested pairs (Req 15.4, 15.11)
# ---------------------------------------------------------------------------
def holm(rows: Sequence[PairResult]) -> list[PairResult]:
    """Holm-correct the family of *tested* pairwise p-values (Req 15.4).

    ``"no difference"`` pairs are left out of the family (Req 15.4). The remaining
    uncorrected p-values are passed to
    ``statsmodels.stats.multitest.multipletests(method="holm")`` and the corrected
    p-values are written back onto a copy of each tested row. For a family of size
    1 (the k = 2 path, Req 15.11) Holm returns the uncorrected p-value unchanged.
    ``"no difference"`` rows are returned unchanged with ``p_holm = None``.
    """
    tested_idx = [i for i, r in enumerate(rows) if r.status == _STATUS_TESTED]
    out = list(rows)
    if not tested_idx:
        return out
    pvals = [rows[i].p_uncorrected for i in tested_idx]
    _, p_holm, _, _ = multipletests(pvals, method="holm")
    for pos, i in enumerate(tested_idx):
        src = rows[i]
        out[i] = PairResult(
            method_a=src.method_a,
            method_b=src.method_b,
            status=src.status,
            statistic=src.statistic,
            p_uncorrected=src.p_uncorrected,
            p_holm=float(p_holm[pos]),
            r=src.r,
            ci_low=src.ci_low,
            ci_high=src.ci_high,
            mean_diff=src.mean_diff,
            median_diff=src.median_diff,
            n=src.n,
            r_ci_low=src.r_ci_low,
            r_ci_high=src.r_ci_high,
            median_ci_low=src.median_ci_low,
            median_ci_high=src.median_ci_high,
        )
    return out


# ---------------------------------------------------------------------------
# Orchestration (Req 15.1-15.13)
# ---------------------------------------------------------------------------
def _paired_matrix(
    reduced: pd.DataFrame,
    methods: Sequence[str],
    *,
    seed_col: str = "seed",
    method_col: str = "method",
    value_col: str = "value",
) -> tuple[np.ndarray, int]:
    """Build the seed x Method value matrix, dropping NaN seeds (Req 15.10).

    Returns the (kept_seeds x k) matrix of values in ``methods`` order and the
    number of seeds dropped because the metric was undefined (NaN) for at least
    one compared Method. Seeds are ordered deterministically so the row order is
    reproducible (Req 16.5).
    """
    sub = reduced[reduced[method_col].isin(methods)]
    wide = sub.pivot_table(
        index=seed_col, columns=method_col, values=value_col, aggfunc="first"
    )
    # Ensure every requested Method is a column (a Method absent for a seed shows
    # as NaN and that seed is dropped below).
    for m in methods:
        if m not in wide.columns:
            wide[m] = np.nan
    wide = wide[list(methods)].sort_index()
    total_seeds = wide.shape[0]
    kept = wide.dropna(axis=0, how="any")  # drop seeds NaN for any Method
    excluded = total_seeds - kept.shape[0]
    return kept.to_numpy(dtype=float), excluded


def compare_unadjusted(
    df: pd.DataFrame,
    cfg: str,
    metric: str,
    methods: Sequence[str],
    stats_cfg: StatsConfig,
    *,
    seed_col: str = "seed",
    method_col: str = "method",
    config_col: str = "configuration",
    metric_col: str = "metric",
    value_col: str = "value",
    aggregation_rule: str = "mean",
) -> "UnadjustedComparison":
    """Run the statistics protocol for one metric/configuration, before Holm (Req 15.1-13).

    ``df`` is the per-Replication raw-results frame; the rows for ``cfg`` and
    ``metric`` are selected, reduced to one value per (seed, Method) with
    ``aggregation_rule`` (Req 15.1), paired across ``methods`` with NaN seeds
    dropped (Req 15.10), then:

    - < 10 kept seeds -> a single "insufficient data" row, no SciPy (Req 15.10);
    - k >= 3 -> a Friedman "all" row plus pairwise rows (Req 15.2, 15.3);
    - k == 2 -> one pairwise row, no Friedman, Holm == uncorrected (Req 15.11);
    - all-zero pairs -> "no difference" rows excluded from the Holm family and
      from Friedman is unaffected (Req 15.4, 15.8).

    Returns an :class:`UnadjustedComparison`: the Friedman or insufficient-data rows,
    and the pairwise results before Holm. Holm is applied later by
    :func:`holm_comparisons`.
    """
    methods = list(methods)
    k = len(methods)
    if k < 2:
        raise ValueError("compare needs at least 2 Methods")

    sel = df[(df[config_col] == cfg) & (df[metric_col] == metric)]
    reduced = reduce_replications(
        sel,
        rule=aggregation_rule,
        group_keys=(seed_col, method_col, config_col, metric_col),
        value_col=value_col,
    )
    matrix, excluded = _paired_matrix(
        reduced, methods, seed_col=seed_col, method_col=method_col, value_col=value_col
    )
    n = matrix.shape[0]

    # Guard: fewer than 10 kept seeds -> insufficient data, no SciPy (Req 15.10).
    if n < _MIN_SEEDS:
        insufficient = [
            ComparisonRow(
                configuration=cfg,
                metric=metric,
                test="comparison",
                method_pair="all",
                statistic=None,
                p_uncorrected=None,
                p_holm=None,
                effect_size=None,
                effect_type="",
                ci_low=None,
                ci_high=None,
                mean_diff=None,
                median_diff=None,
                n=n,
                k=k,
                seeds_excluded=excluded,
                status=_STATUS_INSUFFICIENT,
                aggregation_rule=aggregation_rule,
                reliable=None,
                p_perm=None,
                p_used=None,
                statistic_label=_LABEL_UNDEFINED if excluded > 0 else "insufficient_data",
            )
        ]
        return UnadjustedComparison(
            configuration=cfg,
            metric=metric,
            k=k,
            n=n,
            seeds_excluded=excluded,
            aggregation_rule=aggregation_rule,
            head_rows=insufficient,
            pairs=[],
        )

    samples = {m: matrix[:, idx] for idx, m in enumerate(methods)}
    rows: list[ComparisonRow] = []

    # --- Friedman omnibus (k >= 3 only, Req 15.2/15.11/15.12/15.13) ---
    fried: FriedmanResult | None = None
    if k >= 3:
        fried = friedman(samples, stats_cfg.n_permutations, stats_cfg.perm_seed)
        rows.append(
            ComparisonRow(
                configuration=cfg,
                metric=metric,
                test="friedman",
                method_pair="all",
                statistic=fried.statistic,
                p_uncorrected=fried.p_chi2,
                p_holm=None,
                effect_size=fried.w,
                effect_type="kendall_w",
                ci_low=None,
                ci_high=None,
                mean_diff=None,
                median_diff=None,
                n=n,
                k=k,
                seeds_excluded=excluded,
                status=_STATUS_TESTED,
                aggregation_rule=aggregation_rule,
                reliable=fried.reliable,
                p_perm=fried.p_perm,
                p_used=fried.p_used,
                statistic_label=(
                    _LABEL_ALL_TIED
                    if fried.all_tied
                    else (_LABEL_UNDEFINED if excluded > 0 else "")
                ),
            )
        )

    # --- Pairwise Wilcoxon for every unordered pair (Req 15.3) ---
    pair_results: list[PairResult] = []
    for a_id, b_id in itertools.combinations(methods, 2):
        pair_results.append(
            wilcoxon_pair(
                samples[a_id],
                samples[b_id],
                decimals=stats_cfg.decimals,
                zero_method=stats_cfg.zero_method,
                method_a=a_id,
                method_b=b_id,
                n_resamples=stats_cfg.n_resamples,
                ci_method=stats_cfg.ci_method,
                rng_seed=stats_cfg.rng_seed,
            )
        )

    # Holm is applied by the caller over the whole family (see holm_comparisons).
    return UnadjustedComparison(
        configuration=cfg,
        metric=metric,
        k=k,
        n=n,
        seeds_excluded=excluded,
        aggregation_rule=aggregation_rule,
        head_rows=rows,
        pairs=pair_results,
    )


@dataclass(frozen=True)
class UnadjustedComparison:
    """One (configuration, metric) comparison before Holm correction.

    ``head_rows`` are the rows that never carry a Holm value: the Friedman "all" row
    or the single "insufficient data" row. ``pairs`` are the pairwise Wilcoxon
    results with ``p_holm`` still ``None``. :func:`holm_comparisons` pools the
    ``pairs`` of a family, applies Holm once, and builds the CSV rows.
    """

    configuration: str
    metric: str
    k: int
    n: int
    seeds_excluded: int
    aggregation_rule: str
    head_rows: list[ComparisonRow]
    pairs: list[PairResult]


def _pair_label(pr: PairResult, part: UnadjustedComparison, family_size: int) -> str:
    """The statistic_label of one pairwise row, or "" for a normal computed row.

    One label per row. A "no difference" pair is labelled first because its test
    never ran. Dropped seeds come before the k = 2 note, since the seed count is
    the fact a reader needs most; ``k`` already appears in its own column. The
    k = 2 label needs a Holm family of one (``family_size`` pairs in total), which
    holds for a single configuration but not for a family pooled across them.
    """
    if pr.status == _STATUS_NO_DIFF:
        return _LABEL_NO_DIFF
    if part.seeds_excluded > 0:
        return _LABEL_UNDEFINED
    if part.k == 2 and family_size == 1:
        return _LABEL_K2
    return ""


def _pair_row(pr: PairResult, part: UnadjustedComparison, family_size: int) -> ComparisonRow:
    """Build the Wilcoxon CSV row for one pairwise result (Req 15.3, 15.7)."""
    return ComparisonRow(
        configuration=part.configuration,
        metric=part.metric,
        test="wilcoxon",
        method_pair=f"{pr.method_a} vs {pr.method_b}",
        statistic=pr.statistic,
        p_uncorrected=pr.p_uncorrected,
        p_holm=pr.p_holm,
        effect_size=pr.r,
        effect_type="rank_biserial",
        ci_low=pr.ci_low,
        ci_high=pr.ci_high,
        mean_diff=pr.mean_diff,
        median_diff=pr.median_diff,
        n=pr.n,
        k=part.k,
        seeds_excluded=part.seeds_excluded,
        status=pr.status,
        aggregation_rule=part.aggregation_rule,
        reliable=None,
        p_perm=None,
        p_used=None,
        r_ci_low=pr.r_ci_low,
        r_ci_high=pr.r_ci_high,
        median_ci_low=pr.median_ci_low,
        median_ci_high=pr.median_ci_high,
        statistic_label=_pair_label(pr, part, family_size),
    )


def holm_comparisons(parts: Sequence[UnadjustedComparison]) -> list[list[ComparisonRow]]:
    """Apply Holm once per family and return the CSV rows of each part (Req 15.4).

    Parts that share a metric form one family. Their tested pairwise p-values are
    pooled and corrected together, so a family can span several configurations.
    The caller passes the parts of one experiment only. Friedman and
    insufficient-data rows pass through unchanged. The result is parallel to
    ``parts``.
    """
    family_members: dict[str, list[int]] = {}
    for idx, part in enumerate(parts):
        family_members.setdefault(part.metric, []).append(idx)

    corrected_pairs: dict[int, list[PairResult]] = {}
    family_size: dict[int, int] = {}
    for members in family_members.values():
        pooled = [pr for idx in members for pr in parts[idx].pairs]
        corrected = holm(pooled)
        start = 0
        for idx in members:
            stop = start + len(parts[idx].pairs)
            corrected_pairs[idx] = corrected[start:stop]
            family_size[idx] = len(pooled)
            start = stop

    return [
        list(part.head_rows)
        + [_pair_row(pr, part, family_size[idx]) for pr in corrected_pairs[idx]]
        for idx, part in enumerate(parts)
    ]


def compare(
    df: pd.DataFrame,
    cfg: str,
    metric: str,
    methods: Sequence[str],
    stats_cfg: StatsConfig,
    *,
    seed_col: str = "seed",
    method_col: str = "method",
    config_col: str = "configuration",
    metric_col: str = "metric",
    value_col: str = "value",
    aggregation_rule: str = "mean",
) -> list[ComparisonRow]:
    """Run the full statistics protocol for one metric/configuration (Req 15.1-13).

    Holm is applied over the pairs of this call only, so the family is one
    configuration. For a family that spans configurations, call
    :func:`compare_unadjusted` for each configuration and pass the results to
    :func:`holm_comparisons`.
    """
    unadjusted = compare_unadjusted(
        df,
        cfg,
        metric,
        methods,
        stats_cfg,
        seed_col=seed_col,
        method_col=method_col,
        config_col=config_col,
        metric_col=metric_col,
        value_col=value_col,
        aggregation_rule=aggregation_rule,
    )
    return holm_comparisons([unadjusted])[0]


def rows_to_dataframe(rows: Sequence[ComparisonRow]) -> pd.DataFrame:
    """Turn :class:`ComparisonRow` records into a frame with :data:`CSV_COLUMNS`.

    The column order is exactly :data:`CSV_COLUMNS` so the statistics CSV written
    by the Experiment_Runner has every Req 15.7 column plus ``aggregation_rule``,
    ``reliable``, ``p_perm``, and ``p_used`` in a stable order (Req 16.5).
    """
    records = [
        {col: getattr(r, col) for col in CSV_COLUMNS} for r in rows
    ]
    return pd.DataFrame.from_records(records, columns=list(CSV_COLUMNS))
