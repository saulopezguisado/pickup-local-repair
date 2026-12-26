# Feature: s2-research-engine, Property 31: Permutation Friedman p-value
"""Property test: the permutation Friedman p-value and the reliability -> p_used
mapping (Req 15.12, 15.13).

**Property 31: Permutation Friedman p-value.**

For any N x k sample matrix (N >= 10, k >= 3), permutation count B >= 1, and
permutation seed, the within-seed label-permutation Friedman p-value computed by
:func:`evaluation.stats.friedman_permutation_p`:

- lies in ``[1/(B + 1), 1]`` -- it is the count form
  ``p = (1 + #{chi2_b >= chi2_obs - 1e-12}) / (B + 1)`` with the count in
  ``[0, B]``, so the smallest value is ``1/(B + 1)`` (the observed statistic
  always matches itself, so the count is never below... in fact >= 0) and the
  largest is ``1`` (count = B);
- equals that exact ``(1 + count) / (B + 1)`` form, recovered by inverting the
  returned p-value, with ``count`` an integer in ``[0, B]``;
- is **deterministic** for a fixed ``perm_seed``: two independent calls with the
  same matrix, B, and seed return the identical value (Req 15.13 "fixed random
  seed").

And via :func:`evaluation.stats.friedman`, the reliability flag -> ``p_used``
mapping of Req 15.12/15.13 holds: ``reliable`` is true iff ``N > 10 and k > 6``
(the ``scipy.stats.friedmanchisquare`` chi-square reliability condition), and
``p_used`` is ``"chi2"`` when reliable else ``"permutation"`` -- i.e. ``p_used``
is ``"permutation"`` exactly when the reliability flag is false.

**Validates: Requirements 15.12, 15.13**

Runs under the registered Hypothesis ``default`` profile (``max_examples=100``,
``derandomize=True``; the task forbids overriding ``max_examples``). The sampled
matrices stay small (N in [10, 16], k in [3, 8]) and the permutation count stays
small (B in [1, 40]) so each example recomputes the chi-square statistic a
bounded number of times; the property under test is independent of the >= 9,999
production permutation count (Req 15.13), which only tightens the p-value's
resolution.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from evaluation.stats import friedman, friedman_permutation_p

# N (seeds) >= 10 and k (Methods) >= 3 are the Property 31 domain bounds. The
# upper bounds are kept small so each example is fast; k ranges up to 8 so that
# the reliability condition (k > 6) is exercised on both sides.
_N = st.integers(min_value=10, max_value=16)
_K = st.integers(min_value=3, max_value=8)

# A modest permutation count: large enough that the (1 + count)/(B + 1) form is
# non-trivial, small enough that up to 100 examples stay fast. B >= 1 per the
# property statement.
_B = st.integers(min_value=1, max_value=40)

# Finite, bounded values so chi-square (and its tie corrections) are well
# defined; a coarse grid guarantees frequent ties, exercising the average-rank
# path and the all-tied (chi2 == 0) degenerate case.
_VALUE = st.floats(
    min_value=0.0,
    max_value=5.0,
    allow_nan=False,
    allow_infinity=False,
    width=32,
)


@st.composite
def _matrix(draw: st.DrawFn) -> np.ndarray:
    """An N x k matrix of finite values with N >= 10, k >= 3."""
    n = draw(_N)
    k = draw(_K)
    return draw(arrays(dtype=np.float64, shape=(n, k), elements=_VALUE))


def _samples_from_matrix(x: np.ndarray) -> dict[str, np.ndarray]:
    """Column-per-Method mapping for :func:`friedman` (keys ``m0..m{k-1}``)."""
    return {f"m{j}": x[:, j] for j in range(x.shape[1])}


@pytest.mark.criteria("15.12", "15.13")
@given(x=_matrix(), b=_B, perm_seed=st.integers(min_value=0, max_value=2**31 - 1))
def test_permutation_p_bounds_count_form_and_determinism(
    x: np.ndarray, b: int, perm_seed: int
) -> None:
    """p_perm in [1/(B+1), 1], has (1 + count)/(B+1) form, and is deterministic."""
    p = friedman_permutation_p(x, n_permutations=b, perm_seed=perm_seed)

    # --- Bounds: p in [1/(B + 1), 1] (Property 31). ---
    lo = 1.0 / (b + 1)
    assert lo - 1e-12 <= p <= 1.0 + 1e-12, (
        f"permutation p-value {p!r} outside [1/(B+1), 1] = [{lo!r}, 1] "
        f"(B={b})"
    )

    # --- Exact count form: p = (1 + count)/(B + 1), count an int in [0, B]. ---
    count = round(p * (b + 1)) - 1
    assert 0 <= count <= b, (
        f"recovered count {count} not in [0, {b}] from p={p!r} (B={b})"
    )
    assert p == pytest.approx((1 + count) / (b + 1), abs=1e-12), (
        f"permutation p-value {p!r} is not of the (1 + count)/(B + 1) form "
        f"(count={count}, B={b})"
    )

    # --- Determinism: same matrix, B, and seed -> identical value (Req 15.13). ---
    p_again = friedman_permutation_p(x, n_permutations=b, perm_seed=perm_seed)
    assert p_again == p, (
        "permutation p-value is not deterministic for a fixed perm_seed: "
        f"{p!r} != {p_again!r} (B={b}, perm_seed={perm_seed})"
    )


@pytest.mark.criteria("15.12", "15.13")
@given(x=_matrix(), perm_seed=st.integers(min_value=0, max_value=2**31 - 1))
def test_reliability_flag_drives_p_used(x: np.ndarray, perm_seed: int) -> None:
    """reliable iff (N > 10 and k > 6); p_used == 'chi2' iff reliable else 'permutation'."""
    n, k = x.shape
    # A tiny permutation count keeps friedman() fast; it does not affect the
    # reliability flag or the p_used mapping, which depend only on N and k.
    result = friedman(_samples_from_matrix(x), n_permutations=2, perm_seed=perm_seed)

    assert result.n == n and result.k == k

    expected_reliable = n > 10 and k > 6
    assert result.reliable is expected_reliable, (
        f"reliability flag {result.reliable} != expected {expected_reliable} "
        f"for N={n}, k={k} (reliable iff N > 10 and k > 6, Req 15.12)"
    )

    expected_p_used = "chi2" if expected_reliable else "permutation"
    assert result.p_used == expected_p_used, (
        f"p_used {result.p_used!r} != expected {expected_p_used!r} "
        f"for N={n}, k={k} (Req 15.13: permutation exactly when unreliable)"
    )
    # p_used is "permutation" exactly when the reliability flag is false.
    assert (result.p_used == "permutation") == (not result.reliable)
