"""V3.A29: all-tied Friedman rows give statistic 0.0, p-value 1.0, flagged all_tied.

When every seed row is fully tied across Methods, SciPy's tie-correction
denominator is 0 and ``friedmanchisquare`` returns NaN with a RuntimeWarning.
:func:`evaluation.stats.friedman` must instead return statistic 0.0, p_chi2 1.0,
and ``all_tied=True``. Any matrix with at least one non-tied seed row keeps
``all_tied=False`` and the existing SciPy path.

Requirements 15.12 and 15.13 (Friedman omnibus step).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from evaluation.stats import friedman

_N_SEEDS = 10
_METHODS = ("A", "B", "C")
_N_PERM = 50
_PERM_SEED = 0


def _samples(matrix: np.ndarray) -> dict[str, np.ndarray]:
    """Map each Method column of an N x k matrix to its paired sample."""
    return {m: matrix[:, idx] for idx, m in enumerate(_METHODS)}


@pytest.mark.criteria("15.12", "15.13")
def test_all_tied_matrix_gives_zero_statistic_unit_p_and_flag() -> None:
    """Every seed row constant across Methods -> statistic 0.0, p_chi2 1.0, all_tied."""
    # Each seed has one value repeated across the three Methods.
    row_values = np.arange(_N_SEEDS, dtype=float) * 2.5 + 1.0
    matrix = np.tile(row_values[:, None], (1, len(_METHODS)))

    result = friedman(_samples(matrix), n_permutations=_N_PERM, perm_seed=_PERM_SEED)

    assert result.statistic == 0.0
    assert result.p_chi2 == 1.0
    assert result.all_tied is True
    assert result.n == _N_SEEDS and result.k == len(_METHODS)


@pytest.mark.criteria("15.12", "15.13")
def test_partly_tied_matrix_keeps_all_tied_false() -> None:
    """Ties in some rows and differences in others -> all_tied False, normal SciPy path."""
    matrix = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.0, 3.0, 4.0],
            [5.0, 5.0, 6.0],
            [9.0, 7.0, 8.0],
            [4.0, 4.0, 4.0],
            [3.0, 1.0, 2.0],
            [6.0, 6.0, 5.0],
            [8.0, 9.0, 7.0],
            [2.0, 2.0, 3.0],
            [7.0, 5.0, 6.0],
        ]
    )

    result = friedman(_samples(matrix), n_permutations=_N_PERM, perm_seed=_PERM_SEED)

    assert result.all_tied is False
    assert result.statistic > 0.0
    assert 0.0 <= result.p_chi2 <= 1.0


@pytest.mark.criteria("15.12", "15.13")
def test_all_tied_case_raises_no_divide_or_invalid_warning() -> None:
    """The all-tied case must not reach SciPy's divide-by-zero warning."""
    row_values = np.arange(_N_SEEDS, dtype=float) + 0.5
    matrix = np.tile(row_values[:, None], (1, len(_METHODS)))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        friedman(_samples(matrix), n_permutations=_N_PERM, perm_seed=_PERM_SEED)

    offending = [
        w
        for w in caught
        if issubclass(w.category, RuntimeWarning)
        and ("divide" in str(w.message) or "invalid value" in str(w.message))
    ]
    assert offending == [], [str(w.message) for w in offending]
