# Feature: s2-research-engine, Property 7: Edge cost bounds and alpha extremes
"""Property test for Edge_Cost bounds and alpha extremes (Req 3.5, 3.6, 3.8).

**Property 7: Edge cost bounds and alpha extremes** (geometry-based part). For
every Geometry_Based_Edge with ``d`` in ``[0, r]`` (so ``d <= r`` holds),
``t`` in ``[0, 1]``, ``r > 0``, and ``alpha`` in ``[0, 1]``, the
:func:`engine.cost.edge_cost` value satisfies:

(a) ``edge_cost(d, t, r, alpha)`` lies in ``[0, 1]``, including the boundary
    cases ``d = r`` and ``t = tau`` (here exercised at the window endpoints
    ``t = 0`` and ``t = 1``) (Req 3.5);
(b) when ``alpha = 1``: ``edge_cost == d / r`` within 1e-12 absolute (Req 3.6);
(c) when ``alpha = 0``: ``edge_cost == 1 - t`` within 1e-12 absolute (Req 3.8).

**Validates: Requirements 3.5, 3.6, 3.8**

The explicit-edge part of Property 7 (every Explicit_Edge has cost 0) is handled
later in task 5.5. Here ``r`` is drawn first as a positive float and ``d`` is
drawn in ``[0, r]`` via a fraction of ``r`` so the ``d <= r`` precondition --
including the boundary ``d = r`` -- always holds. The registered ``default``
profile drives ``max_examples``; this module does not override it. The boundary
cases ``d = r``, ``alpha = 0``, ``alpha = 1``, ``t = 0``, and ``t = 1`` are also
pinned as ``@example`` decorators so they are always checked.
"""

from __future__ import annotations

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from engine.cost import edge_cost

_ABS_TOL = 1e-12

# r is a positive, finite float bounded away from 0 and from values so large
# that d / r loses all precision; the invariants hold across the whole range.
_r = st.floats(
    min_value=1e-6,
    max_value=1e6,
    allow_nan=False,
    allow_infinity=False,
    exclude_min=True,
)

# A fraction in [0, 1] used to place d in [0, r] (fraction = 1 gives d = r).
_frac = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)

# t is the Temporal_Compatibility, already in [0, 1].
_t = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)

# alpha is the distance/time weight in [0, 1].
_alpha = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)


@pytest.mark.criteria("3.5", "3.6", "3.8")
@given(r=_r, frac=_frac, t=_t, alpha=_alpha)
# d = r boundary (frac = 1), across alpha / t extremes.
@example(r=5.0, frac=1.0, t=0.0, alpha=0.5)
@example(r=5.0, frac=1.0, t=1.0, alpha=1.0)
# alpha = 0 extreme (cost == 1 - t).
@example(r=10.0, frac=0.3, t=0.4, alpha=0.0)
@example(r=10.0, frac=1.0, t=0.0, alpha=0.0)
# alpha = 1 extreme (cost == d / r).
@example(r=10.0, frac=0.3, t=0.4, alpha=1.0)
@example(r=10.0, frac=1.0, t=1.0, alpha=1.0)
# t = 0 and t = 1 boundaries (the T = tau window endpoints).
@example(r=2.0, frac=0.0, t=0.0, alpha=0.5)
@example(r=2.0, frac=0.5, t=1.0, alpha=0.5)
def test_edge_cost_bounds_and_alpha_extremes(
    r: float, frac: float, t: float, alpha: float
) -> None:
    """Geometry edge cost is bounded in [0, 1] and matches the alpha extremes."""
    # Place d in [0, r] via the drawn fraction; frac == 1 gives the d = r
    # boundary required by Req 3.5. Clamp against float rounding so d <= r.
    d = min(frac * r, r)

    c = edge_cost(d, t, r, alpha)

    # (a) bounds in [0, 1], including d = r and the t endpoints (Req 3.5).
    assert 0.0 - _ABS_TOL <= c <= 1.0 + _ABS_TOL, (
        f"edge_cost out of [0, 1]: c={c!r} for d={d!r}, t={t!r}, r={r!r}, "
        f"alpha={alpha!r}"
    )

    # (b) alpha = 1 reduces to d / r within 1e-12 (Req 3.6).
    if alpha == 1.0:
        assert abs(c - d / r) <= _ABS_TOL, (
            f"alpha=1: edge_cost {c!r} != d/r {d / r!r} (d={d!r}, r={r!r})"
        )

    # (c) alpha = 0 reduces to 1 - t within 1e-12 (Req 3.8).
    if alpha == 0.0:
        assert abs(c - (1.0 - t)) <= _ABS_TOL, (
            f"alpha=0: edge_cost {c!r} != 1 - t {1.0 - t!r} (t={t!r})"
        )
