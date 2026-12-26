# Feature: s2-research-engine, Property 6: Temporal compatibility definition
"""Property test for the Temporal_Compatibility definition (Req 3.4).

**Property 6: Temporal compatibility definition.** For every Player window
``[a, b]`` and Game interval ``[s, e]`` on integer Engine_Time seconds with
``a < b`` and ``s < e``, :func:`engine.cost.temporal_compat` returns a value
``T`` such that:

(a) ``T`` is always in [0, 1];
(b) ``T == 1`` when the Game interval is contained in the window,
    ``[s, e] subseteq [a, b]``;
(c) ``T == 0`` when the intervals are disjoint or touch only at a single
    endpoint (``b == s`` or ``e == a``); and
(d) otherwise ``T`` equals the Glossary formula
    ``max(0, (min(b, e) - max(a, s)) / (e - s))`` within 1e-12 absolute.

**Validates: Requirements 3.4**

The strategy draws integer Engine_Time seconds in a modest range (a few days)
and derives ``a < b`` and ``s < e`` by sorting distinct pairs, so every drawn
example is a valid window/interval. The four regimes -- full containment,
disjoint, endpoint-touching (both sides), and partial overlap -- all arise from
the random draws and are additionally pinned as explicit ``@example`` cases, so
each regime is checked regardless of the Hypothesis profile. The registered
``default`` profile drives ``max_examples``; this module does not override it.
"""

from __future__ import annotations

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from engine.cost import temporal_compat

_ABS_TOL = 1e-12

# Modest Engine_Time range: a few days in seconds. Small enough to keep the
# generated intervals readable, wide enough to exercise all four overlap
# regimes.
_DAY = 86_400
_T_MIN = 0
_T_MAX = 3 * _DAY


def _glossary_T(a: int, b: int, s: int, e: int) -> float:
    """The Glossary Temporal_Compatibility formula, computed independently."""
    overlap = min(b, e) - max(a, s)
    if overlap <= 0:
        return 0.0
    return overlap / (e - s)


# A pair of distinct integer seconds, returned sorted so start < end. Used for
# both the Player window [a, b] and the Game interval [s, e].
_ordered_pair = st.lists(
    st.integers(min_value=_T_MIN, max_value=_T_MAX),
    min_size=2,
    max_size=2,
    unique=True,
).map(lambda xs: tuple(sorted(xs)))


@pytest.mark.criteria("3.4")
@given(window=_ordered_pair, interval=_ordered_pair)
# (b) Full containment [s, e] subseteq [a, b] -> T = 1.
@example(window=(0, _DAY), interval=(100, _DAY - 100))
@example(window=(0, _DAY), interval=(0, _DAY))  # equal endpoints still contained
# (c) Disjoint intervals -> T = 0.
@example(window=(0, 1000), interval=(2000, 3000))
# (c) Endpoint-touching, b == s (window ends where interval starts) -> T = 0.
@example(window=(0, 1000), interval=(1000, 2000))
# (c) Endpoint-touching, e == a (interval ends where window starts) -> T = 0.
@example(window=(1000, 2000), interval=(0, 1000))
# (d) Partial overlap with a known fraction: overlap 300 of a 600-s interval
#     -> T = 0.5.
@example(window=(0, 600), interval=(300, 900))
def test_temporal_compat_definition(
    window: tuple[int, int], interval: tuple[int, int]
) -> None:
    """``temporal_compat`` matches the Req 3.4 / Glossary definition."""
    a, b = window
    s, e = interval

    t = temporal_compat(a, b, s, e)

    # (a) always in [0, 1].
    assert 0.0 <= t <= 1.0, f"T out of [0, 1]: {t!r}"

    contained = (a <= s) and (e <= b)
    overlap = min(b, e) - max(a, s)

    if contained:
        # (b) full containment -> exactly 1.
        assert abs(t - 1.0) <= _ABS_TOL, f"contained interval: T != 1 ({t!r})"
    elif overlap <= 0:
        # (c) disjoint or endpoint-touching -> exactly 0.
        assert t == 0.0, f"disjoint/touching: T != 0 ({t!r})"
    else:
        # (d) partial overlap -> the Glossary formula within 1e-12.
        expected = _glossary_T(a, b, s, e)
        assert abs(t - expected) <= _ABS_TOL, (
            f"partial overlap: T={t!r} != formula {expected!r}"
        )


@pytest.mark.criteria("3.4")
@given(
    s=st.integers(min_value=_T_MIN, max_value=_T_MAX - 2),
    length=st.integers(min_value=1, max_value=_DAY),
    pad_lo=st.integers(min_value=0, max_value=_DAY),
    pad_hi=st.integers(min_value=0, max_value=_DAY),
)
def test_temporal_compat_containment_is_one(
    s: int, length: int, pad_lo: int, pad_hi: int
) -> None:
    """(b) Any window that contains [s, e] gives T == 1.

    Built so that ``a = s - pad_lo <= s`` and ``b = e + pad_hi >= e``; the
    interval is therefore always contained and T must equal 1.
    """
    e = s + length
    a = s - pad_lo
    b = e + pad_hi

    t = temporal_compat(a, b, s, e)
    assert abs(t - 1.0) <= _ABS_TOL, f"contained interval: T != 1 ({t!r})"


@pytest.mark.criteria("3.4")
@given(
    e=st.integers(min_value=_T_MIN + 1, max_value=_T_MAX - 1),
    gap=st.integers(min_value=0, max_value=_DAY),
    win_len=st.integers(min_value=1, max_value=_DAY),
    int_len=st.integers(min_value=1, max_value=_DAY),
)
def test_temporal_compat_disjoint_is_zero(
    e: int, gap: int, win_len: int, int_len: int
) -> None:
    """(c) A window ending at or before the interval start gives T == 0.

    The window ``[a, b]`` ends at ``b = s - gap <= s`` so, with ``gap == 0``
    being the endpoint-touching case and ``gap > 0`` the strictly-disjoint
    case, the intervals never overlap and T must be exactly 0.
    """
    s = e - int_len  # interval [s, e], length int_len >= 1
    b = s - gap  # window ends at or before the interval start
    a = b - win_len  # window [a, b], length win_len >= 1

    t = temporal_compat(a, b, s, e)
    assert t == 0.0, f"disjoint/touching: T != 0 ({t!r})"
