# Feature: s2-research-engine, Property 24: Proposed_Static is dominated by B5
"""Property test: Proposed_Static is dominated by Exact_Solver B5 (Req 10.3).

**Property 24: Proposed_Static is dominated by B5.**

For every valid ``Instance`` with **at most 12 Players and at most 4 Games** on
which CP-SAT returns OPTIMAL (B5 marked ``exact``, Req 9.4) under the **same**
Config, the full Proposed_Static heuristic (no ablation flags set) is dominated
by B5 on the lexicographic Static_Objective, both recomputed by the Evaluator
from each Method's Final_Assignment (Req 10.3):

* the Proposed_Static Formed_Game count (primary level) is **≤** B5's; and
* **when the two Formed_Game counts are equal**, Proposed_Static's secondary
  quality term ``Σ (1 − c) x`` is **≤** B5's secondary term plus ``1e-6``.

B5 is the exact lexicographic optimum (Req 9.1, 9.2); Proposed_Static is a
polynomial heuristic that targets, but need not attain, the same lexicographic
Static_Objective (Req 10.1). The property therefore asserts a one-sided
domination (B5 ≥ Proposed lexicographically), not equality: B5 forms at least as
many Games, and on a tie in formed count B5's secondary quality is at least
Proposed's.

Both Methods are run through the registry-resolved ``match`` so each is scored by
the same common wrapper and Evaluator over the same Eligibility_Graph (Req 1.4,
1.6); the compared values are both ``result.evaluation.static_obj``.

When CP-SAT does **not** return OPTIMAL (B5 marked ``non-exact`` or ``failed``),
the example is discarded with :func:`hypothesis.assume` — Req 10.3 only
constrains instances on which B5 is exact. Generators keep instances small (few
Players, few Games, tiny capacities, a short CP-SAT budget) so B5 is normally
exact and discards are rare; ``HealthCheck.filter_too_much`` is suppressed as a
guard.

**Validates: Requirements 10.3**

Runs under the registered Hypothesis ``solver`` profile (``max_examples=20``,
``derandomize=True``), loaded per-test via ``settings.get_profile("solver")`` so
the Exact_Solver-based property executes the required ≥ 20 examples regardless of
the ``HYPOTHESIS_PROFILE`` environment variable (Req 19.2).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from engine import get_method
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

# Whole-second epoch range: a short, few-day span so game intervals and player
# windows frequently overlap (exercising temporal eligibility and the overlap
# constraint between games) while staying far from the datetime bounds.
_DAY = 86_400
_MIN_EPOCH = 1_700_000_000  # 2023-11-14T22:13:20Z
_MAX_EPOCH = _MIN_EPOCH + 2 * _DAY

# Coordinates spread so some player-game distances fall inside r and some out,
# yielding a mix of edge densities (and so a mix of formation outcomes).
_lat = st.floats(min_value=-60.0, max_value=60.0, allow_nan=False, allow_infinity=False)
_lon = st.floats(min_value=-120.0, max_value=120.0, allow_nan=False, allow_infinity=False)


def _whole_second_utc(sec: int) -> datetime:
    """Aware UTC datetime with zero microseconds from an epoch second (Req 1.10)."""
    return datetime.fromtimestamp(sec, tz=UTC)


@st.composite
def _window(draw: st.DrawFn) -> tuple[datetime, datetime]:
    """A (start, end) pair of whole-second aware UTC datetimes with start < end."""
    start_sec = draw(st.integers(min_value=_MIN_EPOCH, max_value=_MAX_EPOCH - 1))
    max_dur = min(_DAY, _MAX_EPOCH - start_sec)
    dur = draw(st.integers(min_value=1, max_value=max_dur))
    return _whole_second_utc(start_sec), _whole_second_utc(start_sec + dur)


@st.composite
def _player(draw: st.DrawFn, pid: str) -> Player:
    start, end = draw(_window())
    return Player(id=pid, lat=draw(_lat), lon=draw(_lon), avail_start=start, avail_end=end)


@st.composite
def _game(draw: st.DrawFn, gid: str) -> Game:
    start, end = draw(_window())
    # Tiny capacities (1-4) so the min-roster L_j and capacity U_j constraints
    # actually bind and the CP-SAT model stays small and fast. 1 <= L <= U.
    hi = draw(st.integers(min_value=1, max_value=4))
    lo = draw(st.integers(min_value=1, max_value=hi))
    return Game(
        id=gid,
        lat=draw(_lat),
        lon=draw(_lon),
        start=start,
        end=end,
        min_players=lo,
        max_players=hi,
    )


@st.composite
def _config(draw: st.DrawFn) -> Config:
    """A valid Config spread over r, tau, alpha to yield varied edge densities.

    A short CP-SAT budget keeps every B5 solve fast and single-worker so the
    ``solver`` profile's 20 examples run quickly; the default ``cost_scale`` S
    and two-stage lexicographic encoding are used so B5 is the exact optimum
    that Proposed_Static is compared against (Req 10.3).
    """
    return Config(
        radius_mi=draw(
            st.floats(min_value=1.0, max_value=6000.0, allow_nan=False, allow_infinity=False)
        ),
        tau=draw(
            st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False)
        ),
        alpha=draw(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
        ),
        beta=0.0,
        gamma=0.0,
        seed=draw(st.integers(min_value=0, max_value=2**31 - 1)),
        cpsat_max_time_s=5.0,
        cpsat_max_deterministic_time=5.0,
        cpsat_num_workers=1,
    )


@st.composite
def _instance(draw: st.DrawFn) -> Instance:
    """A valid geometry-based Instance with 1-12 Players and 1-4 Games (Req 10.3)."""
    n_players = draw(st.integers(min_value=1, max_value=12))
    n_games = draw(st.integers(min_value=1, max_value=4))

    players = tuple(draw(_player(f"p{i}")) for i in range(n_players))
    games = tuple(draw(_game(f"g{j}")) for j in range(n_games))
    config = draw(_config())

    return Instance(players=players, games=games, config=config)


@pytest.mark.criteria("10.3")
@settings(
    settings.get_profile("solver"),
    suppress_health_check=[HealthCheck.filter_too_much, HealthCheck.too_slow],
)
@given(inst=_instance())
def test_proposed_static_is_dominated_by_b5(inst: Instance) -> None:
    """Proposed_Static's Static_Objective is lexicographically <= B5's (exact)."""
    # Both Methods run through the registry-resolved match so each is scored by
    # the same common wrapper + Evaluator over the same Eligibility_Graph built
    # from this Instance/Config (Req 1.4, 1.6).
    b5 = get_method("B5")
    proposed = get_method("Proposed")

    b5_result = b5(inst.players, inst.games, inst.config)

    # Req 10.3 only constrains instances on which B5 is marked exact (Req 9.4);
    # a non-exact or failed B5 result is discarded (design "property tests").
    assume(b5_result.solver_info.get("label") == "exact")

    proposed_result = proposed(inst.players, inst.games, inst.config)

    # Proposed_Static (and B5-exact) must be feasible: zero Constraint_Violations
    # (Req 10.2). A violation would make the Static_Objective comparison
    # meaningless, so guard it explicitly.
    assert proposed_result.evaluation.feasible, (
        "Proposed_Static produced Constraint_Violations: "
        f"{dict(proposed_result.evaluation.violations)}"
    )
    assert b5_result.evaluation.feasible, (
        "B5 marked exact but the Evaluator reported Constraint_Violations: "
        f"{dict(b5_result.evaluation.violations)}"
    )

    prop_formed, prop_quality = proposed_result.evaluation.static_obj
    b5_formed, b5_quality = b5_result.evaluation.static_obj

    # Primary level: B5 forms at least as many Games as Proposed_Static (Req 10.3).
    assert prop_formed <= b5_formed, (
        "Proposed_Static formed more Games than the exact B5 optimum: "
        f"Proposed formed={prop_formed}, B5 formed={b5_formed}"
    )

    # Secondary level: only compared when the Formed_Game counts tie; then
    # Proposed's quality <= B5's quality + 1e-6 (Req 10.3). On a strict primary
    # win for B5 the secondary term is dominated by the lexicographic order and
    # is not compared.
    if prop_formed == b5_formed:
        assert prop_quality <= b5_quality + 1e-6, (
            "Formed_Game counts tie but Proposed_Static's secondary quality "
            "exceeds the exact B5 optimum beyond tolerance: "
            f"Proposed quality={prop_quality!r}, B5 quality={b5_quality!r} "
            f"(formed={prop_formed})"
        )
