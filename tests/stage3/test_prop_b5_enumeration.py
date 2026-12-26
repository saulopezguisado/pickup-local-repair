# Feature: s2-research-engine, Property 22: B5 equals exhaustive enumeration
"""Property test: Exact_Solver B5 equals exhaustive enumeration (Req 9.6, 9.7).

**Property 22: B5 equals exhaustive enumeration.**

For every valid ``Instance`` with **at most 12 Players and at most 4 Games** on
which CP-SAT returns OPTIMAL (B5 marked ``exact``), B5's result has **zero
Constraint_Violations** (Req 9.6) and its Evaluator-recomputed lexicographic
Static_Objective matches the maximum found by exhaustive enumeration of **all**
feasible assignments under the same lexicographic order (Req 9.7): the primary
Formed_Game count matches **exactly**, and the secondary quality term differs by
at most ``1e-6 + |E| / (2S)`` (``S = config.cost_scale``), the rounding tolerance
of the integer-scaled secondary objective (design "B5 variables and
constraints").

The independent oracle is :func:`tests.reference.b5_enumerator.enumerate_optimum`,
which enumerates every feasible assignment of the exact formulation (Req 9.1) —
each Game either not formed or formed with a roster subset sized ``[L_j, U_j]``,
with no Player in two Overlapping_Games — and returns the lexicographic optimum
``(formed_count, Σ (1 − c))``. Because many optimal assignments can tie, the
property compares the objective **value**, not the assignment itself (Req 9.7).

When CP-SAT does **not** return OPTIMAL (B5 marked ``non-exact`` or ``failed``),
the example is discarded with :func:`hypothesis.assume` — Property 22 only
constrains exact results (Req 9.7). Generators keep instances small (few
Players, few Games, tiny capacities, a short CP-SAT budget), so B5 is normally
exact and discards are rare; ``HealthCheck.filter_too_much`` is suppressed as a
guard.

**Validates: Requirements 9.6, 9.7**

Runs under the registered Hypothesis ``solver`` profile (``max_examples=20``,
``derandomize=True``), loaded via ``settings.get_profile("solver")`` so the
Exact_Solver-based property executes the required ≥ 20 examples with a short,
reproducible CP-SAT budget (Req 19.2).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from engine import get_method
from engine.eligibility import build_graph
from engine.model import Config, Game, Instance, Player
from tests.reference.b5_enumerator import enumerate_optimum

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

    A short CP-SAT budget keeps every solve fast and single-worker so the
    ``solver`` profile's 20 examples run quickly; the default ``cost_scale`` S
    (10 000) and two-stage encoding are used.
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
    """A valid geometry-based Instance with 1-12 Players and 1-4 Games (Req 9.7)."""
    n_players = draw(st.integers(min_value=1, max_value=12))
    n_games = draw(st.integers(min_value=1, max_value=4))

    players = tuple(draw(_player(f"p{i}")) for i in range(n_players))
    games = tuple(draw(_game(f"g{j}")) for j in range(n_games))
    config = draw(_config())

    return Instance(players=players, games=games, config=config)


# Also validates Req 9.1: the exhaustive oracle enumerates exactly the feasible
# assignments of the Req 9.1 formulation (variables only on E; linking,
# capacity, minimum-roster, and overlap constraints). B5 matching that oracle's
# optimum with zero violations is the observable consequence of modelling those
# variables and constraints correctly.
@pytest.mark.criteria("9.1", "9.6", "9.7")
@settings(
    settings.get_profile("solver"),
    suppress_health_check=[HealthCheck.filter_too_much, HealthCheck.too_slow],
)
@given(inst=_instance())
def test_b5_equals_exhaustive_enumeration(inst: Instance) -> None:
    """B5's exact Static_Objective equals the exhaustive-enumeration optimum."""
    # Run B5 through the registry-resolved match (the exact-solver pipeline);
    # the common wrapper builds the graph and runs the Evaluator (Req 1.6, 9.2).
    match = get_method("B5")
    result = match(inst.players, inst.games, inst.config)

    # Property 22 only constrains results CP-SAT solved to OPTIMAL (Req 9.7);
    # a non-exact or failed result is discarded (design "property tests").
    assume(result.solver_info.get("label") == "exact")

    # (Req 9.6) An exact B5 result has zero Constraint_Violations.
    assert result.evaluation.feasible, (
        "B5 marked exact but the Evaluator reported Constraint_Violations: "
        f"{dict(result.evaluation.violations)}"
    )

    # The enumeration reference reads the identical Eligibility_Graph B5 solved
    # over, so the secondary quality it sums uses the same per-edge (1 - c).
    graph = build_graph(inst)
    enum_formed, enum_quality = enumerate_optimum(inst, graph)

    b5_formed, b5_quality = result.evaluation.static_obj

    # Primary Formed_Game count must match exactly (Req 9.7).
    assert b5_formed == enum_formed, (
        "B5 Formed_Game count does not match exhaustive enumeration: "
        f"B5={b5_formed}, enumeration={enum_formed}"
    )

    # Secondary quality must match within 1e-6 + |E| / (2S) (Req 9.7): the
    # integer-scaling rounding error of the secondary objective.
    n_edges = int(graph.pi.size)
    scale = int(inst.config.cost_scale)
    tol = 1e-6 + n_edges / (2.0 * scale)
    assert abs(b5_quality - enum_quality) <= tol, (
        "B5 secondary quality differs from enumeration beyond tolerance: "
        f"B5={b5_quality!r}, enumeration={enum_quality!r}, |diff|="
        f"{abs(b5_quality - enum_quality)!r}, tol={tol!r} (|E|={n_edges}, S={scale})"
    )
