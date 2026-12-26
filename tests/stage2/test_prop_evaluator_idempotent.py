# Feature: s2-research-engine, Property 15: Evaluator idempotence
"""Property test: the Evaluator is idempotent on zero-violation assignments.

**Property 15: Evaluator idempotence.** For any Raw_Assignment ``R`` for which
the Evaluator reports zero Constraint_Violations, evaluating the resulting
Final_Assignment ``Final(R)`` as a Raw_Assignment returns the same
Final_Assignment, the same Formed_Games, the same Waitlisted_Players, the same
lexicographic Static_Objective, and again zero Constraint_Violations (Req 5.10).

**Validates: Requirements 5.10**

Scope (design.md, "Evaluator"): idempotence is defined only on Raw_Assignments
that evaluate to zero violations. When ``R`` has zero violations the first
evaluation produces a Final_Assignment that is, by construction, a set of
deduplicated, eligible, overlap-free pairs of Formed_Games -- the fixed point of
the Evaluator -- so a second pass must reproduce it exactly.

Strategy. A small valid, geometry-based :class:`~engine.model.Instance` is drawn
(0-8 players, 0-5 games) and its :class:`~engine.eligibility.EligibilityGraph`
is built. A candidate Raw_Assignment is then drawn as a subset of the graph's
*Eligible_Edges*: selecting from eligible edges, with no repeats, rules out the
type (a) ineligible and type (d) duplicate violations up front. The remaining
two violation types -- (b) over-capacity and (c) overlapping games held by one
player -- are handled by ``assume(first.feasible)``, so only genuine
zero-violation inputs reach the idempotence assertions (vacuous passes are
avoided by also drawing assignments that fill rosters, below). The fixed
``default`` Hypothesis profile from ``conftest.py`` drives ``max_examples``;
this module does not override it.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from engine.eligibility import EligibilityGraph, build_graph
from engine.evaluator import evaluate
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

# Whole-second epoch range kept clear of datetime's bounds (Req 1.10).
_MIN_EPOCH = 0  # 1970-01-01T00:00:00Z
_MAX_EPOCH = 4_102_444_800  # 2100-01-01T00:00:00Z


def _whole_second_utc(sec: int) -> datetime:
    """Build an aware UTC datetime with zero microseconds from an epoch second."""
    return datetime.fromtimestamp(sec, tz=UTC)


@st.composite
def _window(draw: st.DrawFn) -> tuple[datetime, datetime]:
    """A (start, end) pair of whole-second aware UTC datetimes with start < end."""
    start_sec = draw(st.integers(min_value=_MIN_EPOCH, max_value=_MAX_EPOCH - 1))
    max_dur = _MAX_EPOCH - start_sec
    dur = draw(st.integers(min_value=1, max_value=max_dur))
    return _whole_second_utc(start_sec), _whole_second_utc(start_sec + dur)


_lat = st.floats(min_value=-90.0, max_value=90.0, allow_nan=False, allow_infinity=False)
_lon = st.floats(
    min_value=-180.0, max_value=180.0, allow_nan=False, allow_infinity=False
)


@st.composite
def _player(draw: st.DrawFn, pid: str) -> Player:
    start, end = draw(_window())
    return Player(
        id=pid, lat=draw(_lat), lon=draw(_lon), avail_start=start, avail_end=end
    )


@st.composite
def _game(draw: st.DrawFn, gid: str) -> Game:
    start, end = draw(_window())
    # Small rosters so a drawn subset of eligible edges can realistically form
    # a game, giving non-vacuous zero-violation assignments.
    lo = draw(st.integers(min_value=1, max_value=4))
    hi = draw(st.integers(min_value=lo, max_value=6))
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
    """A valid Config with a generous radius / low tau so edges are plentiful."""
    return Config(
        radius_mi=draw(
            st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False)
        ),
        tau=draw(
            st.floats(min_value=1e-3, max_value=1.0, allow_nan=False, allow_infinity=False)
        ),
        alpha=draw(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
        ),
        beta=draw(
            st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False)
        ),
        gamma=draw(
            st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False)
        ),
        seed=draw(st.integers(min_value=0, max_value=2**31 - 1)),
    )


@st.composite
def _instance(draw: st.DrawFn) -> Instance:
    """A small valid Instance: 0-8 players, 0-5 games, geometry-based edges."""
    n_players = draw(st.integers(min_value=0, max_value=8))
    n_games = draw(st.integers(min_value=0, max_value=5))
    players = tuple(draw(_player(f"p{i}")) for i in range(n_players))
    games = tuple(draw(_game(f"g{j}")) for j in range(n_games))
    config = draw(_config())
    return Instance(players=players, games=games, config=config)


def _eligible_pairs(graph: EligibilityGraph) -> list[tuple[str, str]]:
    """All Eligible_Edges of ``graph`` as ``(player_id, game_id)`` pairs."""
    return [
        (graph.player_ids[int(pi)], graph.game_ids[int(gj)])
        for pi, gj in zip(graph.pi, graph.gj)
    ]


@st.composite
def _instance_and_raw(draw: st.DrawFn) -> tuple[Instance, EligibilityGraph, list]:
    """Draw an Instance, its graph, and a duplicate-free subset of its edges.

    Selecting a subset of the Eligible_Edges (no repeats) guarantees the type
    (a) ineligible and type (d) duplicate violation counts are zero; the (b)
    over-capacity and (c) overlap counts are left to the feasibility ``assume``
    in the test body.
    """
    inst = draw(_instance())
    graph = build_graph(inst)
    pairs = _eligible_pairs(graph)
    if not pairs:
        return inst, graph, []
    # A random duplicate-free subset of the eligible edges, in a shuffled order
    # so edge-ordering independence is also exercised.
    chosen = draw(
        st.lists(
            st.sampled_from(pairs),
            unique=True,
            max_size=len(pairs),
        )
    )
    return inst, graph, chosen


@pytest.mark.criteria("5.10")
@given(data=_instance_and_raw())
def test_evaluator_idempotent_on_zero_violation(data) -> None:
    """Re-evaluating Final(R) reproduces R's result when R has zero violations."""
    inst, graph, raw = data

    first = evaluate(inst, graph, raw)

    # Idempotence is scoped to zero-violation Raw_Assignments (Req 5.10). The
    # duplicate-free eligible-edge subset already clears violation types (a) and
    # (d); require (b) over-capacity and (c) overlap to be clear too.
    assume(first.feasible)
    assert all(v == 0 for v in first.violations.values())

    # Evaluate the resulting Final_Assignment as a fresh Raw_Assignment.
    second = evaluate(inst, graph, list(first.final))

    # (1) Same Final_Assignment (Req 5.10).
    assert second.final == first.final, "Final_Assignment changed on re-evaluation"

    # (2) Same Formed_Games (Req 5.10).
    assert second.formed == first.formed, "Formed_Games changed on re-evaluation"

    # (3) Same Waitlisted_Players (Req 5.10).
    assert second.waitlisted == first.waitlisted, (
        "Waitlisted_Players changed on re-evaluation"
    )

    # (4) Same lexicographic Static_Objective (Req 5.10): equal primary count
    # and secondary quality within floating-point tolerance.
    assert second.static_obj[0] == first.static_obj[0], (
        "Static_Objective primary (formed count) changed on re-evaluation"
    )
    assert abs(second.static_obj[1] - first.static_obj[1]) <= 1e-9, (
        "Static_Objective secondary (quality) changed on re-evaluation"
    )

    # (5) Zero additional Constraint_Violations on the re-evaluation (Req 5.10).
    assert second.feasible
    assert all(v == 0 for v in second.violations.values()), (
        "re-evaluating Final(R) introduced Constraint_Violations"
    )
