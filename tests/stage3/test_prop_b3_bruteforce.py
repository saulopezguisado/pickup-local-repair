# Feature: s2-research-engine, Property 21: B3 equals brute force
"""Property test: Baseline B3 equals the brute-force optimum (Req 8.3, 8.6).

**Property 21: B3 equals brute force.**

For every valid ``Instance`` with **1-8 Players and 1-3 Games**, Baseline B3's
Raw_Assignment achieves the same lexicographic objective as an independent
brute-force reference (:mod:`tests.reference.b3_bruteforce`): the **number of
assigned Players equals the brute-force maximum** under capacity ``Uⱼ`` and one
Game per Player, and the **total integer-scaled Edge_Cost equals the brute-force
minimum** among assignments of that assigned size, using the **same** scale
factor ``S = config.cost_scale`` and the same ``round(c * S)`` (``numpy.rint``)
rounding B3 uses (Req 8.3, 8.6).

B3's objective is scored directly from the Raw_Assignment it returns: for each
assigned ``(player, game)`` pair, the pair's integer cost is read from the very
Eligibility_Graph B3 was handed, and summed. Because multiple optimal
assignments can tie on cost, the property compares the **objective value**
``(assigned_count, total_integer_cost)`` -- not the exact assignment -- which is
all Req 8.6 pins down (it fixes the count and the minimum total cost, not a
unique tie-break).

**Validates: Requirements 8.3, 8.6**

The strategy generates valid geometry-based Instances with 1-8 Players and 1-3
Games, varied in-range coordinates, whole-second aware UTC windows/intervals
(Req 1.10), distinct ids, and a Config whose ``radius_mi``, ``tau``, and
``alpha`` are spread so instances land across the range from "almost no edges"
to "nearly complete bipartite", exercising capacity binding, ties, and partial
assignment. Game capacities ``Uⱼ`` are drawn small (1-4) so the capacity
constraint actually binds for some draws.

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden
(B3 is a polynomial min-cost-flow solve, so the full budget is cheap).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine.eligibility import build_graph
from engine.methods import b3_flow
from engine.model import Config, Game, Instance, Player
from tests.reference.b3_bruteforce import b3_brute_force_objective, b3_integer_costs

UTC = timezone.utc

# Whole-second epoch range: a few-day span so windows and intervals frequently
# overlap (exercising temporal eligibility both ways) while staying far from the
# representable datetime bounds.
_DAY = 86_400
_MIN_EPOCH = 1_700_000_000  # 2023-11-14T22:13:20Z
_MAX_EPOCH = _MIN_EPOCH + 7 * _DAY

# Coordinates spread so some player-game distances fall inside r and some out.
_lat = st.floats(min_value=-80.0, max_value=80.0, allow_nan=False, allow_infinity=False)
_lon = st.floats(min_value=-170.0, max_value=170.0, allow_nan=False, allow_infinity=False)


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
    # Small capacities so U_j actually binds on some draws. L_j does not affect
    # B3 (no minimum-roster constraint in the B3 network), but must satisfy
    # 1 <= L <= U for a valid Game.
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
    """A valid Config with r, tau, alpha spread to yield a mix of edge densities."""
    return Config(
        radius_mi=draw(
            st.floats(min_value=1.0, max_value=5000.0, allow_nan=False, allow_infinity=False)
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
    )


@st.composite
def _instance(draw: st.DrawFn) -> Instance:
    """A valid geometry-based Instance with 1-8 Players and 1-3 Games (Req 8.6)."""
    n_players = draw(st.integers(min_value=1, max_value=8))
    n_games = draw(st.integers(min_value=1, max_value=3))

    players = tuple(draw(_player(f"p{i}")) for i in range(n_players))
    games = tuple(draw(_game(f"g{j}")) for j in range(n_games))
    config = draw(_config())

    return Instance(players=players, games=games, config=config)


def _b3_objective_from_raw(graph, raw, scale: int) -> tuple[int, int]:
    """Score B3's own Raw_Assignment as ``(assigned_count, total_integer_cost)``.

    Reads each assigned pair's integer cost from the same graph B3 solved over,
    using the identical ``round(c * S)`` (``numpy.rint``) B3 uses, so B3's actual
    output is scored on the exact numbers the brute force scores (Req 8.6).
    """
    int_costs = b3_integer_costs(graph, scale)
    total = 0
    for pid, gid in raw:
        idx = graph.lookup(pid, gid)
        assert idx is not None, f"B3 assigned non-eligible pair {(pid, gid)!r}"
        total += int(int_costs[idx])
    return (len(raw), total)


@pytest.mark.criteria("8.3", "8.6")
@given(inst=_instance())
def test_b3_equals_brute_force(inst: Instance) -> None:
    """B3's (assigned, total integer cost) equals the brute-force optimum."""
    graph = build_graph(inst)
    scale = int(inst.config.cost_scale)

    # Run B3's core over the Instance and its graph. core returns
    # (raw, reported_obj, solver_info); we score the raw assignment ourselves.
    raw, _reported_obj, solver_info = b3_flow.core_one_game_flow(inst, graph)

    b3_obj = _b3_objective_from_raw(graph, raw, scale)

    capacities = {g.id: int(g.max_players) for g in inst.games}
    ref_obj = b3_brute_force_objective(graph, capacities, scale)

    assert b3_obj == ref_obj, (
        "B3 objective (assigned, int_cost) does not match brute force: "
        f"B3={b3_obj}, brute_force={ref_obj}"
    )

    # B3's own self-reported objective (solver_info) must agree with the
    # assignment it returned: same assigned count and same optimal integer cost.
    assert solver_info is not None
    assert solver_info["assigned"] == b3_obj[0]
    assert int(solver_info["optimal_cost"]) == b3_obj[1]
