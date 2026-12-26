# Feature: s2-research-engine, Property 13: Final assignment and waitlist structure
"""Property test: Final_Assignment and waitlist structure (Req 5.3, 5.4, 5.6, 5.7, 5.8).

**Property 13: Final assignment and waitlist structure.**

For any Raw_Assignment the Evaluator scores with **zero Constraint_Violations**,
the following all hold (design.md, Property 13):

(a) **Final = raw restricted to formed games** -- the Final_Assignment is
    exactly the Raw_Assignment pairs whose Game is a Formed_Game; no pair of a
    Not_Formed_Game or an over-capacity Game appears (Req 5.3). With zero
    violations there are no over-capacity Games, so Final is the raw pairs of
    Formed_Games.

(b) **Linking constraint** -- no Player in the Final_Assignment is assigned to a
    Not_Formed_Game (x_ij <= y_j) (Req 5.6).

(c) **No overlap in Final** -- no Player holds two Overlapping_Games in the
    Final_Assignment (Req 5.7).

(d) **Formed-game roster bounds** -- every Game with at least one Final pair is a
    Formed_Game satisfying L_j <= n_j <= U_j (Req 5.8).

(e) **Waitlist structure** -- the Waitlisted_Players are exactly the Players
    that have at least one Eligible_Edge and no pair in the Final_Assignment,
    including any Player released by rule (a) (Req 5.4).

(f) **Raw returned unchanged** -- scoring does not mutate the Raw_Assignment the
    caller passed in (Req 5.3, "SHALL return the Raw_Assignment unchanged").

**Validates: Requirements 5.3, 5.4, 5.6, 5.7, 5.8**

Strategy: generate a valid small Instance (0-8 players, 0-5 games, no explicit
edges) exactly as the Stage 1 eligibility property tests do, build its
Eligibility_Graph, then construct a Raw_Assignment that is zero-violation *by
construction*: walk the Eligible_Edges in a drawn random order and keep an edge
only when it would not (i) exceed U_j, (ii) make the Player hold two
Overlapping_Games, or (iii) duplicate a pair already kept. Every pair added is an
Eligible_Edge, so the four Constraint_Violation types are all avoided. The test
still asserts the Evaluator reports zero violations before checking the
Property-13 invariants, so a builder bug cannot silently weaken the property.
The resulting raw assignments cover the interesting cases naturally: some Games
reach L_j and form, some fall short and are left not-formed, and surplus eligible
Players become Waitlisted_Players.

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from engine.eligibility import EligibilityGraph, build_graph
from engine.evaluator import evaluate
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

# Whole-second epoch range: a modest few-day span so game intervals and player
# windows frequently overlap (producing a mix of Overlapping_Games and
# containment relations) while staying far from datetime's representable bounds.
_DAY = 86_400
_MIN_EPOCH = 1_700_000_000  # 2023-11-14T22:13:20Z, a convenient recent instant
_MAX_EPOCH = _MIN_EPOCH + 7 * _DAY


# --------------------------------------------------------------------------- #
# Component strategies (mirrors the Stage 1 eligibility property strategies)
# --------------------------------------------------------------------------- #
def _whole_second_utc(sec: int) -> datetime:
    """Aware UTC datetime with zero microseconds from an epoch second (Req 1.10)."""
    return datetime.fromtimestamp(sec, tz=UTC)


# In-range coordinates, spread wide enough that some pairs fall inside and some
# outside the search radius so the eligibility filter yields a mix of edges.
_lat = st.floats(min_value=-80.0, max_value=80.0, allow_nan=False, allow_infinity=False)
_lon = st.floats(
    min_value=-170.0, max_value=170.0, allow_nan=False, allow_infinity=False
)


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
    return Player(
        id=pid, lat=draw(_lat), lon=draw(_lon), avail_start=start, avail_end=end
    )


@st.composite
def _game(draw: st.DrawFn, gid: str) -> Game:
    start, end = draw(_window())
    # Keep rosters small so L_j is reachable with few players and both
    # formed and not-formed outcomes arise across draws.
    lo = draw(st.integers(min_value=1, max_value=4))
    hi = draw(st.integers(min_value=lo, max_value=5))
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
    """A valid Config with r, tau, alpha spread to yield a mix of edges."""
    return Config(
        radius_mi=draw(
            st.floats(
                min_value=1.0, max_value=5000.0, allow_nan=False, allow_infinity=False
            )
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
    """Generate a valid geometry-based Instance (distinct ids, no explicit edges)."""
    n_players = draw(st.integers(min_value=0, max_value=8))
    n_games = draw(st.integers(min_value=0, max_value=5))

    players = tuple(draw(_player(f"p{i}")) for i in range(n_players))
    games = tuple(draw(_game(f"g{j}")) for j in range(n_games))
    config = draw(_config())

    return Instance(players=players, games=games, config=config)


# --------------------------------------------------------------------------- #
# Zero-violation raw-assignment builder
# --------------------------------------------------------------------------- #
def _eligible_pairs(graph: EligibilityGraph) -> list[tuple[str, str]]:
    """All Eligible_Edges as ``(player_id, game_id)`` pairs."""
    return [
        (graph.player_ids[int(graph.pi[k])], graph.game_ids[int(graph.gj[k])])
        for k in range(graph.pi.shape[0])
    ]


@st.composite
def _instance_and_raw(
    draw: st.DrawFn,
) -> tuple[Instance, EligibilityGraph, list[tuple[str, str]]]:
    """Generate an Instance, its graph, and a zero-violation Raw_Assignment.

    The raw assignment is built by walking the Eligible_Edges in a drawn
    permutation and keeping an edge only when it keeps n_j <= U_j, does not give
    the Player a second Overlapping_Game, and is not a duplicate. Every kept pair
    is an Eligible_Edge, so all four Constraint_Violation types are avoided. A
    per-edge "keep" coin lets rosters land both above and below L_j, so Games
    form and fail to form across examples.
    """
    inst = draw(_instance())
    graph = build_graph(inst)
    caps = {g.id: g.max_players for g in inst.games}
    overlaps = graph.overlap_pairs

    pairs = _eligible_pairs(graph)
    order = draw(st.permutations(pairs))

    counts: dict[str, int] = {g.id: 0 for g in inst.games}
    games_by_player: dict[str, set[str]] = {}
    raw: list[tuple[str, str]] = []
    for pid, gid in order:
        # Drawn coin: skip some eligible edges so some Games stay below L_j.
        if not draw(st.booleans()):
            continue
        if counts[gid] >= caps[gid]:
            continue  # would exceed U_j (type (b))
        held = games_by_player.get(pid, set())
        if any(frozenset((gid, other)) in overlaps for other in held):
            continue  # would create an Overlapping_Games conflict (type (c))
        raw.append((pid, gid))
        counts[gid] += 1
        held.add(gid)
        games_by_player[pid] = held

    return inst, graph, raw


# --------------------------------------------------------------------------- #
# Property 13
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("5.3", "5.4", "5.6", "5.7", "5.8")
@given(data=_instance_and_raw())
def test_final_and_waitlist_structure(
    data: tuple[Instance, EligibilityGraph, list[tuple[str, str]]],
) -> None:
    """Final/waitlist structure for a zero-violation Raw_Assignment (Property 13)."""
    inst, graph, raw = data

    # Snapshot the raw assignment to confirm the Evaluator does not mutate it.
    raw_before = copy.deepcopy(raw)

    result = evaluate(inst, graph, raw)

    # The builder guarantees zero violations; assert it (so a builder bug is
    # caught, not silently excused) rather than discarding with ``assume``.
    assert result.feasible, f"expected zero violations, got {dict(result.violations)}"
    assert all(v == 0 for v in result.violations.values())

    games_by_id = {g.id: g for g in inst.games}

    # (a) Final = raw pairs restricted to Formed_Games (Req 5.3). With zero
    # violations there are no over-capacity games, so this is the full rule.
    expected_final = {(pid, gid) for pid, gid in raw if gid in result.formed}
    assert set(result.final) == expected_final
    # Every Final pair came from the raw assignment (nothing invented).
    assert set(result.final).issubset(set(raw))

    # (b) Linking: no Final pair references a Not_Formed_Game (Req 5.6).
    for _pid, gid in result.final:
        assert gid not in result.not_formed
        assert gid not in result.over_capacity

    # (d) Every Game touched by Final is a Formed_Game with L_j <= n_j <= U_j
    # (Req 5.8). Compute n_j from the Final pairs directly.
    final_counts: dict[str, int] = {}
    for _pid, gid in result.final:
        final_counts[gid] = final_counts.get(gid, 0) + 1
    for gid, n_j in final_counts.items():
        g = games_by_id[gid]
        assert gid in result.formed
        assert g.min_players <= n_j <= g.max_players

    # (c) No Player holds two Overlapping_Games in Final (Req 5.7).
    final_games_by_player: dict[str, list[str]] = {}
    for pid, gid in result.final:
        final_games_by_player.setdefault(pid, []).append(gid)
    for held in final_games_by_player.values():
        held_sorted = sorted(set(held))
        for a_i in range(len(held_sorted)):
            for b_i in range(a_i + 1, len(held_sorted)):
                pair = frozenset((held_sorted[a_i], held_sorted[b_i]))
                assert pair not in graph.overlap_pairs

    # (e) Waitlist = players with >= 1 Eligible_Edge and no Final pair (Req 5.4).
    players_with_edge = {
        graph.player_ids[int(i)] for i in graph.pi
    }
    assigned_in_final = {pid for pid, _gid in result.final}
    expected_waitlist = {
        pid for pid in players_with_edge if pid not in assigned_in_final
    }
    assert set(result.waitlisted) == expected_waitlist
    # No waitlisted player is also in the Final (released players are allowed,
    # which the equality above already captures).
    assert set(result.waitlisted).isdisjoint(assigned_in_final)

    # (f) The Raw_Assignment the caller passed is returned unchanged (Req 5.3).
    assert raw == raw_before
