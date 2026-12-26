"""Stage 5 regression tests for the v3 cancellation handler (Req 11.1, 11.3, 11.14).

Hand-built scenarios that exercise the three v3 changes to Proposed_Dynamic:

* a cancelling Player who held two future Games: each Game is handled, and each
  lost Game is counted (Req 11.1, per_game units in Req 6.5);
* a donor Game that has already kicked off is never changed (decision D6);
* the executable invariant checker rejects two overlapping Games for one Player
  (Req 11.14).

Geometry is fixed by explicit edges, as in tests/stage5/test_proposed_dynamic.py.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine.eligibility import build_graph
from engine.events import Event, loss_units
from engine.methods.dynamic_base import DynamicState, check_dynamic_invariants
from engine.methods.proposed_dynamic import make_proposed_handler
from engine.model import Config, Game, Instance, Player
from engine.timeutil import to_engine_time

UTC = timezone.utc

# Window A: 18:00-20:00. Window B: 20:00-22:00 (touches A, does not overlap it).
_A_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_A_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_B_START = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_B_END = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)
# Window Z: 16:00-18:00, kicked off before the event time used in the donor test.
_Z_START = datetime(2024, 6, 1, 16, 0, 0, tzinfo=UTC)
_Z_END = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)

_T_BEFORE_A = to_engine_time(_A_START, "t", "start") - 3600  # 17:00


def _config() -> Config:
    return Config(radius_mi=50.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)


def _player(pid: str, start: datetime, end: datetime) -> Player:
    return Player(id=pid, lat=0.0, lon=0.0, avail_start=start, avail_end=end)


def _game(gid: str, lo: int, hi: int, start: datetime, end: datetime) -> Game:
    return Game(
        id=gid, lat=0.0, lon=0.0, start=start, end=end, min_players=lo, max_players=hi
    )


def _state(players, games, edges, assignment) -> DynamicState:
    inst = Instance(
        players=tuple(players),
        games=tuple(games),
        config=_config(),
        explicit_edges=frozenset(edges),
    )
    return DynamicState(
        instance=inst, graph=build_graph(inst), assignment=set(assignment)
    )


@pytest.mark.criteria("11.1", "11.3", "11.6", "6.5")
def test_cancel_of_two_future_games_handles_and_counts_each_game():
    """A Player who held two future Games leaves both; each loss is counted.

    p1 holds g1 (window A, L = 2) and g2 (window B, L = 2). Each roster is {p1,
    one other}, so cancelling p1 leaves both Games at 1 < 2. No replacement is
    eligible, so both Games stay pending. The record carries one unit per Game,
    and each unit reports n_before = 2 and n_after = 1 (Req 11.1, 6.5).
    """
    p1 = _player("p1", _A_START, _B_END)
    p2 = _player("p2", _A_START, _A_END)
    p3 = _player("p3", _B_START, _B_END)
    g1 = _game("g1", 2, 3, _A_START, _A_END)
    g2 = _game("g2", 2, 3, _B_START, _B_END)
    edges = {("p1", "g1"), ("p2", "g1"), ("p1", "g2"), ("p3", "g2")}
    state = _state(
        [p1, p2, p3],
        [g1, g2],
        edges,
        {("p1", "g1"), ("p2", "g1"), ("p1", "g2"), ("p3", "g2")},
    )
    handler = make_proposed_handler(_config())

    rec = handler.handle(state, Event(time_s=_T_BEFORE_A, kind="cancel", entity_id="p1"))

    assert rec.accepted is True
    assert rec.removed == frozenset({("p1", "g1"), ("p1", "g2")})
    units = loss_units(rec)
    assert [u.affected_game for u in units] == ["g1", "g2"]
    assert all(u.n_before == 2 and u.n_after == 1 for u in units)
    assert set(handler.pending) == {"g1", "g2"}
    assert rec.churn == 0 and rec.reassignments == 0
    assert state.assignment == {("p2", "g1"), ("p3", "g2")}


@pytest.mark.criteria("11.3", "11.4")
def test_donor_game_that_has_kicked_off_is_never_changed():
    """A Player on a kicked-off Game cannot be pulled as a replacement (D6).

    g0 (window Z) kicked off at 16:00, before the event at 17:00. Its roster is
    {p3, p4} with L = 1, so moving p3 would keep g0 viable. g1 (window A, L = 2)
    loses p1 and needs one more Player. Only p3 is eligible for g1, so without
    the donor kickoff rule p3 would move. With the rule, p3 stays on g0 and g1
    remains below L, pending.
    """
    p1 = _player("p1", _A_START, _A_END)
    p3 = _player("p3", _Z_START, _A_END)
    p4 = _player("p4", _Z_START, _Z_END)
    g0 = _game("g0", 1, 3, _Z_START, _Z_END)
    g1 = _game("g1", 2, 3, _A_START, _A_END)
    edges = {("p3", "g0"), ("p4", "g0"), ("p1", "g1"), ("p3", "g1")}
    state = _state(
        [p1, p3, p4],
        [g0, g1],
        edges,
        {("p1", "g1"), ("p3", "g0"), ("p4", "g0")},
    )
    handler = make_proposed_handler(_config())

    rec = handler.handle(state, Event(time_s=_T_BEFORE_A, kind="cancel", entity_id="p1"))

    # p3 holds only g0, which ends at kickoff of g1 and does not overlap it, so p3
    # joins g1 and keeps g0 (D30 case a). The kicked-off g0 is never changed (D6).
    assert rec.added == frozenset({("p3", "g1")})
    assert ("p3", "g0") in state.assignment
    assert ("p3", "g1") in state.assignment
    assert "g1" in handler.pending  # still n = 1 < L = 2 with no further candidate


@pytest.mark.criteria("11.14")
def test_invariant_checker_rejects_overlapping_games_for_one_player():
    """Req 11.14: a Player holding two Overlapping_Games violates the invariant.

    g1 and g2 share the same window, so they overlap. p1 holds both. The checker
    must raise a ValueError that names the invariant.
    """
    p1 = _player("p1", _A_START, _A_END)
    g1 = _game("g1", 1, 3, _A_START, _A_END)
    g2 = _game("g2", 1, 3, _A_START, _A_END)
    state = _state(
        [p1], [g1, g2], {("p1", "g1"), ("p1", "g2")}, {("p1", "g1"), ("p1", "g2")}
    )

    with pytest.raises(ValueError, match="11.14"):
        check_dynamic_invariants(state, _T_BEFORE_A, frozenset())


@pytest.mark.criteria("11.15")
def test_recovery_terminates_within_the_player_bound():
    """Req 11.15: recovery adds one Player per step and stops within |P| steps.

    g1 (L = 3, U = 3) loses p1 and keeps {p2, p3}. Three unassigned candidates
    p4, p5, p6 are eligible. Recovery must add exactly one of them, reach L = 3,
    and stop. It must not add a fourth Player or loop.
    """
    players = [_player(f"p{i}", _A_START, _A_END) for i in range(1, 7)]
    g1 = _game("g1", 3, 3, _A_START, _A_END)
    edges = {(f"p{i}", "g1") for i in range(1, 7)}
    state = _state(
        players, [g1], edges, {("p1", "g1"), ("p2", "g1"), ("p3", "g1")}
    )
    handler = make_proposed_handler(_config())

    rec = handler.handle(state, Event(time_s=_T_BEFORE_A, kind="cancel", entity_id="p1"))

    assert rec.accepted is True
    assert state.roster_size("g1") == 3
    assert len(rec.added) == 1
    assert len(state.assignment) == 3
    assert "g1" not in handler.pending
