"""Stage 5 unit tests for the V3.A16 candidate rule (decision D30), Req 11.3 and 11.4.

A candidate for an under-filled Game j is classified by the Games it holds that
overlap j:

* case (a): no overlapping Game. The candidate joins j and leaves every Game it
  holds, so a Game that does not overlap j is kept.
* case (b): exactly one overlapping Game k. The candidate moves from k, and only
  if the donor rule holds (k has not kicked off, and n_k - 1 >= L_k).
* two or more overlapping Games: the candidate is excluded.

Every scenario uses an explicit edge set, so every Edge_Cost is 0 (Req 4.7). With
gamma = 1 the Algorithm 2 scores are exact: case (a) scores 0 and case (b) scores
-2. After each handler call the tests run the executable invariant checker
(Req 11.14) and the Evaluator, which must report zero Constraint_Violations.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.events import Event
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
# Long window 18:00-22:00 that overlaps both 18:00-19:00 and 20:00-21:00.
_LONG_END = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)
# Two short windows that overlap the long window but not each other.
_H1_END = datetime(2024, 6, 1, 19, 0, 0, tzinfo=UTC)
_H2_START = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_H2_END = datetime(2024, 6, 1, 21, 0, 0, tzinfo=UTC)
# Window that kicks off at 16:30, before the event time, and overlaps window A.
_EARLY_START = datetime(2024, 6, 1, 16, 30, 0, tzinfo=UTC)
_EARLY_END = datetime(2024, 6, 1, 18, 30, 0, tzinfo=UTC)

_KICKOFF_S = to_engine_time(_A_START, "g", "start")
# Event time 17:00: before every kickoff in these scenarios except _EARLY.
_T0 = _KICKOFF_S - 3600


def _config() -> Config:
    return Config(radius_mi=50.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)


def _player(pid: str) -> Player:
    """A Player at the origin, available across every window used here."""
    return Player(id=pid, lat=0.0, lon=0.0, avail_start=_A_START, avail_end=_B_END)


def _game(
    gid: str,
    lo: int,
    hi: int,
    *,
    start: datetime = _A_START,
    end: datetime = _A_END,
) -> Game:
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


def _cancel(pid: str, t: int = _T0) -> Event:
    return Event(time_s=t, kind="cancel", entity_id=pid)


def _assert_clean(state: DynamicState, event: Event, rec) -> None:
    """Invariant checker (Req 11.14) and Evaluator (Req 5.1) report no violations."""
    check_dynamic_invariants(state, event.time_s, rec.added)
    result = evaluate(state.instance, state.graph, sorted(state.assignment))
    assert result.violations == {
        "ineligible": 0,
        "over_capacity": 0,
        "overlap": 0,
        "duplicate": 0,
    }
    assert result.feasible is True


# ---------------------------------------------------------------------------
# Case (a): a free candidate joins and keeps its non-overlapping Game
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4")
def test_free_candidate_holding_non_overlapping_game_joins_without_leaving_it():
    """A candidate whose Game only touches j joins j and keeps that Game.

    gB (18:00-20:00, L = 2) holds {p2, p4}; cancelling p4 leaves {p2}. p3 is
    eligible for gB and holds gA (20:00-22:00), which does not overlap gB. p3
    joins gB (score 1 - gamma = 0) and stays on gA, so gA keeps {p3, p5}. The
    move leaves no donor, so the donor viability check does not apply.
    """
    players = [_player(f"p{i}") for i in (2, 3, 4, 5)]
    gB = _game("gB", 2, 3)
    gA = _game("gA", 2, 3, start=_B_START, end=_B_END)
    edges = {("p2", "gB"), ("p4", "gB"), ("p3", "gB"), ("p3", "gA"), ("p5", "gA")}
    assignment = {("p2", "gB"), ("p4", "gB"), ("p3", "gA"), ("p5", "gA")}
    state = _state(players, [gA, gB], edges, assignment)
    handler = make_proposed_handler(_config())

    assert handler._candidates(state, "gB", "p4", _T0) == [(0.0, "p3", None)]

    event = _cancel("p4")
    rec = handler.handle(state, event)

    assert rec.accepted is True
    assert rec.added == frozenset({("p3", "gB")})
    assert rec.removed == frozenset({("p4", "gB")})
    assert state.assignment == {
        ("p2", "gB"), ("p3", "gB"), ("p3", "gA"), ("p5", "gA"),
    }
    assert state.roster_size("gA") == 2
    assert rec.recovered_at_s == _T0
    assert rec.churn == 1
    assert rec.reassignments == 1
    assert "gB" not in handler.pending
    _assert_clean(state, event, rec)


# ---------------------------------------------------------------------------
# Case (b): a single overlapping holder moves from its donor
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4")
def test_single_overlapping_holder_moves_when_donor_stays_viable():
    """A candidate holding one overlapping Game moves from it when the donor allows.

    gJ and gK both run 18:00-20:00, so they overlap. gJ (L = 2) holds {p2, p4};
    cancelling p4 leaves {p2}. p3 is the only candidate and holds gK, which has
    kicked off after the event time (18:00 > 17:00) and has n = 3, so
    n - 1 = 2 >= L_K. p3 moves from gK to gJ (score -2), and gK keeps {p5, p6}
    at exactly L_K = 2.
    """
    players = [_player(f"p{i}") for i in (2, 3, 4, 5, 6)]
    gJ = _game("gJ", 2, 3)
    gK = _game("gK", 2, 3)
    edges = {
        ("p2", "gJ"), ("p4", "gJ"), ("p3", "gJ"),
        ("p3", "gK"), ("p5", "gK"), ("p6", "gK"),
    }
    assignment = {("p2", "gJ"), ("p4", "gJ"), ("p3", "gK"), ("p5", "gK"), ("p6", "gK")}
    state = _state(players, [gJ, gK], edges, assignment)
    handler = make_proposed_handler(_config())

    assert handler._candidates(state, "gJ", "p4", _T0) == [(-2.0, "p3", "gK")]

    event = _cancel("p4")
    rec = handler.handle(state, event)

    assert rec.accepted is True
    assert rec.added == frozenset({("p3", "gJ")})
    assert rec.removed == frozenset({("p4", "gJ"), ("p3", "gK")})
    assert state.assignment == {
        ("p2", "gJ"), ("p3", "gJ"), ("p5", "gK"), ("p6", "gK"),
    }
    assert state.roster_size("gK") == 2
    assert rec.recovered_at_s == _T0
    assert rec.churn == 1
    assert rec.reassignments == 1
    _assert_clean(state, event, rec)


@pytest.mark.criteria("11.3", "11.4")
def test_single_overlapping_holder_is_not_moved_when_donor_would_drop_below_l():
    """A single overlapping holder is not a candidate if its donor would fall below L.

    gK (L = 2) holds {p3, p5}, so n - 1 = 1 < 2 if p3 leaves. p3 is the only
    candidate for gJ, so gJ finds no candidate, keeps {p2}, and stays pending.
    gK is not changed.
    """
    players = [_player(f"p{i}") for i in (2, 3, 4, 5)]
    gJ = _game("gJ", 2, 3)
    gK = _game("gK", 2, 3)
    edges = {("p2", "gJ"), ("p4", "gJ"), ("p3", "gJ"), ("p3", "gK"), ("p5", "gK")}
    assignment = {("p2", "gJ"), ("p4", "gJ"), ("p3", "gK"), ("p5", "gK")}
    state = _state(players, [gJ, gK], edges, assignment)
    handler = make_proposed_handler(_config())

    assert handler._candidates(state, "gJ", "p4", _T0) == []

    event = _cancel("p4")
    rec = handler.handle(state, event)

    assert rec.accepted is True
    assert rec.added == frozenset()
    assert rec.recovered_at_s is None
    assert state.assignment == {("p2", "gJ"), ("p3", "gK"), ("p5", "gK")}
    assert "gJ" in handler.pending
    _assert_clean(state, event, rec)


# ---------------------------------------------------------------------------
# Two or more overlapping Games: excluded
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4")
def test_candidate_holding_two_overlapping_games_is_excluded():
    """A candidate holding two Games that both overlap j is never a candidate.

    gJ (18:00-22:00, L = 2) holds {p2, p4}. p3 holds gK1 (18:00-19:00) and gK2
    (20:00-21:00). Both overlap gJ, while gK1 and gK2 do not overlap each other,
    so the assignment is valid. Each donor would stay viable on its own
    (L = 1), so only the two-overlapping rule excludes p3. gJ stays at {p2}.
    """
    players = [_player(f"p{i}") for i in (2, 3, 4)]
    gJ = _game("gJ", 2, 3, end=_LONG_END)
    gK1 = _game("gK1", 1, 3, end=_H1_END)
    gK2 = _game("gK2", 1, 3, start=_H2_START, end=_H2_END)
    edges = {
        ("p2", "gJ"), ("p4", "gJ"), ("p3", "gJ"),
        ("p3", "gK1"), ("p3", "gK2"),
    }
    assignment = {("p2", "gJ"), ("p4", "gJ"), ("p3", "gK1"), ("p3", "gK2")}
    state = _state(players, [gJ, gK1, gK2], edges, assignment)
    handler = make_proposed_handler(_config())

    assert handler._candidates(state, "gJ", "p4", _T0) == []

    event = _cancel("p4")
    rec = handler.handle(state, event)

    assert rec.accepted is True
    assert rec.added == frozenset()
    assert ("p3", "gJ") not in state.assignment
    assert state.assignment == {("p2", "gJ"), ("p3", "gK1"), ("p3", "gK2")}
    assert "gJ" in handler.pending
    _assert_clean(state, event, rec)


# ---------------------------------------------------------------------------
# Donor guard holds after each move
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4")
def test_donor_guard_is_rechecked_after_each_move():
    """Each move re-checks the donor rule, so a donor that reaches L is then blocked.

    gJ (L = 4, U = 5) holds {p2, p4}; cancelling p4 leaves {p2}, so 3 more are
    needed. The candidates are p12 (unassigned, score 0), p3 and p6 (both on gK,
    L = 2, n = 3, score -2) and p8 (on gM, L = 1, n = 2, score -2).

    The order is p12, then p3 (ties by id). After p3 moves, gK drops to n = 2 = L,
    so p6 is no longer a candidate. p8 then moves from gM (n = 1 = L) and gJ
    reaches L = 4. Every donor stays at or above its L.
    """
    players = [_player(f"p{i}") for i in (2, 3, 4, 6, 7, 8, 10, 12)]
    gJ = _game("gJ", 4, 5)
    gK = _game("gK", 2, 3)
    gM = _game("gM", 1, 2)
    edges = {
        ("p2", "gJ"), ("p4", "gJ"), ("p12", "gJ"), ("p3", "gJ"),
        ("p6", "gJ"), ("p8", "gJ"),
        ("p3", "gK"), ("p6", "gK"), ("p7", "gK"),
        ("p8", "gM"), ("p10", "gM"),
    }
    assignment = {
        ("p2", "gJ"), ("p4", "gJ"),
        ("p3", "gK"), ("p6", "gK"), ("p7", "gK"),
        ("p8", "gM"), ("p10", "gM"),
    }
    state = _state(players, [gJ, gK, gM], edges, assignment)
    handler = make_proposed_handler(_config())

    assert handler._candidates(state, "gJ", "p4", _T0) == [
        (0.0, "p12", None),
        (-2.0, "p3", "gK"),
        (-2.0, "p6", "gK"),
        (-2.0, "p8", "gM"),
    ]

    event = _cancel("p4")
    rec = handler.handle(state, event)

    assert rec.accepted is True
    assert rec.added == frozenset({("p12", "gJ"), ("p3", "gJ"), ("p8", "gJ")})
    assert rec.removed == frozenset({("p4", "gJ"), ("p3", "gK"), ("p8", "gM")})
    assert state.assignment == {
        ("p2", "gJ"), ("p12", "gJ"), ("p3", "gJ"), ("p8", "gJ"),
        ("p6", "gK"), ("p7", "gK"),
        ("p10", "gM"),
    }
    assert state.roster_size("gJ") == 4
    assert state.roster_size("gK") == 2
    assert state.roster_size("gM") == 1
    assert rec.recovered_at_s == _T0
    _assert_clean(state, event, rec)


# ---------------------------------------------------------------------------
# Donor kickoff rule still applies to case (b)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4")
def test_overlapping_holder_of_kicked_off_game_is_not_moved():
    """A candidate whose overlapping Game has already kicked off is not moved (D6).

    gK runs 16:30-18:30, so it kicked off before the 17:00 event and overlaps gJ.
    p3 holds gK and is the only candidate for gJ. Its donor rule fails on the
    kickoff check, so p3 stays on gK and gJ stays pending at {p2}.
    """
    players = [_player(f"p{i}") for i in (2, 3, 4)]
    gJ = _game("gJ", 2, 3)
    gK = _game("gK", 1, 3, start=_EARLY_START, end=_EARLY_END)
    edges = {("p2", "gJ"), ("p4", "gJ"), ("p3", "gJ"), ("p3", "gK")}
    assignment = {("p2", "gJ"), ("p4", "gJ"), ("p3", "gK")}
    state = _state(players, [gJ, gK], edges, assignment)
    handler = make_proposed_handler(_config())

    assert handler._candidates(state, "gJ", "p4", _T0) == []

    event = _cancel("p4")
    rec = handler.handle(state, event)

    assert rec.accepted is True
    assert rec.added == frozenset()
    assert ("p3", "gK") in state.assignment
    assert ("p3", "gJ") not in state.assignment
    assert "gJ" in handler.pending
    _assert_clean(state, event, rec)
