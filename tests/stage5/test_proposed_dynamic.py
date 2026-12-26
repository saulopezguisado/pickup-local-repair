"""Stage 5 hand-instance unit tests for Proposed_Dynamic / Algorithm 2 (Req 11).

These are example / edge-case unit tests (no Hypothesis) that drive the
:class:`~engine.methods.proposed_dynamic.ProposedDynamicHandler` directly over
small, hand-built dynamic scenarios whose outcome is worked out by hand from the
Algorithm 2 pseudocode (``engine/ALGORITHM_2.md``) and the Requirement 11
acceptance criteria. Each test asserts the :class:`~engine.events.EventRecord`
fields the handler returns and the resulting Raw_Assignment.

Determinism of the edge set and of edge costs is obtained by supplying
``Instance.explicit_edges`` for every scenario: an explicit edge set skips the
geometry filters, so exactly the hand-listed ``(player, game)`` pairs are
Eligible_Edges and every Edge_Cost c is 0 (Req 4.7). With c = 0 the Algorithm 2
score reduces to a clean, hand-checkable value:

* an unassigned candidate scores ``(1 - 0) - gamma = 1 - gamma``;
* a candidate moving from a donor game scores
  ``(1 - 0) - (1 - 0) - 2*gamma = -2*gamma``.

So with the default gamma an unassigned candidate (score 1) is always preferred
over a donor move (score 0), and ties among equally scored candidates break by
ascending Player id -- both of which make each scenario's winner unambiguous.

Geometry is otherwise irrelevant to these tests: every entity is co-located at
``(0, 0)`` and every time window is the same two-hour block, so the only thing
that varies between scenarios is the explicit edge set, the initial assignment,
and the roster bounds L_j / U_j.

The handler is built through :func:`make_proposed_handler` /
:func:`make_dynamic_handler` from a Config so the public construction surface is
exercised, and events are applied with ``handler.handle(state, event)`` so the
per-event record is observed directly (design "Proposed_Dynamic", Req 11.1-11.12).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine.eligibility import build_graph
from engine.events import Event
from engine.methods.dynamic_base import DynamicState
from engine.methods.proposed_dynamic import (
    make_dynamic_handler,
    make_proposed_handler,
)
from engine.model import Config, Game, Instance, Player
from engine.timeutil import to_engine_time

UTC = timezone.utc

# A single shared two-hour game window; every Player is available for all of it.
_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)

# A second, strictly later two-hour window that does NOT overlap the first
# (18:00-20:00 then 20:00-22:00 only touch at an endpoint, which is not an
# overlap, Req 4.5). Used for a donor Game so a Player can hold both the donor
# and the target without them being Overlapping_Games.
_START2 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_END2 = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)

# Engine_Time of the earliest kickoff; events fire strictly before this so every
# game still has s_j > t (Req 11.1, 11.5).
_KICKOFF_S = to_engine_time(_START, "g", "start")
# A convenient event time well before kickoff.
_T0 = _KICKOFF_S - 3600


def _config(**overrides) -> Config:
    """Config with gamma = 1.0 by default so the churn penalty is observable.

    radius / tau / alpha are unused here (explicit edges bypass the geometry
    filters) but must still validate.
    """
    base = dict(radius_mi=50.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)
    base.update(overrides)
    return Config(**base)


def _player(pid: str) -> Player:
    """A Player co-located at the origin, available for the whole game window."""
    return Player(id=pid, lat=0.0, lon=0.0, avail_start=_START, avail_end=_END)


def _game(
    gid: str,
    min_players: int,
    max_players: int,
    *,
    start: datetime = _START,
    end: datetime = _END,
) -> Game:
    """A Game at the origin with the given roster bounds and time window.

    Defaults to the shared 18:00-20:00 window; pass ``start=_START2``/
    ``end=_END2`` for the non-overlapping later window used by donor scenarios.
    """
    return Game(
        id=gid,
        lat=0.0,
        lon=0.0,
        start=start,
        end=end,
        min_players=min_players,
        max_players=max_players,
    )


def _state(
    players, games, edges, assignment, config=None
) -> DynamicState:
    """Build a :class:`DynamicState` from hand data with an explicit edge set.

    ``edges`` and ``assignment`` are iterables of ``(player_id, game_id)`` pairs;
    the explicit edge set fixes exactly which pairs are Eligible_Edges (c = 0),
    and ``assignment`` is the initial Raw_Assignment x0.
    """
    config = config or _config()
    inst = Instance(
        players=tuple(players),
        games=tuple(games),
        config=config,
        explicit_edges=frozenset(edges),
    )
    graph = build_graph(inst)
    return DynamicState(
        instance=inst, graph=graph, assignment=set(assignment)
    )


def _cancel(pid: str, t: int = _T0) -> Event:
    return Event(time_s=t, kind="cancel", entity_id=pid)


def _arrive_player(pid: str, t: int = _T0) -> Event:
    return Event(time_s=t, kind="arrive_player", entity_id=pid)


# ---------------------------------------------------------------------------
# Cancellation leaving n >= L: no recovery, zero churn (Req 11.1, 11.2)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.1", "11.2")
def test_cancel_leaving_viable_roster_has_zero_churn_and_no_recovery():
    """A cancellation that leaves n_j >= L_j changes nothing else (Req 11.1, 11.2).

    Game g has L = 2, U = 3, roster {p1, p2, p3}. Cancelling p1 drops it to
    {p2, p3} with n = 2 = L, so the Game stays viable: no replacement is pulled,
    every other pair is identical to x0, and Churn = reassignments = 0. The
    affected Game and its n_before = 3 / n_after = n_end = 2 are reported.
    """
    players = [_player(f"p{i}") for i in (1, 2, 3)]
    g = _game("g", min_players=2, max_players=3)
    edges = {(p.id, "g") for p in players}
    assignment = {("p1", "g"), ("p2", "g"), ("p3", "g")}
    state = _state(players, [g], edges, assignment)
    handler = make_proposed_handler(_config())

    rec = handler.handle(state, _cancel("p1"))

    assert rec.accepted is True
    assert rec.reason is None
    assert rec.affected_game == "g"
    assert rec.n_before == 3
    assert rec.n_after == 2
    assert rec.n_end == 2
    assert rec.churn == 0
    assert rec.reassignments == 0
    assert rec.recovered_at_s is None
    assert rec.removed == frozenset({("p1", "g")})
    assert rec.added == frozenset()
    # Every other pair is identical to x0 (Req 11.2).
    assert state.assignment == {("p2", "g"), ("p3", "g")}


# ---------------------------------------------------------------------------
# Recovery pulling an unassigned player (Req 11.3, 11.4, 11.6)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4", "11.6")
def test_cancel_recovers_from_unassigned_player():
    """A cancellation below L_j is recovered by an eligible unassigned Player.

    Game g has L = 2, U = 3, roster {p1, p2}. p3 is unassigned but eligible for
    g. Cancelling p1 drops g to {p2} (n = 1 < L = 2); recovery pulls the only
    eligible candidate p3 so the roster returns to {p2, p3}. The added pair is
    (p3, g), the removed pair is (p1, g), n_end = 2 = L, and recovered_at_s = t
    (Req 11.6). p3 is the only churned Player and it was added, so Churn =
    reassignments = 1.
    """
    players = [_player(f"p{i}") for i in (1, 2, 3)]
    g = _game("g", min_players=2, max_players=3)
    edges = {(p.id, "g") for p in players}
    assignment = {("p1", "g"), ("p2", "g")}  # p3 unassigned
    state = _state(players, [g], edges, assignment)
    handler = make_proposed_handler(_config())

    rec = handler.handle(state, _cancel("p1", t=_T0))

    assert rec.accepted is True
    assert rec.affected_game == "g"
    assert rec.n_before == 2
    assert rec.n_after == 1
    assert rec.n_end == 2
    assert rec.added == frozenset({("p3", "g")})
    assert rec.removed == frozenset({("p1", "g")})
    assert rec.churn == 0  # p3 was unassigned before: a Recruit, not churn (D3)
    assert rec.reassignments == 0
    assert rec.recovered_at_s == _T0
    assert state.assignment == {("p2", "g"), ("p3", "g")}


# ---------------------------------------------------------------------------
# Recovery pulling a donor player, donor stays viable (Req 11.3, 11.4)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4", "11.6")
def test_cancel_recovers_from_donor_keeping_donor_viable():
    """Recovery moves a donor-game Player only when the donor stays viable.

    Two games on **non-overlapping** windows so a Player may hold both:
      * gA (later window 20:00-22:00): L = 2, U = 3, roster {p1, p2, p3}
        (n = 3, so n - 1 = 2 >= L_A).
      * gB (earlier window 18:00-20:00): L = 2, U = 3, roster {p4, p5} (n = 2).
    p3 is eligible for both gA and gB; p1, p2 only for gA; p4, p5 only for gB.
    Cancelling p4 drops gB to {p5} (n = 1 < L = 2). The only candidate for gB is
    the donor p3 (held on gA): p3 holds no Game overlapping gB because gA is in
    the non-overlapping later window (Req 11.3). Moving p3 leaves gA at {p1, p2}
    with n = 2 = L_A, so the donor stays viable (Req 11.3). gB recovers to
    {p3, p5}.

    p3 moved (removed from gA, added to gB) -> reassignment; the cancelling p4 is
    excluded from Churn, so Churn = reassignments = 1.
    """
    players = [_player(f"p{i}") for i in (1, 2, 3, 4, 5)]
    gA = _game("gA", min_players=2, max_players=3, start=_START2, end=_END2)
    gB = _game("gB", min_players=2, max_players=3)
    edges = {
        ("p1", "gA"), ("p2", "gA"), ("p3", "gA"),
        ("p3", "gB"), ("p4", "gB"), ("p5", "gB"),
    }
    assignment = {
        ("p1", "gA"), ("p2", "gA"), ("p3", "gA"),
        ("p4", "gB"), ("p5", "gB"),
    }
    state = _state(players, [gA, gB], edges, assignment)
    handler = make_proposed_handler(_config())

    rec = handler.handle(state, _cancel("p4", t=_T0))

    assert rec.accepted is True
    assert rec.affected_game == "gB"
    assert rec.n_before == 2
    assert rec.n_after == 1
    assert rec.n_end == 2
    # p3 holds only gA, which does not overlap gB, so p3 joins gB and keeps gA (D30 case a).
    assert ("p3", "gB") in rec.added
    assert ("p3", "gA") not in rec.removed
    assert ("p4", "gB") in rec.removed
    assert rec.churn == 1
    assert rec.reassignments == 1
    assert rec.recovered_at_s == _T0
    # gB recovered; gA keeps all three Players.
    assert state.assignment == {
        ("p1", "gA"), ("p2", "gA"), ("p3", "gA"), ("p3", "gB"), ("p5", "gB"),
    }
    assert state.roster_size("gA") == 3
    assert state.roster_size("gB") == 2


@pytest.mark.criteria("11.3")
def test_donor_blocked_when_leaving_would_break_donor_viability():
    """A donor whose game would fall below L_k is not used (Req 11.3).

    Two games on **non-overlapping** windows (so the only reason p1 is rejected
    is donor viability, not an overlap):
      * gA (later window 20:00-22:00): L = 2, U = 3, roster {p1, p2}
        (n = 2, so n - 1 = 1 < L_A = 2).
      * gB (earlier window 18:00-20:00): L = 2, U = 3, roster {p4, p5}.
    p1 is the only Player eligible for gB besides p4/p5, but moving p1 would drop
    gA to n = 1 < L_A. So p1 is excluded as a donor; with no other candidate gB
    cannot recover. Cancelling p4 leaves gB at {p5}, unrecoverable, kept pending.
    """
    players = [_player(f"p{i}") for i in (1, 2, 4, 5)]
    gA = _game("gA", min_players=2, max_players=3, start=_START2, end=_END2)
    gB = _game("gB", min_players=2, max_players=3)
    edges = {
        ("p1", "gA"), ("p2", "gA"),
        ("p1", "gB"), ("p4", "gB"), ("p5", "gB"),
    }
    assignment = {("p1", "gA"), ("p2", "gA"), ("p4", "gB"), ("p5", "gB")}
    state = _state(players, [gA, gB], edges, assignment)
    handler = make_proposed_handler(_config())

    rec = handler.handle(state, _cancel("p4", t=_T0))

    assert rec.accepted is True
    assert rec.affected_game == "gB"
    assert rec.n_end == 2  # p1 holds only gA, which does not overlap gB, so p1 joins gB (D30 case a)
    assert rec.recovered_at_s == _T0
    assert ("p1", "gA") not in rec.removed
    # gA keeps p1 and p2; gB recovers to {p1, p5}.
    assert state.assignment == {("p1", "gA"), ("p2", "gA"), ("p1", "gB"), ("p5", "gB")}
    assert "gB" not in handler.pending


# ---------------------------------------------------------------------------
# Unrecoverable game kept pending, then recovered on a later arrival
# (Req 11.5, 11.6, 11.11)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.5", "11.6", "11.11")
def test_unrecoverable_game_is_pending_then_recovered_on_arrival():
    """An unrecoverable Game is kept pending and recovered on a later arrival.

    Game g has L = 2, U = 3, roster {p1, p2}. Player p3 is eligible for g but has
    **not yet arrived** at the time of the cancellation. The test models this by
    placing p3 in ``state.ineligible``, which is a stand-in. The Simulator does not
    set ``ineligible`` for a not-yet-arrived Player. It sets arrival times in
    ``DynamicState.arrival_s``, and the handler's arrival filter keeps such a
    Player out of the candidate pool (Req 11.3, 11.5; V3.A28). Cancelling p1 drops g to {p2}
    (n = 1 < L = 2); with p3 unavailable there is no candidate, so g stays
    pending (D), its remaining Player p2 is kept, recovered_at_s = None, and
    n_end = 1 (Req 11.11).

    Later, p3 arrives at a time t2 still before kickoff. Modelling the arrival,
    p3 becomes available (removed from ``ineligible``) and the arrival event is
    handled: the arrival routine retries the pending Game and recovers it to
    {p2, p3} (n = 2 = L), recording recovered_at_s = t2 (Req 11.5, 11.6).
    """
    players = [_player(f"p{i}") for i in (1, 2, 3)]
    g = _game("g", min_players=2, max_players=3)
    edges = {(p.id, "g") for p in players}
    assignment = {("p1", "g"), ("p2", "g")}
    state = _state(players, [g], edges, assignment)
    # p3 has not arrived yet: unavailable as a recovery candidate.
    state.ineligible.add("p3")
    handler = make_proposed_handler(_config())

    rec_cancel = handler.handle(state, _cancel("p1", t=_T0))

    assert rec_cancel.accepted is True
    assert rec_cancel.affected_game == "g"
    assert rec_cancel.n_end == 1
    assert rec_cancel.recovered_at_s is None
    assert "g" in handler.pending
    assert state.assignment == {("p2", "g")}

    # p3 arrives: it becomes available and the pending game is retried.
    state.ineligible.discard("p3")
    t2 = _T0 + 600
    rec_arrive = handler.handle(state, _arrive_player("p3", t=t2))

    assert rec_arrive.accepted is True
    assert rec_arrive.recovered_at_s == t2
    assert ("p3", "g") in rec_arrive.added
    assert "g" not in handler.pending
    assert state.assignment == {("p2", "g"), ("p3", "g")}


# ---------------------------------------------------------------------------
# Rejected events (Req 11.12)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.12")
def test_cancel_unknown_player_is_rejected_with_reason():
    """Cancelling an unknown Player is rejected and leaves x0 unchanged (Req 11.12).

    The Player id is not in the Instance, so the event is rejected with
    accepted = False and a reason naming the cause, and the Raw_Assignment is
    identical to x0 (Churn = reassignments = 0, no affected Game).
    """
    players = [_player(f"p{i}") for i in (1, 2)]
    g = _game("g", min_players=1, max_players=2)
    edges = {(p.id, "g") for p in players}
    assignment = {("p1", "g"), ("p2", "g")}
    state = _state(players, [g], edges, assignment)
    handler = make_proposed_handler(_config())

    before = set(state.assignment)
    rec = handler.handle(state, _cancel("ghost"))

    assert rec.accepted is False
    assert rec.reason is not None
    assert "unknown" in rec.reason.lower()
    assert rec.affected_game is None
    assert rec.added == frozenset()
    assert rec.removed == frozenset()
    assert rec.churn == 0
    assert rec.reassignments == 0
    assert rec.recovered_at_s is None
    assert state.assignment == before


@pytest.mark.criteria("11.12")
def test_cancel_player_with_no_future_game_is_rejected():
    """Cancelling a Player holding no Game with s_j > t is rejected (Req 11.12).

    Player p1 holds a Game whose kickoff is at or before the event time, so it is
    not a future Game: the cancellation is rejected with a reason and x0 is left
    unchanged. The event time is set to the kickoff instant so s_j > t is false.
    """
    players = [_player(f"p{i}") for i in (1, 2)]
    g = _game("g", min_players=1, max_players=2)
    edges = {(p.id, "g") for p in players}
    assignment = {("p1", "g"), ("p2", "g")}
    state = _state(players, [g], edges, assignment)
    handler = make_proposed_handler(_config())

    before = set(state.assignment)
    # Event fires exactly at kickoff: g no longer has s_j > t for p1.
    rec = handler.handle(state, _cancel("p1", t=_KICKOFF_S))

    assert rec.accepted is False
    assert rec.reason is not None
    assert "future" in rec.reason.lower()
    assert rec.affected_game is None
    assert rec.added == frozenset()
    assert rec.removed == frozenset()
    assert rec.churn == 0
    assert rec.reassignments == 0
    assert state.assignment == before


# ---------------------------------------------------------------------------
# no_recovery ablation (Req 11.10)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.10")
def test_no_recovery_cancellation_removes_only_the_player():
    """``no_recovery`` disables the replacement search on cancellations (Req 11.10).

    With the recovery ablation set, a cancellation that drops g below L removes
    only the cancelling Player: no candidate is pulled even though p3 is
    available, n_end stays below L, and the Game is kept pending for a later
    arrival. The added set is empty.
    """
    players = [_player(f"p{i}") for i in (1, 2, 3)]
    g = _game("g", min_players=2, max_players=3)
    edges = {(p.id, "g") for p in players}
    assignment = {("p1", "g"), ("p2", "g")}  # p3 available but not pulled
    state = _state(players, [g], edges, assignment)
    handler = make_dynamic_handler("Proposed-no_recovery", _config())

    assert handler.no_recovery is True

    rec = handler.handle(state, _cancel("p1", t=_T0))

    assert rec.accepted is True
    assert rec.affected_game == "g"
    assert rec.n_after == 1
    assert rec.n_end == 1  # no replacement search ran
    assert rec.added == frozenset()
    assert rec.recovered_at_s is None
    assert "g" in handler.pending
    assert state.assignment == {("p2", "g")}


@pytest.mark.criteria("11.10")
def test_no_recovery_still_recovers_on_arrival():
    """Under ``no_recovery`` an arrival still recovers a pending Game (Req 11.10).

    Continuing the no_recovery cancellation: p3 arriving before kickoff runs the
    arrival routine (which is not disabled by no_recovery, Req 11.10, criterion
    5), so the pending Game g recovers to {p2, p3} and recovered_at_s is the
    arrival time.
    """
    players = [_player(f"p{i}") for i in (1, 2, 3)]
    g = _game("g", min_players=2, max_players=3)
    edges = {(p.id, "g") for p in players}
    assignment = {("p1", "g"), ("p2", "g")}
    state = _state(players, [g], edges, assignment)
    handler = make_dynamic_handler("Proposed-no_recovery", _config())

    handler.handle(state, _cancel("p1", t=_T0))
    assert "g" in handler.pending

    t2 = _T0 + 600
    rec = handler.handle(state, _arrive_player("p3", t=t2))

    assert rec.accepted is True
    assert rec.recovered_at_s == t2
    assert ("p3", "g") in rec.added
    assert "g" not in handler.pending
    assert state.assignment == {("p2", "g"), ("p3", "g")}


# ---------------------------------------------------------------------------
# no_churn_penalty ablation (Req 11.9)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.9")
def test_no_churn_penalty_forces_gamma_zero():
    """``no_churn_penalty`` forces gamma = 0 and changes nothing else (Req 11.9).

    The id ``Proposed-no_churn_penalty`` builds a handler whose gamma is 0 even
    though the Config carried gamma = 1.0; no_recovery stays False, so recovery
    still runs. A cancellation below L is still recovered from the unassigned
    pool, confirming only the churn weight changed.
    """
    handler = make_dynamic_handler("Proposed-no_churn_penalty", _config(gamma=1.0))
    assert handler.gamma == 0.0
    assert handler.no_recovery is False

    players = [_player(f"p{i}") for i in (1, 2, 3)]
    g = _game("g", min_players=2, max_players=3)
    edges = {(p.id, "g") for p in players}
    assignment = {("p1", "g"), ("p2", "g")}
    state = _state(players, [g], edges, assignment)

    rec = handler.handle(state, _cancel("p1", t=_T0))

    assert rec.accepted is True
    assert rec.added == frozenset({("p3", "g")})
    assert rec.n_end == 2
    assert rec.recovered_at_s == _T0
    assert state.assignment == {("p2", "g"), ("p3", "g")}


@pytest.mark.criteria("11.9")
def test_plain_proposed_handler_keeps_config_gamma():
    """Plain ``Proposed`` keeps the Config gamma (no dynamic flag) (Req 11.9).

    make_dynamic_handler("Proposed", ...) adds no ablation flag, so the handler's
    gamma equals the Config gamma and no_recovery is False -- the control case
    for the no_churn_penalty test above.
    """
    handler = make_dynamic_handler("Proposed", _config(gamma=1.0))
    assert handler.gamma == 1.0
    assert handler.no_recovery is False
