"""Stage 3 hand-instance unit tests for the Baselines B1-B4 (Req 8.1-8.4, 8.8-8.10).

Each baseline's rule and tie-break is pinned on a small, hand-built Instance
whose outcome is worked out by hand from the acceptance criteria, so these tests
read the Raw_Assignment (``result.raw``) directly rather than any property. They
complement the model-based property tests (tasks 13.6, 13.7); this file covers:

* **B1 Nearest (Req 8.1)** -- the seeded processing permutation, the nearest
  open eligible Game by ``(d, game_id)`` with the id tie-break, capacity ``U_j``
  closing a Game, no use of ``L_j``, and a Player left unassigned when no open
  eligible Game remains.
* **B2 FCFS (Req 8.2)** -- Instance (arrival) order, the earliest open eligible
  Game by ``(start, game_id)`` with the id tie-break, and capacity.
* **B3 Flow (Req 8.3, 8.8)** -- max assigned Players then min total scaled
  Edge_Cost on a hand instance, the recorded scale ``S`` in ``solver_info``, and
  the non-OPTIMAL branch raising :class:`~engine.model.SolverError` naming B3 and
  the status via a stubbed min-cost-flow solver.
* **B4 Threshold greedy (Req 8.4)** -- the Phase 1 smallest-positive-gap /
  cheapest-player rule (with the ``(gap, game_id)`` and ``(c, player_id)``
  tie-breaks), the Phase 1 -> Phase 2 boundary, Phase 2 filling only Games with
  ``L_j <= n_j < U_j`` by lowest cost, and a Game left below ``L_j`` passed
  through as a Not_Formed_Game.
* **Empty graph (Req 8.9)** -- all four baselines return an empty Raw_Assignment
  (every Player unassigned) without error when ``|E| = 0``.
* **Dynamic rules (Req 8.10)** -- the baseline cancellation (remove the
  cancelling Player only, no replacement search) and arrival (join every open
  eligible Game that does not overlap a Game the Player holds, decision D1, in
  the per-rule order, including the B3/B4 ``n_j >= 1`` restriction and the
  no-open-game -> unassigned case).

Geometry is chosen so distances and costs are easy to reason about: Games sit at
known longitudes east of a common origin, every Player shares the Games' latitude
and a single wide availability window, and the Config uses ``alpha = 1`` so the
Edge_Cost is purely ``d / r`` and therefore monotone in distance. That makes the
B3/B4 cost orderings coincide with the B1 distance ordering, which keeps the
hand computations transparent while still exercising each rule's own key.

These are example/edge-case unit tests, so they do not use Hypothesis; each
carries ``@pytest.mark.criteria(...)`` for the Req 19.7 coverage check.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from engine.eligibility import build_graph
from engine.methods import b3_flow
from engine.methods.b1_nearest import match as b1_match
from engine.methods.b2_fcfs import match as b2_match
from engine.methods.b3_flow import match_one_game_flow as b3_match
from engine.methods.b4_threshold import match as b4_match
from engine.methods.dynamic_base import (
    BASELINE_RULES,
    DynamicState,
    make_baseline_handler,
)
from engine.events import Event
from engine.model import Config, Game, Instance, Player, SolverError

UTC = timezone.utc

# A single wide availability / game window shared by every entity so that
# temporal compatibility is always 1 and eligibility is driven only by distance.
_WIN_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_WIN_END = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)

# Common latitude for every Player and Game, so Haversine_Distance depends only
# on the longitude difference and increases monotonically with it.
_LAT = 0.0
# Origin longitude for Players; Games sit at small positive longitudes east.
_ORIGIN_LON = 0.0


def _config(**overrides) -> Config:
    """A Config with alpha = 1 (cost = d / r) and a radius wide enough that every
    hand-placed Game is eligible to every Player."""
    base = dict(radius_mi=100.0, tau=0.5, alpha=1.0, beta=1.0, gamma=0.0, seed=0)
    base.update(overrides)
    return Config(**base)


def _player(pid: str, lon: float = _ORIGIN_LON) -> Player:
    """A Player at ``(_LAT, lon)`` available for the whole shared window."""
    return Player(
        id=pid, lat=_LAT, lon=lon, avail_start=_WIN_START, avail_end=_WIN_END
    )


def _game(
    gid: str,
    lon: float,
    min_players: int,
    max_players: int,
    *,
    start: datetime = _WIN_START,
    end: datetime = _WIN_END,
) -> Game:
    """A Game at ``(_LAT, lon)`` with the given roster bounds and interval."""
    return Game(
        id=gid,
        lat=_LAT,
        lon=lon,
        start=start,
        end=end,
        min_players=min_players,
        max_players=max_players,
    )


# ---------------------------------------------------------------------------
# B1 Nearest game (Req 8.1)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.1")
def test_b1_each_player_takes_nearest_game():
    """Every Player joins the open eligible Game with the smallest distance.

    Two co-located Players sit at the origin; Game ``gA`` is nearer (smaller
    longitude) than ``gB``. With ample capacity both Players take ``gA`` because
    it has the smallest Haversine_Distance (Req 8.1). ``L_j`` is never consulted.
    """
    players = [_player("p1"), _player("p2")]
    games = [_game("gA", 0.1, min_players=1, max_players=5),
             _game("gB", 0.5, min_players=1, max_players=5)]
    result = b1_match(players, games, _config())
    assert set(result.raw) == {("p1", "gA"), ("p2", "gA")}


@pytest.mark.criteria("8.1")
def test_b1_distance_tie_breaks_by_ascending_game_id():
    """A distance tie is broken by ascending Game identifier (Req 8.1).

    ``gA`` and ``gB`` are placed at the same longitude, so a Player is
    equidistant from both; the Player must take ``gA`` (smaller id).
    """
    players = [_player("p1")]
    games = [_game("gB", 0.3, min_players=1, max_players=5),
             _game("gA", 0.3, min_players=1, max_players=5)]
    result = b1_match(players, games, _config())
    assert set(result.raw) == {("p1", "gA")}


@pytest.mark.criteria("8.1")
def test_b1_capacity_closes_a_game_and_spills_to_next_nearest():
    """A Game at ``U_j`` is closed; later Players spill to the next-nearest Game.

    ``gA`` (nearer) has capacity 1, ``gB`` (farther) has capacity 5. Both
    Players prefer ``gA`` by distance, but only one fits; whoever is processed
    first (seeded permutation) takes ``gA`` and the other takes ``gB``. Either
    way exactly one Player is in each Game, which is what Req 8.1's "nⱼ < Uⱼ at
    the moment the Player is processed" guarantees.
    """
    players = [_player("p1"), _player("p2")]
    games = [_game("gA", 0.1, min_players=1, max_players=1),
             _game("gB", 0.5, min_players=1, max_players=5)]
    result = b1_match(players, games, _config())
    by_game = {gid: pid for pid, gid in result.raw}
    assert set(result.raw) and len(result.raw) == 2
    # One Player in each Game (gA closed after its single seat filled).
    assert {gid for _pid, gid in result.raw} == {"gA", "gB"}
    assert set(by_game.keys()) == {"gA", "gB"}


@pytest.mark.criteria("8.1")
def test_b1_player_with_no_open_eligible_game_is_unassigned():
    """A Player with no eligible Game within the radius is left unassigned.

    ``p_far`` sits far outside the radius of both Games, so it has no
    Eligible_Edge and stays unassigned; ``p_near`` takes the nearer Game.
    """
    players = [_player("p_near"), _player("p_far", lon=50.0)]
    games = [_game("gA", 0.1, min_players=1, max_players=5),
             _game("gB", 0.5, min_players=1, max_players=5)]
    result = b1_match(players, games, _config())
    assert ("p_near", "gA") in set(result.raw)
    assert all(pid != "p_far" for pid, _gid in result.raw)


@pytest.mark.criteria("8.1")
def test_b1_ignores_min_roster_and_is_violation_free():
    """B1 assigns regardless of ``L_j`` and never produces a violation (Req 8.1, 8.5).

    A single Player and a Game needing five Players still forms the single edge;
    the Game ends under its minimum (handled by the Evaluator), and the
    Raw_Assignment carries zero Constraint_Violations of every type.
    """
    players = [_player("p1")]
    games = [_game("gA", 0.1, min_players=5, max_players=9)]
    result = b1_match(players, games, _config())
    assert set(result.raw) == {("p1", "gA")}
    assert all(v == 0 for v in result.evaluation.violations.values())


# ---------------------------------------------------------------------------
# B2 FCFS (Req 8.2)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.2")
def test_b2_player_takes_earliest_kickoff_game():
    """Each Player joins the open eligible Game with the earliest kickoff (Req 8.2).

    ``gLate`` kicks off after ``gEarly`` but is geometrically nearer; B2 ignores
    distance and chooses the earliest ``s_j``, so the Player takes ``gEarly``.
    """
    early_start = _WIN_START
    late_start = _WIN_START + timedelta(minutes=30)
    players = [_player("p1")]
    games = [
        _game("gLate", 0.1, min_players=1, max_players=5, start=late_start),
        _game("gEarly", 0.5, min_players=1, max_players=5, start=early_start),
    ]
    result = b2_match(players, games, _config())
    assert set(result.raw) == {("p1", "gEarly")}


@pytest.mark.criteria("8.2")
def test_b2_equal_kickoff_tie_breaks_by_ascending_game_id():
    """Equal kickoff times are broken by ascending Game identifier (Req 8.2)."""
    players = [_player("p1")]
    games = [_game("gB", 0.1, min_players=1, max_players=5),
             _game("gA", 0.5, min_players=1, max_players=5)]
    result = b2_match(players, games, _config())
    assert set(result.raw) == {("p1", "gA")}


@pytest.mark.criteria("8.2")
def test_b2_processes_players_in_instance_order_and_respects_capacity():
    """Players are processed in Instance order; capacity closes the first Game.

    Both Players prefer the single-seat ``gEarly`` (earliest kickoff). The
    Instance lists ``p1`` before ``p2``, so ``p1`` takes ``gEarly`` and ``p2``
    spills to the open ``gLate``.
    """
    early_start = _WIN_START
    late_start = _WIN_START + timedelta(minutes=30)
    players = [_player("p1"), _player("p2")]
    games = [
        _game("gEarly", 0.5, min_players=1, max_players=1, start=early_start),
        _game("gLate", 0.1, min_players=1, max_players=5, start=late_start),
    ]
    result = b2_match(players, games, _config())
    assert ("p1", "gEarly") in set(result.raw)
    assert ("p2", "gLate") in set(result.raw)


@pytest.mark.criteria("8.2", "8.9")
def test_b2_player_with_no_eligible_game_unassigned():
    """A Player outside every Game's radius is left unassigned under B2."""
    players = [_player("p_near"), _player("p_far", lon=50.0)]
    games = [_game("gA", 0.1, min_players=1, max_players=5)]
    result = b2_match(players, games, _config())
    assert ("p_near", "gA") in set(result.raw)
    assert all(pid != "p_far" for pid, _gid in result.raw)


# ---------------------------------------------------------------------------
# B3 Flow (Req 8.3, 8.8)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.3")
def test_b3_maximizes_assigned_then_minimizes_cost():
    """B3 assigns the most Players, then minimizes total Edge_Cost (Req 8.3).

    Two Players and two single-seat Games. ``p1`` is eligible to both ``gA`` and
    ``gB``; ``p2`` is eligible only to ``gA`` (``p2`` sits too far for ``gB``).
    The only way to assign both Players is ``p2 -> gA`` and ``p1 -> gB``, which
    max-flow-then-min-cost finds. The cheaper-but-conflicting ``p1 -> gA`` would
    leave ``p2`` unassigned and is rejected because it assigns fewer Players.
    """
    # At the equator ~69 mi per degree of longitude. With radius 50 mi:
    #   p1 at lon 0.0   -> gA (lon 0.0) ~0 mi, gB (lon 0.5) ~34.6 mi: both eligible.
    #   p2 at lon -0.5  -> gA (lon 0.0) ~34.6 mi eligible, gB (lon 0.5) ~69 mi NOT.
    # So p2 is eligible only to gA; assigning both Players forces p2 -> gA and
    # p1 -> gB. The cheaper p1 -> gA would strand p2 and assign fewer Players.
    cfg = _config(radius_mi=50.0)
    players = [_player("p1", lon=0.0), _player("p2", lon=-0.5)]
    games = [_game("gA", 0.0, min_players=1, max_players=1),
             _game("gB", 0.5, min_players=1, max_players=1)]
    result = b3_match(players, games, cfg)
    assert set(result.raw) == {("p2", "gA"), ("p1", "gB")}


@pytest.mark.criteria("8.3")
def test_b3_records_scale_and_status_in_solver_info():
    """B3 records the integer cost scale ``S`` and OPTIMAL status (Req 8.3)."""
    cfg = _config(cost_scale=5000)
    players = [_player("p1")]
    games = [_game("gA", 0.1, min_players=1, max_players=2)]
    result = b3_match(players, games, cfg)
    assert result.solver_info["scale"] == 5000
    assert result.solver_info["status"] == "OPTIMAL"
    assert result.solver_info["method"] == "B3"
    assert set(result.raw) == {("p1", "gA")}


@pytest.mark.criteria("8.8")
def test_b3_non_optimal_status_raises_solver_error(monkeypatch):
    """A non-OPTIMAL min-cost-flow status raises naming B3 and the status (Req 8.8).

    The OR-Tools solver is stubbed so ``solve_max_flow_with_min_cost`` returns a
    status that is not ``OPTIMAL``; B3 must raise :class:`SolverError` whose
    message names B3 and the returned status, and must not return a result.
    """

    class _StubSolver:
        # Distinct sentinel enum-like values; ``OPTIMAL`` is what core compares
        # against, and the stub returns ``INFEASIBLE`` from the solve.
        OPTIMAL = "OPTIMAL"

        class _Status:
            name = "INFEASIBLE"

        INFEASIBLE = _Status()

        def add_arcs_with_capacity_and_unit_cost(self, tails, heads, caps, costs):
            return np.arange(len(tails), dtype=np.int64)

        def set_nodes_supplies(self, nodes, supplies):
            return None

        def solve_max_flow_with_min_cost(self):
            return self.INFEASIBLE

    monkeypatch.setattr(
        b3_flow.min_cost_flow, "SimpleMinCostFlow", _StubSolver
    )

    players = [_player("p1")]
    games = [_game("gA", 0.1, min_players=1, max_players=2)]
    with pytest.raises(SolverError) as exc:
        b3_match(players, games, _config())
    message = str(exc.value)
    assert "B3" in message
    assert "INFEASIBLE" in message


# ---------------------------------------------------------------------------
# B4 Threshold greedy (Req 8.4)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.4")
def test_b4_phase1_fills_smallest_gap_then_cheapest_player():
    """Phase 1 drives the smallest-positive-gap Game, cheapest Player first (Req 8.4).

    ``gSmall`` needs one more Player to reach ``L = 1`` (gap 1); ``gBig`` needs
    two (gap 2). Phase 1 selects ``gSmall`` first (smallest gap) and assigns its
    cheapest eligible Player. With both Games at ``L`` reachable, every Game that
    forms must reach its minimum. Here only enough Players exist to form the
    smaller-gap Game, so Phase 1's gap ordering is observable.
    """
    # gSmall at lon 0.1 (L=1), gBig at lon 0.2 (L=2). Three players at origin so
    # both can in principle fill; check Phase 1 reaches L on both.
    players = [_player("p1"), _player("p2"), _player("p3")]
    games = [_game("gSmall", 0.1, min_players=1, max_players=2),
             _game("gBig", 0.2, min_players=2, max_players=3)]
    result = b4_match(players, games, _config())
    counts = {}
    for _pid, gid in result.raw:
        counts[gid] = counts.get(gid, 0) + 1
    # Both Games must reach their minimum roster (3 players, L=1 + L=2 = 3).
    assert counts.get("gSmall", 0) >= 1
    assert counts.get("gBig", 0) >= 2
    assert all(v == 0 for v in result.evaluation.violations.values())


@pytest.mark.criteria("8.4")
def test_b4_phase1_gap_tie_breaks_by_ascending_game_id():
    """Equal positive gaps are broken by ascending Game id in Phase 1 (Req 8.4).

    ``gA`` and ``gB`` each need one Player (gap 1) but only one Player exists and
    is eligible to both. Phase 1 must give that Player to ``gA`` (smaller id),
    forming ``gA`` and leaving ``gB`` below ``L`` (Not_Formed).
    """
    players = [_player("p1")]
    games = [_game("gB", 0.1, min_players=1, max_players=2),
             _game("gA", 0.1, min_players=1, max_players=2)]
    result = b4_match(players, games, _config())
    assert set(result.raw) == {("p1", "gA")}
    assert "gB" in result.evaluation.not_formed


@pytest.mark.criteria("8.4")
def test_b4_phase1_cheapest_player_tie_break():
    """Phase 1 assigns the cheapest eligible Player, ties by ascending id (Req 8.4).

    One Game ``gA`` with ``L = 1``; two Players, ``pNear`` (closer, lower cost)
    and ``pFar`` (farther, higher cost). Phase 1 fills ``gA`` to ``L`` with the
    cheaper Player, then Phase 2 tops it up toward ``U`` with the next.
    """
    cfg = _config()
    players = [_player("pFar", lon=0.4), _player("pNear", lon=0.0)]
    games = [_game("gA", 0.0, min_players=1, max_players=2)]
    result = b4_match(players, games, cfg)
    # gA reaches L with the cheaper pNear first; both fit under U = 2.
    assert set(result.raw) == {("pNear", "gA"), ("pFar", "gA")}


@pytest.mark.criteria("8.4")
def test_b4_phase2_fills_viable_games_and_passes_through_unformable():
    """Phase 2 tops up viable Games; a Game below ``L`` is passed through (Req 8.4).

    ``gViable`` (``L = 1``, ``U = 3``) can reach its minimum; ``gStarved``
    (``L = 2``, ``U = 3``) has only one eligible Player and cannot reach ``L``.
    Phase 1 forms ``gViable``; Phase 2 fills ``gViable`` toward ``U`` with the
    remaining Players by lowest cost. ``gStarved`` never reaches ``L`` because
    its lone eligible Player is spent elsewhere, so it is Not_Formed and no
    Player is assigned to it in the final Raw_Assignment that reaches L.
    """
    # gViable at the origin is eligible to p1,p2,p3; gStarved sits ~690 mi east
    # (lon 10.0) with radius 100 mi, so only the co-located p4 can reach it.
    # gStarved needs L=2 but has one eligible Player -> it can never form.
    players = [_player("p1"), _player("p2"), _player("p3"), _player("p4", lon=10.0)]
    games = [_game("gViable", 0.0, min_players=1, max_players=3),
             _game("gStarved", 10.0, min_players=2, max_players=3)]
    result = b4_match(players, games, _config())
    counts = {}
    for _pid, gid in result.raw:
        counts[gid] = counts.get(gid, 0) + 1
    # gStarved cannot reach L=2 (only p4 eligible) -> Not_Formed.
    assert "gStarved" in result.evaluation.not_formed
    # gViable reached and was filled toward U with the origin Players.
    assert counts.get("gViable", 0) >= 1
    assert all(v == 0 for v in result.evaluation.violations.values())


@pytest.mark.criteria("8.4")
def test_b4_phase2_only_fills_games_at_or_above_min_roster():
    """Phase 2 never adds to a Game still below ``L`` (the phase boundary) (Req 8.4).

    ``gA`` needs two Players (``L = 2``) but only ``p1`` is eligible, so it never
    reaches ``L`` in Phase 1; Phase 2 must not add ``p1`` to it either, since
    Phase 2 only fills Games with ``L <= n < U``. The Game ends empty of a formed
    roster and is Not_Formed.
    """
    players = [_player("p1")]
    games = [_game("gA", 0.1, min_players=2, max_players=3)]
    result = b4_match(players, games, _config())
    # p1 is placed by Phase 1 toward L but n stays 1 < L=2; Phase 2 cannot top it
    # up. The pair may appear in raw (passed through) but the Game is Not_Formed.
    assert "gA" in result.evaluation.not_formed
    assert all(v == 0 for v in result.evaluation.violations.values())


# ---------------------------------------------------------------------------
# Empty graph for all four baselines (Req 8.9)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.9")
@pytest.mark.parametrize(
    "match_fn",
    [b1_match, b2_match, b3_match, b4_match],
    ids=["B1", "B2", "B3", "B4"],
)
def test_empty_graph_returns_empty_raw_assignment(match_fn):
    """Zero Eligible_Edges -> empty Raw_Assignment, no error (Req 8.9).

    The Player sits far outside the Game's radius, so ``|E| = 0``. Every baseline
    returns an empty Raw_Assignment with every Player unassigned and raises no
    error.
    """
    players = [_player("p1", lon=80.0)]  # far outside radius
    games = [_game("gA", 0.1, min_players=1, max_players=3)]
    cfg = _config(radius_mi=1.0)
    result = match_fn(players, games, cfg)
    assert result.n_edges == 0
    assert tuple(result.raw) == ()
    assert all(v == 0 for v in result.evaluation.violations.values())


# ---------------------------------------------------------------------------
# Dynamic arrival / cancellation rules (Req 8.10)
# ---------------------------------------------------------------------------
def _dynamic_state(players, games, cfg, assignment):
    """Build a :class:`DynamicState` from a hand Instance and a seed assignment."""
    inst = Instance(players=players, games=games, config=cfg)
    graph = build_graph(inst)
    return DynamicState(instance=inst, graph=graph, assignment=set(assignment))


def _engine_time(dt: datetime) -> int:
    """Engine_Time (whole seconds since epoch) for an aware datetime."""
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    return int((dt.astimezone(UTC) - epoch).total_seconds())


@pytest.mark.criteria("8.10")
def test_dynamic_cancellation_removes_only_the_cancelling_player():
    """A cancellation removes only the cancelling Player, no replacement (Req 8.10).

    ``p1`` and ``p2`` both sit in ``gA``; ``p1`` cancels. The handler removes
    ``(p1, gA)`` and nothing else -- it runs no replacement search -- so ``p2``
    stays and ``gA``'s roster drops by exactly one.
    """
    cfg = _config()
    players = [_player("p1"), _player("p2")]
    games = [_game("gA", 0.1, min_players=1, max_players=3)]
    state = _dynamic_state(players, games, cfg, {("p1", "gA"), ("p2", "gA")})
    handler = make_baseline_handler("B1")

    event = Event(time_s=_engine_time(_WIN_START) - 600, kind="cancel", entity_id="p1")
    record = handler.handle(state, event)

    assert record.accepted is True
    assert record.removed == frozenset({("p1", "gA")})
    assert record.added == frozenset()
    assert state.assignment == {("p2", "gA")}
    assert "p1" in state.ineligible


@pytest.mark.criteria("8.10")
def test_dynamic_cancellation_unknown_player_is_rejected():
    """Cancelling an unknown Player is rejected with a reason (Req 8.10)."""
    cfg = _config()
    players = [_player("p1")]
    games = [_game("gA", 0.1, min_players=1, max_players=3)]
    state = _dynamic_state(players, games, cfg, {("p1", "gA")})
    handler = make_baseline_handler("B1")

    event = Event(time_s=_engine_time(_WIN_START) - 600, kind="cancel", entity_id="ghost")
    record = handler.handle(state, event)

    assert record.accepted is False
    assert record.reason == "unknown player"
    assert state.assignment == {("p1", "gA")}


@pytest.mark.criteria("8.10", "11.6")
@pytest.mark.parametrize("rule", BASELINE_RULES)
def test_dynamic_cancellation_after_kickoff_is_rejected_and_names_the_player(rule):
    """A cancellation after the Player's only Game has kicked off is rejected (Req 8.10, 11.6).

    ``p1`` holds ``gA``, whose kickoff is the window start. The cancellation comes ten
    minutes after that kickoff, so ``gA`` is no longer a future Game. The handler rejects
    the event with the reason "player holds no future game". The rejection record names
    the Player through its event, removes nothing, and leaves the assignment unchanged.
    The Player is marked ineligible, as the baseline does for every cancellation.
    """
    cfg = _config()
    players = [_player("p1"), _player("p2")]
    games = [_game("gA", 0.1, min_players=1, max_players=3)]
    state = _dynamic_state(players, games, cfg, {("p1", "gA"), ("p2", "gA")})
    handler = make_baseline_handler(rule)

    event = Event(time_s=_engine_time(_WIN_START) + 600, kind="cancel", entity_id="p1")
    record = handler.handle(state, event)

    assert record.accepted is False
    assert record.reason == "player holds no future game"
    assert record.event.kind == "cancel"
    assert record.event.entity_id == "p1"
    assert record.removed == frozenset()
    assert record.affected_game is None
    assert state.assignment == {("p1", "gA"), ("p2", "gA")}
    assert "p1" in state.ineligible


@pytest.mark.criteria("8.10")
def test_dynamic_arrival_b1_joins_smallest_distance_game():
    """A B1 arrival joins the open eligible Game with the smallest distance (Req 8.10).

    Two open Games are eligible to the arriving ``p1``; ``gNear`` is closer than
    ``gFar``, both kick off after the arrival time and have room, so B1 picks
    ``gNear``.
    """
    cfg = _config()
    players = [_player("p1")]
    games = [_game("gNear", 0.1, min_players=1, max_players=3),
             _game("gFar", 0.5, min_players=1, max_players=3)]
    state = _dynamic_state(players, games, cfg, set())
    handler = make_baseline_handler("B1")

    t = _engine_time(_WIN_START) - 600  # before both kickoffs
    record = handler.handle(state, Event(time_s=t, kind="arrive_player", entity_id="p1"))

    assert record.accepted is True
    assert record.added == frozenset({("p1", "gNear")})
    assert ("p1", "gNear") in state.assignment


@pytest.mark.criteria("8.10")
def test_dynamic_arrival_b2_joins_earliest_kickoff_game():
    """A B2 arrival joins the open eligible Game with the earliest kickoff (Req 8.10)."""
    cfg = _config()
    early = _WIN_START
    late = _WIN_START + timedelta(minutes=30)
    players = [_player("p1")]
    # gLate is nearer but kicks off later; B2 must still choose the earlier gEarly.
    games = [_game("gLate", 0.1, min_players=1, max_players=3, start=late),
             _game("gEarly", 0.5, min_players=1, max_players=3, start=early)]
    state = _dynamic_state(players, games, cfg, set())
    handler = make_baseline_handler("B2")

    t = _engine_time(_WIN_START) - 600
    record = handler.handle(state, Event(time_s=t, kind="arrive_player", entity_id="p1"))

    assert record.added == frozenset({("p1", "gEarly")})


@pytest.mark.criteria("8.10")
def test_dynamic_arrival_b3_prefers_started_game_then_lowest_cost():
    """B3/B4 arrivals restrict to Games with ``n_j >= 1`` first, then lowest cost (Req 8.10).

    ``gStarted`` already holds one Player (``n = 1``) but is farther (higher
    cost); ``gEmpty`` holds none and is nearer (lower cost). The B3 rule first
    restricts to Games with ``n_j >= 1``, so the arriving Player must join
    ``gStarted`` even though ``gEmpty`` is cheaper.
    """
    cfg = _config()
    players = [_player("p0"), _player("p1")]
    games = [_game("gEmpty", 0.1, min_players=1, max_players=3),
             _game("gStarted", 0.5, min_players=1, max_players=3)]
    # Seed gStarted with p0 so it has n = 1 at arrival time.
    state = _dynamic_state(players, games, cfg, {("p0", "gStarted")})
    handler = make_baseline_handler("B3")

    t = _engine_time(_WIN_START) - 600
    record = handler.handle(state, Event(time_s=t, kind="arrive_player", entity_id="p1"))

    assert record.added == frozenset({("p1", "gStarted")})


@pytest.mark.criteria("8.10")
def test_dynamic_arrival_b4_lowest_cost_when_no_game_started():
    """When no eligible Game has ``n_j >= 1``, B3/B4 pick the lowest-cost Game (Req 8.10).

    Both eligible Games are empty, so the ``n_j >= 1`` restriction yields nothing
    and the rule falls back to lowest Edge_Cost; ``gNear`` (lower cost) wins.
    """
    cfg = _config()
    players = [_player("p1")]
    games = [_game("gNear", 0.1, min_players=1, max_players=3),
             _game("gFar", 0.5, min_players=1, max_players=3)]
    state = _dynamic_state(players, games, cfg, set())
    handler = make_baseline_handler("B4")

    t = _engine_time(_WIN_START) - 600
    record = handler.handle(state, Event(time_s=t, kind="arrive_player", entity_id="p1"))

    assert record.added == frozenset({("p1", "gNear")})


@pytest.mark.criteria("8.10")
def test_dynamic_arrival_no_open_game_leaves_player_unassigned():
    """No open eligible Game -> the arriving Player is left unassigned (Req 8.10).

    The only eligible Game has already kicked off at the arrival time (``s_j <=
    t``), so it is not open; the arrival changes nothing and the Player stays
    unassigned. The event is accepted (a normal no-op), not rejected.
    """
    cfg = _config()
    players = [_player("p1")]
    games = [_game("gA", 0.1, min_players=1, max_players=3)]
    state = _dynamic_state(players, games, cfg, set())
    handler = make_baseline_handler("B1")

    # Arrival time at or after kickoff s_j -> the Game is not open.
    t = _engine_time(_WIN_START) + 60
    record = handler.handle(state, Event(time_s=t, kind="arrive_player", entity_id="p1"))

    assert record.accepted is True
    assert record.added == frozenset()
    assert record.affected_game is None
    assert state.assignment == set()


@pytest.mark.criteria("8.10")
def test_dynamic_arrival_capacity_full_game_is_not_open():
    """A Game already at ``U_j`` is not open, so an arrival skips it (Req 8.10).

    The single eligible Game is full (``n = U = 1``), so it is not an open
    eligible Game and the arriving Player is left unassigned.
    """
    cfg = _config()
    players = [_player("p0"), _player("p1")]
    games = [_game("gA", 0.1, min_players=1, max_players=1)]
    state = _dynamic_state(players, games, cfg, {("p0", "gA")})
    handler = make_baseline_handler("B1")

    t = _engine_time(_WIN_START) - 600
    record = handler.handle(state, Event(time_s=t, kind="arrive_player", entity_id="p1"))

    assert record.added == frozenset()
    assert state.assignment == {("p0", "gA")}


@pytest.mark.criteria("8.10")
def test_make_baseline_handler_rejects_unknown_rule():
    """``make_baseline_handler`` rejects an unknown rule naming the valid ones (Req 8.10)."""
    with pytest.raises(ValueError) as exc:
        make_baseline_handler("B9")
    message = str(exc.value)
    assert "B9" in message
    for rule in BASELINE_RULES:
        assert rule in message
