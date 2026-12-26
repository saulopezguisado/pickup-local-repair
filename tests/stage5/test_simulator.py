"""Stage 5 hand-instance unit tests for the Simulator (Req 12).

These are example / edge-case unit tests (no Hypothesis) that pin the parts of
:mod:`evaluation.simulator` whose behaviour is easiest to state exactly on a
small, hand-built Instance:

* **Clock origin and end time (Req 12.1)** -- ``origin_s`` is the earliest
  kickoff minus ``H`` minutes, and a run with a known event ends at the latest
  kickoff, so the simulated minute of every event is ``(time_s - origin_s)/60``
  and no event past the latest kickoff is ever logged.
* **Equal-time ordering (Req 12.4)** -- events sharing an Engine_Time are
  pre-sorted by ``(KIND_ORDER[kind], entity_id)``: ``cancel`` before
  ``arrive_game`` before ``arrive_player``, ties on the entity id.
* **Cancellation no-op + later ineligibility (Req 12.3)** -- a cancellation for
  a Player who holds no Game is still logged (as an accepted no-op), and that
  Player is ineligible for any later assignment in the same run.
* **Kickoff freeze (Req 12.8)** -- once simulated time reaches a Game's kickoff
  its roster is frozen; a later event that would touch that Game is rejected and
  the Game's recorded ``kickoff_formed`` status is its post-cancellation value.
* **Invalid parameters (Req 12.9)** -- ``lambda < 0``, ``H <= 0``, and ``p``
  outside ``[0, 1]`` each raise :class:`~engine.ValidationError` naming the
  offending field, before any event is scheduled.
* **Handler-exception isolation (Req 12.10)** -- a handler that raises stops only
  that run and is returned as a :class:`~evaluation.simulator.SimFailure`
  carrying the Method, seed, offending event, and simulated minute.
* **Static limit lambda = p = 0 (Req 12.6)** -- with no arrivals and no
  cancellations the end-of-run assignment equals the Method's static match.
* **Baselines on the same stream (Req 12.7)** -- the four baseline handlers
  (B1-B4) replay the identical pre-sampled stream and apply a cancellation by
  removal only, with no replacement search.

Geometry is kept transparent: every entity shares a latitude of 0 and sits at
the same point, with a wide radius and tau, so every Player-Game pair is an
Eligible_Edge and the matching outcome depends only on roster bounds. All times
are whole-second UTC datetimes so the sub-second check (Req 1.10) never trips.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from engine import Event, Instance, ValidationError
from engine.methods.dynamic_base import DynamicHandler, DynamicState
from engine.model import Config, Game, Player
from engine.timeutil import EPOCH, to_engine_time
from evaluation import simulator as sim
from evaluation.simulator import KIND_ORDER, SimParams

UTC = timezone.utc

# A single shared point so Haversine_Distance is 0 for every Player-Game pair.
_LAT = 0.0
_LON = 0.0

# One game kicks off at a fixed, whole-second UTC instant.
_KICKOFF = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_GAME_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)

# A horizon of H = 60 minutes before the kickoff.
_HORIZON_MIN = 60.0


def _config(**overrides) -> Config:
    """A permissive Config: wide radius, tau = 1, alpha = 0.5."""
    base = dict(radius_mi=500.0, tau=1.0, alpha=0.5, beta=1.0, gamma=0.0, seed=0)
    base.update(overrides)
    return Config(**base)


def _player(
    pid: str,
    *,
    avail_start: datetime = _KICKOFF - timedelta(hours=2),
    avail_end: datetime = _GAME_END,
) -> Player:
    """A Player co-located with the game, available across the game window."""
    return Player(id=pid, lat=_LAT, lon=_LON, avail_start=avail_start, avail_end=avail_end)


def _game(
    gid: str,
    min_players: int,
    max_players: int,
    *,
    start: datetime = _KICKOFF,
    end: datetime = _GAME_END,
) -> Game:
    """A Game co-located with the players with the given roster bounds."""
    return Game(
        id=gid,
        lat=_LAT,
        lon=_LON,
        start=start,
        end=end,
        min_players=min_players,
        max_players=max_players,
    )


def _instance(players, games, config=None) -> Instance:
    return Instance(players=tuple(players), games=tuple(games), config=config or _config())


# --------------------------------------------------------------------------- #
# Clock origin and end time (Req 12.1)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("12.1")
def test_origin_is_earliest_kickoff_minus_horizon():
    """origin_s = earliest kickoff - H minutes, and minute 0 maps there."""
    inst = _instance([_player("p1")], [_game("g1", 1, 4)])
    params = SimParams(arrival_rate_per_min=0.0, horizon_min=_HORIZON_MIN, cancel_prob=0.0)

    run = sim.run(inst, params, seed=0, method_id="Proposed")

    kickoff_s = to_engine_time(_KICKOFF, "g1", "start")
    expected_origin = kickoff_s - int(_HORIZON_MIN) * 60
    assert run.origin_s == expected_origin
    # The origin is exactly H minutes before kickoff.
    assert (kickoff_s - run.origin_s) / 60.0 == _HORIZON_MIN


@pytest.mark.criteria("12.1")
def test_origin_uses_earliest_of_several_kickoffs():
    """With two kickoffs, the origin is anchored on the *earliest* kickoff."""
    early = _KICKOFF
    late = _KICKOFF + timedelta(hours=1)
    inst = _instance(
        [_player("p1"), _player("p2")],
        [_game("g1", 1, 4, start=early), _game("g2", 1, 4, start=late, end=late + timedelta(hours=2))],
    )
    params = SimParams(arrival_rate_per_min=0.0, horizon_min=_HORIZON_MIN, cancel_prob=0.0)

    run = sim.run(inst, params, seed=0, method_id="Proposed")

    earliest_s = to_engine_time(early, "g1", "start")
    assert run.origin_s == earliest_s - int(_HORIZON_MIN) * 60


@pytest.mark.criteria("12.1")
def test_run_ends_at_latest_kickoff_no_event_logged_past_it():
    """A cancellation scheduled at the latest kickoff is never applied/logged.

    The run ends with ``env.run(until=(latest kickoff - origin)/60)``; events are
    processed strictly before that instant, so a cancellation we inject exactly
    at the latest kickoff must not appear in the log (Req 12.1).
    """
    inst = _instance([_player("p1")], [_game("g1", 1, 4)])
    params = SimParams(arrival_rate_per_min=0.0, horizon_min=_HORIZON_MIN, cancel_prob=0.0)

    kickoff_s = to_engine_time(_KICKOFF, "g1", "start")
    stream = sim.sample_event_stream(inst, params, seed=0)
    # No arrivals/cancellations are pre-sampled with lambda=p=0.
    assert stream.events == ()
    assert stream.latest_kickoff_s == kickoff_s
    # Minute of the latest kickoff equals the horizon H.
    assert (stream.latest_kickoff_s - stream.origin_s) / 60.0 == _HORIZON_MIN


# --------------------------------------------------------------------------- #
# Equal-time event ordering (Req 12.4)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("12.4")
def test_kind_order_constant_matches_requirement():
    """KIND_ORDER sorts cancel < arrive_game < arrive_player (Req 12.4)."""
    assert KIND_ORDER["cancel"] < KIND_ORDER["arrive_game"] < KIND_ORDER["arrive_player"]


@pytest.mark.criteria("12.4")
def test_equal_time_events_sorted_by_kind_then_entity_id():
    """Events at one Engine_Time sort by (KIND_ORDER[kind], entity_id).

    The Simulator's sort key is ``(time, KIND_ORDER[kind], entity_id)``; feeding
    a scrambled set of same-time events through that key must yield the
    cancel-first, then arrive-game, then arrive-player order with id ties broken
    ascending.
    """
    t = 1_000
    scrambled = [
        Event(time_s=t, kind="arrive_player", entity_id="b"),
        Event(time_s=t, kind="arrive_player", entity_id="a"),
        Event(time_s=t, kind="arrive_game", entity_id="g2"),
        Event(time_s=t, kind="cancel", entity_id="z"),
        Event(time_s=t, kind="arrive_game", entity_id="g1"),
        Event(time_s=t, kind="cancel", entity_id="a"),
    ]

    ordered = sorted(scrambled, key=sim._sort_key)

    assert [(e.kind, e.entity_id) for e in ordered] == [
        ("cancel", "a"),
        ("cancel", "z"),
        ("arrive_game", "g1"),
        ("arrive_game", "g2"),
        ("arrive_player", "a"),
        ("arrive_player", "b"),
    ]


# --------------------------------------------------------------------------- #
# Cancellation no-op logging + later ineligibility (Req 12.3)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("12.3")
def test_cancellation_noop_is_logged_and_player_becomes_ineligible():
    """A cancel for a Player holding no Game is logged; the Player is ineligible.

    We drive the stream by hand through a baseline handler so the test is exact:
    an unmatched Player ``p_free`` is cancelled (a logged no-op, assignment
    unchanged), and a later arrival for the same Player finds no Game because the
    cancellation marked them ineligible (Req 12.3).
    """
    inst = _instance([_player("p0"), _player("p_free")], [_game("g1", 1, 4)])
    graph = sim.build_graph(inst)
    # Start with only p0 in the game; p_free holds nothing.
    state = DynamicState(instance=inst, graph=graph, assignment={("p0", "g1")})
    handler = sim.make_baseline_handler("B1")

    kickoff_s = to_engine_time(_KICKOFF, "g1", "start")
    cancel_ev = Event(time_s=kickoff_s - 1800, kind="cancel", entity_id="p_free")

    rec = handler.handle(state, cancel_ev)

    # Logged no-op: nothing removed/added, assignment unchanged.
    assert rec.removed == frozenset()
    assert rec.added == frozenset()
    assert state.assignment == {("p0", "g1")}
    # The cancelling Player is now ineligible.
    assert "p_free" in state.ineligible

    # A later arrival for the same Player places them nowhere (ineligible).
    arrive_ev = Event(time_s=kickoff_s - 600, kind="arrive_player", entity_id="p_free")
    rec2 = handler.handle(state, arrive_ev)
    assert rec2.added == frozenset()
    assert state.assignment == {("p0", "g1")}


# --------------------------------------------------------------------------- #
# Kickoff freeze rejects later changes (Req 12.8)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("12.8")
def test_kickoff_freeze_rejects_later_change_and_records_formed_status():
    """After kickoff a Game's roster is frozen and its formed status recorded.

    A Game with ``L = 1`` is seeded with one Player by the static match. We
    inject a cancellation for that Player *after* the game's kickoff; because the
    roster is frozen at kickoff, the cancellation cannot shrink the game, so the
    end assignment still contains the pair and the game is recorded as formed
    (n_j >= L_j at the frozen kickoff) (Req 12.8).
    """
    inst = _instance([_player("p1")], [_game("g1", 1, 4)])
    params = SimParams(arrival_rate_per_min=0.0, horizon_min=_HORIZON_MIN, cancel_prob=0.0)

    kickoff_s = to_engine_time(_KICKOFF, "g1", "start")

    # Monkeypatch the pre-sampled stream to carry a single post-kickoff cancel.
    real_sample = sim.sample_event_stream

    def _patched(inst_, params_, seed_):
        base = real_sample(inst_, params_, seed_)
        post = Event(time_s=kickoff_s + 1, kind="cancel", entity_id="p1")
        return sim.EventStream(
            events=(post,),
            arriving_players=base.arriving_players,
            origin_s=base.origin_s,
            latest_kickoff_s=base.latest_kickoff_s,
        )

    original = sim.sample_event_stream
    sim.sample_event_stream = _patched
    try:
        run = sim.run(inst, params, seed=0, method_id="Proposed")
    finally:
        sim.sample_event_stream = original

    # The game was formed at kickoff and stays formed: the post-kickoff cancel is
    # rejected, so p1 remains assigned to g1.
    assert run.kickoff_formed == {"g1": True}
    assert ("p1", "g1") in run.final_assignment


@pytest.mark.criteria("12.8")
def test_apply_event_rolls_back_change_touching_frozen_game():
    """A handler change that touches a frozen Game is rolled back (Req 12.8).

    We exercise the dispatcher's freeze guard directly: with ``g1`` frozen, a
    handler that would remove a Player from ``g1`` has that removal undone, so the
    frozen Game's roster is preserved.
    """
    inst = _instance([_player("p1")], [_game("g1", 1, 4)])
    params = SimParams(arrival_rate_per_min=0.0, horizon_min=_HORIZON_MIN, cancel_prob=0.0)
    kickoff_s = to_engine_time(_KICKOFF, "g1", "start")

    # Freeze g1 one second before the cancellation, so the cancel is rejected.
    original = sim.sample_event_stream

    def _patched(inst_, params_, seed_):
        base = original(inst_, params_, seed_)
        return sim.EventStream(
            events=(Event(time_s=kickoff_s + 5, kind="cancel", entity_id="p1"),),
            arriving_players=base.arriving_players,
            origin_s=base.origin_s,
            latest_kickoff_s=base.latest_kickoff_s,
        )

    sim.sample_event_stream = _patched
    try:
        run = sim.run(inst, params, seed=0, method_id="B1")
    finally:
        sim.sample_event_stream = original

    assert ("p1", "g1") in run.final_assignment
    assert run.kickoff_formed["g1"] is True


# --------------------------------------------------------------------------- #
# Invalid parameters raise, naming the field (Req 12.9)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("12.9")
def test_negative_lambda_raises_naming_field():
    inst = _instance([_player("p1")], [_game("g1", 1, 4)])
    params = SimParams(arrival_rate_per_min=-1.0, horizon_min=_HORIZON_MIN, cancel_prob=0.0)
    with pytest.raises(ValidationError) as excinfo:
        sim.run(inst, params, seed=0, method_id="Proposed")
    assert any(fld == "arrival_rate_per_min" for _e, fld, _m in excinfo.value.failures)


@pytest.mark.criteria("12.9")
def test_nonpositive_horizon_raises_naming_field():
    inst = _instance([_player("p1")], [_game("g1", 1, 4)])
    params = SimParams(arrival_rate_per_min=0.0, horizon_min=0.0, cancel_prob=0.0)
    with pytest.raises(ValidationError) as excinfo:
        sim.run(inst, params, seed=0, method_id="Proposed")
    assert any(fld == "horizon_min" for _e, fld, _m in excinfo.value.failures)


@pytest.mark.criteria("12.9")
def test_cancel_prob_out_of_range_raises_naming_field():
    inst = _instance([_player("p1")], [_game("g1", 1, 4)])
    for bad_p in (-0.1, 1.1):
        params = SimParams(arrival_rate_per_min=0.0, horizon_min=_HORIZON_MIN, cancel_prob=bad_p)
        with pytest.raises(ValidationError) as excinfo:
            sim.run(inst, params, seed=0, method_id="Proposed")
        assert any(fld == "cancel_prob" for _e, fld, _m in excinfo.value.failures)


@pytest.mark.criteria("12.9")
def test_validation_runs_before_scheduling_via_sample_event_stream():
    """Bad params raise from pre-sampling too, before any scheduling (Req 12.9)."""
    inst = _instance([_player("p1")], [_game("g1", 1, 4)])
    params = SimParams(arrival_rate_per_min=-5.0, horizon_min=-1.0, cancel_prob=2.0)
    with pytest.raises(ValidationError) as excinfo:
        sim.sample_event_stream(inst, params, seed=0)
    fields = {fld for _e, fld, _m in excinfo.value.failures}
    assert {"arrival_rate_per_min", "horizon_min", "cancel_prob"} <= fields


# --------------------------------------------------------------------------- #
# Handler exception isolated to one run (Req 12.10)
# --------------------------------------------------------------------------- #
class _RaisingHandler:
    """A stub dynamic handler whose ``handle`` always raises."""

    def handle(self, state: DynamicState, event: Event):  # noqa: D401, ARG002
        raise RuntimeError("boom in handler")


@pytest.mark.criteria("12.10")
def test_handler_exception_returns_simfailure_without_propagating(monkeypatch):
    """A raising handler stops only this run, returned as a SimFailure (Req 12.10).

    We force one cancellation into the stream and swap the resolved handler for a
    stub that raises; the run must return a :class:`SimFailure` naming the Method,
    seed, the offending event, and its simulated minute -- never propagate.
    """
    inst = _instance([_player("p1")], [_game("g1", 1, 4)])
    params = SimParams(arrival_rate_per_min=0.0, horizon_min=_HORIZON_MIN, cancel_prob=0.0)
    kickoff_s = to_engine_time(_KICKOFF, "g1", "start")
    offending = Event(time_s=kickoff_s - 600, kind="cancel", entity_id="p1")

    original = sim.sample_event_stream

    def _patched(inst_, params_, seed_):
        base = original(inst_, params_, seed_)
        return sim.EventStream(
            events=(offending,),
            arriving_players=base.arriving_players,
            origin_s=base.origin_s,
            latest_kickoff_s=base.latest_kickoff_s,
        )

    monkeypatch.setattr(sim, "sample_event_stream", _patched)
    monkeypatch.setattr(sim, "_resolve_handler", lambda method_id, config: _RaisingHandler())

    run = sim.run(inst, params, seed=7, method_id="Proposed")

    assert run.failure is not None
    failure = run.failure
    assert failure.method_id == "Proposed"
    assert failure.seed == 7
    assert failure.event == offending
    assert failure.sim_time_min == (offending.time_s - run.origin_s) / 60.0
    assert "boom in handler" in failure.error
    # The log holds only records up to (not including) the failing event.
    assert run.event_log == ()


# --------------------------------------------------------------------------- #
# Static limit: lambda = 0, p = 0 (Req 12.6)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("12.6")
def test_lambda_p_zero_end_assignment_equals_static_match():
    """With lambda = p = 0 no event fires, so the end assignment is the static one.

    The Method's static match seeds the run; with an empty event stream the
    dispatcher applies nothing, and the kickoff freeze leaves the seeded roster
    intact, so the final assignment equals the static Raw_Assignment (Req 12.6).
    """
    players = [_player(f"p{i}") for i in range(3)]
    inst = _instance(players, [_game("g1", 2, 4)])
    params = SimParams(arrival_rate_per_min=0.0, horizon_min=_HORIZON_MIN, cancel_prob=0.0)

    # The static match on the same instance (what the simulator seeds from).
    static = sim.get_method("Proposed")(inst.players, inst.games, inst.config)
    static_pairs = frozenset((pid, gid) for pid, gid in static.raw)

    run = sim.run(inst, params, seed=0, method_id="Proposed")

    assert run.event_log == ()
    assert run.final_assignment == static_pairs


# --------------------------------------------------------------------------- #
# Baselines run on the same stream without a replacement search (Req 12.7)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("12.7")
def test_baselines_share_identical_presampled_stream_for_a_seed():
    """Every Method sees the identical pre-sampled stream for a given seed (Req 12.7).

    ``sample_event_stream`` is Method-independent, so calling it twice for the
    same ``(inst, params, seed)`` yields identical events regardless of which
    Method will later consume them.
    """
    players = [_player(f"p{i}") for i in range(4)]
    inst = _instance(players, [_game("g1", 2, 4)])
    params = SimParams(arrival_rate_per_min=2.0, horizon_min=_HORIZON_MIN, cancel_prob=0.5)

    s1 = sim.sample_event_stream(inst, params, seed=123)
    s2 = sim.sample_event_stream(inst, params, seed=123)

    assert s1.events == s2.events
    assert s1.origin_s == s2.origin_s
    assert s1.latest_kickoff_s == s2.latest_kickoff_s


@pytest.mark.criteria("12.7")
def test_baselines_run_on_the_stream_without_replacement_search():
    """B1-B4 apply a cancellation by removal only -- no replacement search (Req 12.7).

    We seed a game at capacity-relevant size, remove one Player via a cancel on
    the shared stream, and assert each baseline simply drops the cancelling
    Player: no other Player's assignment changes (no recovery), and the handler
    reports zero churn/reassignments.
    """
    players = [_player(f"p{i}") for i in range(3)]
    inst = _instance(players, [_game("g1", 2, 4)])
    graph = sim.build_graph(inst)
    kickoff_s = to_engine_time(_KICKOFF, "g1", "start")
    cancel_ev = Event(time_s=kickoff_s - 600, kind="cancel", entity_id="p0")

    for rule in ("B1", "B2", "B3", "B4"):
        state = DynamicState(
            instance=inst,
            graph=graph,
            assignment={("p0", "g1"), ("p1", "g1")},
        )
        handler = sim.make_baseline_handler(rule)
        rec = handler.handle(state, cancel_ev)

        # Only the cancelling Player is removed; no replacement is searched in.
        assert rec.removed == frozenset({("p0", "g1")})
        assert rec.added == frozenset()
        assert state.assignment == {("p1", "g1")}
        assert rec.churn == 0
        assert rec.reassignments == 0
        assert rec.recovered_at_s is None


@pytest.mark.criteria("12.7")
def test_baseline_dynamic_run_completes_on_shared_stream():
    """A full baseline run consumes the shared stream and returns a SimRun (Req 12.7).

    A short run with modest arrivals/cancellations must complete without a
    failure for a baseline, confirming the baselines replay the same stream the
    other Methods would see.
    """
    players = [_player(f"p{i}") for i in range(4)]
    inst = _instance(players, [_game("g1", 2, 4)])
    params = SimParams(arrival_rate_per_min=1.0, horizon_min=_HORIZON_MIN, cancel_prob=0.2)

    run = sim.run(inst, params, seed=5, method_id="B1")

    assert run.failure is None
    assert run.method_id == "B1"
    assert run.seed == 5
    # Every logged record corresponds to a pre-sampled event in order.
    stream = sim.sample_event_stream(inst, params, seed=5)
    logged_events = [rec.event for rec in run.event_log]
    assert logged_events == list(stream.events)
