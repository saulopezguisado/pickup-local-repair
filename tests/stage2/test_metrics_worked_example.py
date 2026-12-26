"""Stage 2 worked-example unit test for the Metrics_Module (Req 6.13, 19.6).

Requirement 6.13 pins a single hand-worked scenario the Metrics_Module must
reproduce: at least two Games (one Formed_Game and one Not_Formed_Game,
including one Game with L_j = U_j) and at least one cancellation in set C, for
which every metric in Requirement 6.1-6.9 matches a value computed by hand in
this file within 1e-9 absolute tolerance. Requirement 19.6 additionally pins the
undefined cases (empty G_f, empty C, Y_exact = 0, Q_exact = 0, Y_method !=
Y_exact, and no exact result), each of which must be reported as NaN with its
undefined flag set and never as 0.

Design of the fixture (so every number is exact, with no floating-point error):

* Three Games, all co-located with every Player (Haversine_Distance d = 0) and
  with each Game interval fully inside its Players' availability windows
  (Temporal_Compatibility T = 1). With ``alpha = 0.5`` the Edge_Cost of every
  Eligible_Edge is ``0.5 * (0 / r) + 0.5 * (1 - 1) = 0`` exactly, so the
  secondary objective Q = Sum (1 - c) over the Final_Assignment equals the
  number of Final pairs.
* ``g_formed``: L = 2, U = 4, with 3 of its Players assigned -> Formed_Game,
  n = 3; roster margin (3 - 2)/(4 - 2) = 0.5.
* ``g_lu``:     L = U = 2, with 2 of its Players assigned -> Formed_Game,
  n = 2; roster margin = 1 (the L = U convention of Req 6.3).
* ``g_notformed``: L = 3, U = 5, with 1 of its Players assigned -> a
  Not_Formed_Game (1 < 3), excluded from G_f and from the Final_Assignment.
* Each Game occupies a disjoint time slot and every Player is assigned to at
  most one Game, so there are no Overlapping_Games held and zero
  Constraint_Violations of every type.

Hand-computed static metrics (Req 6.1-6.4, 6.9):

* G_f = {g_formed, g_lu}, |G| = 3  -> formation_rate = 2/3.
* fill_rate   = (3 + 2) / (4 + 2) = 5/6.
* min_roster_margin = mean(0.5, 1.0) = 0.75.
* Final has 3 + 2 = 5 pairs -> mean_distance_mi = 0, mean_temporal = 1.
* All four Constraint_Violation counts = 0; runtime passes through unchanged.
* Against an exact result that fills g_formed to 4 (so Y_exact = 2,
  Q_exact = 4 + 2 = 6) while the Method's Q_method = 5: formation_gap =
  (2 - 2)/2 = 0, quality_gap = (6 - 5)/6 = 1/6.

Hand-computed dynamic metrics (Req 6.5-6.8): see ``test_dynamic_*`` below; the
event log carries two cancellations in C (one recovered, one not), a rejected
cancellation and an arrival that are not in C, with hand-set Churn /
reassignment counts.

This is an example/edge-case unit test (not a property test), so it does not use
Hypothesis; each test carries ``@pytest.mark.criteria(...)`` with the relevant
6.x ids for the Req 19.7 coverage check. Defined metrics are asserted within
1e-9; every undefined metric is asserted to be NaN with its flag set and never 0
(Req 6.11).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from engine.eligibility import build_graph
from engine.evaluator import EvaluationResult, evaluate
from engine.events import Event, EventRecord
from engine.metrics import dynamic_metrics, static_metrics
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

# Absolute tolerance pinned by Requirement 6.13 / 19.6.
TOL = 1e-9


# --------------------------------------------------------------------------- #
# Instance construction helpers
# --------------------------------------------------------------------------- #
# A wide availability window shared by every Player; each Game interval below
# falls fully inside it, so Temporal_Compatibility is exactly 1 for every edge.
_AVAIL_START = datetime(2024, 6, 1, 8, 0, 0, tzinfo=UTC)
_AVAIL_END = datetime(2024, 6, 1, 23, 0, 0, tzinfo=UTC)

# Three disjoint one-hour Game slots inside the availability window.
_SLOTS = {
    "g_formed": (
        datetime(2024, 6, 1, 10, 0, 0, tzinfo=UTC),
        datetime(2024, 6, 1, 11, 0, 0, tzinfo=UTC),
    ),
    "g_lu": (
        datetime(2024, 6, 1, 12, 0, 0, tzinfo=UTC),
        datetime(2024, 6, 1, 13, 0, 0, tzinfo=UTC),
    ),
    "g_notformed": (
        datetime(2024, 6, 1, 14, 0, 0, tzinfo=UTC),
        datetime(2024, 6, 1, 15, 0, 0, tzinfo=UTC),
    ),
}

# Roster bounds (L, U) per Game.
_BOUNDS = {
    "g_formed": (2, 4),
    "g_lu": (2, 2),  # L = U -> margin 1 (Req 6.3)
    "g_notformed": (3, 5),
}

# Every Player and Game sits at the same coordinate, so d = 0 for every edge.
_LAT = 40.0
_LON = -80.0


def _config() -> Config:
    """A valid Config with alpha = 0.5 and a radius large enough for d <= r."""
    return Config(radius_mi=10.0, tau=0.5, alpha=0.5, beta=1.0, gamma=0.0, seed=0)


def _player(pid: str) -> Player:
    """A Player co-located with every Game and available across every slot."""
    return Player(
        id=pid, lat=_LAT, lon=_LON, avail_start=_AVAIL_START, avail_end=_AVAIL_END
    )


def _game(gid: str) -> Game:
    """One worked-example Game with its disjoint slot and roster bounds."""
    start, end = _SLOTS[gid]
    lo, hi = _BOUNDS[gid]
    return Game(
        id=gid,
        lat=_LAT,
        lon=_LON,
        start=start,
        end=end,
        min_players=lo,
        max_players=hi,
    )


# Players: 3 for g_formed, 2 for g_lu, 1 for g_notformed (6 distinct Players, so
# no Player ever holds two Games -> no overlap violations).
_FORMED_PLAYERS = ("p1", "p2", "p3")
_LU_PLAYERS = ("p4", "p5")
_NOTFORMED_PLAYERS = ("p6",)
_ALL_PLAYERS = _FORMED_PLAYERS + _LU_PLAYERS + _NOTFORMED_PLAYERS


def _instance() -> Instance:
    """The three-Game worked-example Instance."""
    players = tuple(_player(pid) for pid in _ALL_PLAYERS)
    games = (_game("g_formed"), _game("g_lu"), _game("g_notformed"))
    return Instance(players=players, games=games, config=_config())


def _method_raw() -> list[tuple[str, str]]:
    """The Method's Raw_Assignment: 3 on g_formed, 2 on g_lu, 1 on g_notformed."""
    return (
        [(pid, "g_formed") for pid in _FORMED_PLAYERS]
        + [(pid, "g_lu") for pid in _LU_PLAYERS]
        + [(pid, "g_notformed") for pid in _NOTFORMED_PLAYERS]
    )


def _exact_raw() -> list[tuple[str, str]]:
    """An exact-result Raw_Assignment: g_formed filled to U = 4, g_lu to 2.

    Forms the same two Games (Y_exact = 2) but with one more Player on g_formed,
    so Q_exact = 4 + 2 = 6 while the Method's Q_method = 5.
    """
    return (
        [(pid, "g_formed") for pid in ("p1", "p2", "p3", "p6")]
        + [(pid, "g_lu") for pid in _LU_PLAYERS]
    )


def _assert_defined(mv, expected: float) -> None:
    """Assert a MetricValue is defined and within 1e-9 of ``expected``."""
    assert mv.undefined is False
    assert not math.isnan(mv.value)
    assert abs(mv.value - expected) <= TOL


def _assert_undefined(mv) -> None:
    """Assert a MetricValue is undefined: NaN value, flag set, never 0 (Req 6.11)."""
    assert mv.undefined is True
    assert math.isnan(mv.value)
    # NaN != 0, but assert explicitly that no numeric substitute leaked through.
    assert not (mv.value == 0)


# --------------------------------------------------------------------------- #
# Static metrics, all defined (Req 6.1-6.4, 6.9)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("6.1", "6.2", "6.3", "6.4", "6.9", "6.13", "19.6")
def test_static_metrics_match_hand_computed_values():
    """Every defined static metric of 6.1-6.9 matches the hand-computed value."""
    inst = _instance()
    graph = build_graph(inst)
    # Sanity: every one of the 6 Players is co-located with and available across
    # all 3 Games, so |E| = 6 x 3 = 18 (each edge has d = 0, T = 1, c = 0).
    assert len(graph.pi) == 18

    ev = evaluate(inst, graph, _method_raw())
    # Confirm the fixture classification before scoring metrics.
    assert ev.formed == frozenset({"g_formed", "g_lu"})
    assert ev.not_formed == frozenset({"g_notformed"})
    assert ev.over_capacity == frozenset()
    assert len(ev.final) == 5
    assert ev.static_obj == (2, 5.0)  # Q_method = 5 (c = 0 on every edge)

    exact = evaluate(inst, graph, _exact_raw())
    assert exact.static_obj == (2, 6.0)  # Y_exact = 2, Q_exact = 6

    runtime_s = 1.25
    m = static_metrics(inst, graph, ev, runtime_s=runtime_s, exact=exact)

    # Req 6.1: formation rate = |G_f| / |G| = 2 / 3.
    _assert_defined(m["formation_rate"], 2.0 / 3.0)
    # Req 6.2: fill rate = (3 + 2) / (4 + 2) = 5 / 6.
    _assert_defined(m["fill_rate"], 5.0 / 6.0)
    # Req 6.3: min-roster margin = mean(0.5, 1.0) = 0.75 (g_lu uses 1 for L = U).
    _assert_defined(m["min_roster_margin"], 0.75)
    # Req 6.4: mean distance = 0 (co-located), mean temporal = 1 (contained).
    _assert_defined(m["mean_distance_mi"], 0.0)
    _assert_defined(m["mean_temporal"], 1.0)
    # Req 6.9: the four Constraint_Violation counts are all 0, runtime unchanged.
    _assert_defined(m["violations_ineligible"], 0.0)
    _assert_defined(m["violations_over_capacity"], 0.0)
    _assert_defined(m["violations_overlap"], 0.0)
    _assert_defined(m["violations_duplicate"], 0.0)
    _assert_defined(m["runtime_s"], runtime_s)
    # Req 6.9: formation gap = (2 - 2) / 2 = 0; quality gap = (6 - 5) / 6 = 1/6.
    _assert_defined(m["formation_gap"], 0.0)
    _assert_defined(m["quality_gap"], 1.0 / 6.0)


# --------------------------------------------------------------------------- #
# Static undefined cases (Req 6.11, 19.6)
# --------------------------------------------------------------------------- #
def _fake_exact(y: int, q: float) -> EvaluationResult:
    """A minimal EvaluationResult carrying only the Static_Objective levels.

    ``static_metrics`` reads only ``exact.static_obj`` for the optimality gaps,
    so the remaining fields are set to benign values. This lets the Y_exact = 0
    and Q_exact = 0 gap branches be isolated exactly, which the geometry-based
    fixture (where every Edge_Cost is 0) cannot otherwise produce.
    """
    return EvaluationResult(
        final=frozenset(),
        formed=frozenset(),
        not_formed=frozenset(),
        over_capacity=frozenset(),
        waitlisted=frozenset(),
        unfilled={},
        violations={"ineligible": 0, "over_capacity": 0, "overlap": 0, "duplicate": 0},
        feasible=True,
        static_obj=(y, q),
        dynamic_obj=None,
        weighted_obj=None,
        churn=None,
        reassignments=None,
        objective_mismatch=None,
    )


@pytest.mark.criteria("6.1", "6.11", "19.6")
def test_formation_rate_undefined_when_no_games():
    """Req 6.1 undefined case: |G| = 0 -> formation rate NaN with flag set."""
    cfg = _config()
    inst = Instance(players=(), games=(), config=cfg)
    graph = build_graph(inst)
    ev = evaluate(inst, graph, [])
    m = static_metrics(inst, graph, ev, runtime_s=0.0)
    _assert_undefined(m["formation_rate"])


@pytest.mark.criteria("6.2", "6.3", "6.4", "6.11", "19.6")
def test_fill_margin_and_edge_means_undefined_when_g_f_empty():
    """Req 6.2-6.4 undefined cases: empty G_f and empty Final_Assignment.

    Assigning only 1 Player to g_notformed (L = 3) forms no Game, so G_f is
    empty and the Final_Assignment has zero pairs: fill rate, min-roster margin,
    mean distance, and mean temporal are all undefined (NaN, flag set, never 0).
    """
    inst = _instance()
    graph = build_graph(inst)
    ev = evaluate(inst, graph, [("p6", "g_notformed")])
    assert ev.formed == frozenset()
    assert len(ev.final) == 0

    m = static_metrics(inst, graph, ev, runtime_s=0.0)
    _assert_undefined(m["fill_rate"])
    _assert_undefined(m["min_roster_margin"])
    _assert_undefined(m["mean_distance_mi"])
    _assert_undefined(m["mean_temporal"])


@pytest.mark.criteria("6.9", "6.11", "19.6")
def test_gaps_undefined_when_no_exact_result():
    """Req 6.9 undefined case: no exact result -> both gaps NaN with flag set."""
    inst = _instance()
    graph = build_graph(inst)
    ev = evaluate(inst, graph, _method_raw())
    m = static_metrics(inst, graph, ev, runtime_s=0.0, exact=None)
    _assert_undefined(m["formation_gap"])
    _assert_undefined(m["quality_gap"])


@pytest.mark.criteria("6.9", "6.11", "19.6")
def test_formation_gap_undefined_when_y_exact_zero():
    """Req 6.9 undefined case: Y_exact = 0 -> formation gap NaN with flag set.

    With Y_exact = 0 and Q_exact = 0, the formation gap is undefined (division by
    Y_exact) and the quality gap is undefined as well (Y_method != Y_exact unless
    Y_method is also 0, and Q_exact = 0 regardless).
    """
    inst = _instance()
    graph = build_graph(inst)
    ev = evaluate(inst, graph, _method_raw())  # Y_method = 2
    exact = _fake_exact(y=0, q=0.0)
    m = static_metrics(inst, graph, ev, runtime_s=0.0, exact=exact)
    _assert_undefined(m["formation_gap"])
    _assert_undefined(m["quality_gap"])


@pytest.mark.criteria("6.9", "6.11", "19.6")
def test_quality_gap_undefined_when_q_exact_zero():
    """Req 6.9 undefined case: Y_method = Y_exact but Q_exact = 0 -> quality gap NaN.

    Y_exact = 2 matches the Method's Y_method = 2 so the formation gap is defined
    (and 0), but Q_exact = 0 makes the quality gap undefined.
    """
    inst = _instance()
    graph = build_graph(inst)
    ev = evaluate(inst, graph, _method_raw())  # Y_method = 2, Q_method = 5
    exact = _fake_exact(y=2, q=0.0)
    m = static_metrics(inst, graph, ev, runtime_s=0.0, exact=exact)
    _assert_defined(m["formation_gap"], 0.0)
    _assert_undefined(m["quality_gap"])


@pytest.mark.criteria("6.9", "6.11", "19.6")
def test_quality_gap_undefined_when_y_method_differs():
    """Req 6.9 undefined case: Y_method != Y_exact -> quality gap NaN with flag set.

    Y_exact = 3 (> Q_exact nonzero) differs from the Method's Y_method = 2, so
    the quality gap is undefined while the formation gap is defined = (3 - 2)/3.
    """
    inst = _instance()
    graph = build_graph(inst)
    ev = evaluate(inst, graph, _method_raw())  # Y_method = 2
    exact = _fake_exact(y=3, q=9.0)
    m = static_metrics(inst, graph, ev, runtime_s=0.0, exact=exact)
    _assert_defined(m["formation_gap"], (3.0 - 2.0) / 3.0)
    _assert_undefined(m["quality_gap"])


# --------------------------------------------------------------------------- #
# Dynamic metrics, hand-computed event log with >= 1 cancellation in C
# (Req 6.5-6.8, 6.13)
# --------------------------------------------------------------------------- #
# Engine_Time (integer seconds). Two cancellations in C: one recovered 10 min
# later, one never recovered. Each cancellation drops its Game from n >= L to
# n < L (membership in C), using L = 2 for both affected Games.
_G_RECOVERED = "g_formed"  # L = 2
_G_UNRECOVERED = "g_lu"  # L = U = 2

_CANCEL_RECOVERED_AT = 1_000_000
_CANCEL_UNRECOVERED_AT = 2_000_000
_RECOVERY_DELTA_S = 600  # 10 minutes


def _dynamic_games() -> dict:
    """game_id -> Game map so C membership uses the exact L_j test (Req 6.5)."""
    return {g.id: g for g in _instance().games}


def _event_log() -> list[EventRecord]:
    """A hand-built event log with two cancellations in C and two events not in C.

    * ``rec_recovered`` -- a cancellation on g_formed dropping n 2 -> 1 (< L = 2),
      recovered 10 minutes later (``recovered_at_s`` set); churn 1, reassign 1.
    * ``rec_unrecovered`` -- a cancellation on g_lu dropping n 2 -> 1 (< L = 2),
      never recovered (``recovered_at_s`` None); churn 0, reassign 0.
    * ``rec_rejected`` -- a rejected cancellation (unknown Player): not accepted,
      so not in C; contributes 0 churn / 0 reassignments.
    * ``rec_arrival`` -- an arriving-player event that adds one pair: not a
      cancellation, so not in C, but contributes churn 1 / reassign 1.

    So |C| = 2, |C_r| = 1; both affected Games are distinct; churn_total = 2 and
    reassignments_total = 2 over the whole log.
    """
    rec_recovered = EventRecord(
        event=Event(time_s=_CANCEL_RECOVERED_AT, kind="cancel", entity_id="p1"),
        accepted=True,
        reason=None,
        added=frozenset({("p7", _G_RECOVERED)}),
        removed=frozenset({("p1", _G_RECOVERED)}),
        affected_game=_G_RECOVERED,
        n_before=2,
        n_after=1,
        n_end=2,
        churn=1,
        reassignments=1,
        recovered_at_s=_CANCEL_RECOVERED_AT + _RECOVERY_DELTA_S,
    )
    rec_unrecovered = EventRecord(
        event=Event(time_s=_CANCEL_UNRECOVERED_AT, kind="cancel", entity_id="p4"),
        accepted=True,
        reason=None,
        added=frozenset(),
        removed=frozenset({("p4", _G_UNRECOVERED)}),
        affected_game=_G_UNRECOVERED,
        n_before=2,
        n_after=1,
        n_end=1,
        churn=0,
        reassignments=0,
        recovered_at_s=None,
    )
    rec_rejected = EventRecord(
        event=Event(time_s=3_000_000, kind="cancel", entity_id="ghost"),
        accepted=False,
        reason="unknown player",
        added=frozenset(),
        removed=frozenset(),
        affected_game=None,
        n_before=None,
        n_after=None,
        n_end=None,
        churn=0,
        reassignments=0,
        recovered_at_s=None,
    )
    rec_arrival = EventRecord(
        event=Event(time_s=4_000_000, kind="arrive_player", entity_id="p8"),
        accepted=True,
        reason=None,
        added=frozenset({("p8", _G_RECOVERED)}),
        removed=frozenset(),
        affected_game=None,
        n_before=None,
        n_after=None,
        n_end=None,
        churn=1,
        reassignments=1,
        recovered_at_s=None,
    )
    return [rec_recovered, rec_unrecovered, rec_rejected, rec_arrival]


@pytest.mark.criteria("6.5", "6.6", "6.7", "6.8", "6.13")
def test_dynamic_metrics_match_hand_computed_values():
    """Every defined dynamic metric of 6.5-6.8 matches the hand-computed value."""
    log = _event_log()
    # g_formed (recovered cancellation) is a Formed_Game at kickoff; g_lu (the
    # unrecovered cancellation) is not -> post-cancellation formation = 1/2.
    kickoff_formed = {_G_RECOVERED: True, _G_UNRECOVERED: False}

    m = dynamic_metrics(log, kickoff_formed, games=_dynamic_games())

    # Req 6.5: recovery rate = |C_r| / |C| = 1 / 2.
    _assert_defined(m["recovery_rate"], 0.5)
    # Req 6.6: mean recovery time = 600 s / 60 = 10 minutes over C_r (one entry).
    _assert_defined(m["recovery_time_mean_min"], _RECOVERY_DELTA_S / 60.0)
    # Req 6.7: post-cancellation formation rate = 1 of 2 affected Games formed.
    _assert_defined(m["post_cancel_formation_rate"], 0.5)
    # Req 6.8: Churn and reassignment totals summed over every handled event.
    _assert_defined(m["churn_total"], 2.0)
    _assert_defined(m["reassignments_total"], 2.0)


@pytest.mark.criteria("6.5", "6.6", "6.7", "6.11", "19.6")
def test_dynamic_metrics_undefined_when_c_empty():
    """Req 6.5-6.7 undefined cases: empty C -> rate, time, and formation NaN.

    An event log with no cancellation in C (only a rejected cancellation and an
    arrival) leaves C empty, so recovery rate, mean recovery time, and
    post-cancellation formation rate are all undefined; churn / reassignment
    totals stay defined because they sum over every handled event (Req 6.8).
    """
    log = [r for r in _event_log() if r.event.kind != "cancel" or not r.accepted]
    # Only the rejected cancellation and the arrival remain -> C is empty.
    m = dynamic_metrics(log, kickoff_formed={}, games=_dynamic_games())

    _assert_undefined(m["recovery_rate"])
    _assert_undefined(m["recovery_time_mean_min"])
    _assert_undefined(m["post_cancel_formation_rate"])
    # Churn / reassignment totals are still defined (the arrival contributes 1).
    _assert_defined(m["churn_total"], 1.0)
    _assert_defined(m["reassignments_total"], 1.0)


@pytest.mark.criteria("6.6", "6.11", "19.6")
def test_recovery_time_undefined_when_c_r_empty():
    """Req 6.6 undefined case: C non-empty but C_r empty -> mean recovery time NaN.

    Keeping only the unrecovered cancellation makes |C| = 1 (recovery rate
    defined = 0) while C_r is empty, so the mean recovery time is undefined.
    """
    rec_unrecovered = _event_log()[1]
    assert rec_unrecovered.recovered_at_s is None
    m = dynamic_metrics(
        [rec_unrecovered],
        kickoff_formed={_G_UNRECOVERED: False},
        games=_dynamic_games(),
    )
    _assert_defined(m["recovery_rate"], 0.0)
    _assert_undefined(m["recovery_time_mean_min"])
