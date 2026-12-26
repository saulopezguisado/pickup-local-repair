"""Stage 2 tests for ``donor_candidate_events`` (V3.A25 part (a)).

A donor candidate is a candidate Player who holds exactly one overlapping Game k and
would move from k (case (b) of the V3.A16 candidate rule, decision D30). The handler
sets ``EventRecord.donor_candidate`` when a case (b) candidate is listed during the
event. ``dynamic_metrics`` counts those records. The metric is NaN with its flag set
when the log has no cancellation event, and a defined count otherwise.

The handler tests reuse the hand scenarios of ``tests/stage5/test_v3_candidate_rule.py``
on explicit edge sets, so Edge_Costs are 0 and the candidate lists are exact.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from engine.eligibility import build_graph
from engine.events import Event, EventRecord
from engine.methods.dynamic_base import DynamicState
from engine.methods.proposed_dynamic import make_proposed_handler
from engine.metrics import dynamic_metrics
from engine.model import Config, Game, Instance, Player
from engine.timeutil import to_engine_time

UTC = timezone.utc

_A_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_A_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_B_START = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_B_END = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)
_KICKOFF_S = to_engine_time(_A_START, "g", "start")
# Event time 17:00, before the kickoff of every window used here.
_T0 = _KICKOFF_S - 3600


def _config() -> Config:
    return Config(radius_mi=50.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)


def _player(pid: str) -> Player:
    return Player(id=pid, lat=0.0, lon=0.0, avail_start=_A_START, avail_end=_B_END)


def _game(gid: str, lo: int, hi: int, *, start=_A_START, end=_A_END) -> Game:
    return Game(id=gid, lat=0.0, lon=0.0, start=start, end=end, min_players=lo, max_players=hi)


def _state(players, games, edges, assignment) -> DynamicState:
    inst = Instance(
        players=tuple(players),
        games=tuple(games),
        config=_config(),
        explicit_edges=frozenset(edges),
    )
    return DynamicState(instance=inst, graph=build_graph(inst), assignment=set(assignment))


def _cancel(pid: str, t: int = _T0) -> Event:
    return Event(time_s=t, kind="cancel", entity_id=pid)


def _record(kind: str, *, donor: bool, time_s: int = _T0) -> EventRecord:
    """A hand record with the fields ``dynamic_metrics`` reads, and ``donor_candidate``."""
    entity = "p_cancel" if kind == "cancel" else "p_new"
    return EventRecord(
        event=Event(time_s=time_s, kind=kind, entity_id=entity),
        accepted=True,
        reason=None,
        added=frozenset(),
        removed=frozenset(),
        affected_game=None,
        n_before=None,
        n_after=None,
        n_end=None,
        churn=0,
        reassignments=0,
        recovered_at_s=None,
        donor_candidate=donor,
    )


# ---------------------------------------------------------------------------
# (a) A case (b) candidate sets the flag
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4")
def test_case_b_candidate_sets_donor_candidate_true():
    """p3 holds only gK, which overlaps gJ, so p3 is a case (b) candidate for gJ.

    gJ and gK both run 18:00-20:00 and overlap. Cancelling p4 leaves gJ at {p2}, and
    p3 moves from gK (the donor rule holds: n_K = 3, L_K = 2). The record must report
    the donor candidate, and the move itself must still happen.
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

    rec = handler.handle(state, _cancel("p4"))

    assert rec.accepted is True
    assert ("p3", "gK") in rec.removed
    assert rec.donor_candidate is True


# ---------------------------------------------------------------------------
# (b) Only case (a) candidates leave the flag False, and the flag resets per event
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4")
def test_case_a_only_candidates_leave_donor_candidate_false_and_flag_resets():
    """A candidate whose Game only touches gB is case (a), so the flag stays False.

    p3 holds gA (20:00-22:00), which does not overlap gB (18:00-20:00). It is the only
    candidate for gB, and it joins with no donor. The handler is the same instance that
    just handled a case (b) event, so the test also checks that the flag from that event
    is reset and does not carry over.
    """
    handler = make_proposed_handler(_config())

    # First event: a case (b) candidate, so the flag is set.
    donor_players = [_player(f"p{i}") for i in (2, 3, 4, 5, 6)]
    gJ = _game("gJ", 2, 3)
    gK = _game("gK", 2, 3)
    donor_edges = {
        ("p2", "gJ"), ("p4", "gJ"), ("p3", "gJ"),
        ("p3", "gK"), ("p5", "gK"), ("p6", "gK"),
    }
    donor_assignment = {("p2", "gJ"), ("p4", "gJ"), ("p3", "gK"), ("p5", "gK"), ("p6", "gK")}
    donor_state = _state(donor_players, [gJ, gK], donor_edges, donor_assignment)
    assert handler.handle(donor_state, _cancel("p4")).donor_candidate is True

    # Second event: only a case (a) candidate.
    players = [_player(f"p{i}") for i in (2, 3, 4, 5)]
    gB = _game("gB", 2, 3)
    gA = _game("gA", 2, 3, start=_B_START, end=_B_END)
    edges = {("p2", "gB"), ("p4", "gB"), ("p3", "gB"), ("p3", "gA"), ("p5", "gA")}
    assignment = {("p2", "gB"), ("p4", "gB"), ("p3", "gA"), ("p5", "gA")}
    state = _state(players, [gA, gB], edges, assignment)

    rec = handler.handle(state, _cancel("p4"))

    assert rec.accepted is True
    assert ("p3", "gB") in rec.added
    assert rec.removed == frozenset({("p4", "gB")})
    assert rec.donor_candidate is False


# ---------------------------------------------------------------------------
# (c) dynamic_metrics counts the flagged records, and is undefined without cancels
# ---------------------------------------------------------------------------
@pytest.mark.criteria("6.11")
def test_dynamic_metrics_counts_donor_candidate_events_and_is_undefined_without_cancel():
    """The count is the number of records with the flag, over a log with a cancellation.

    Two records are flagged (one cancel, one arrival) and one cancel is not, so the
    count is 2. A log with cancellations but no flagged record gives a defined 0. A log
    with no cancellation event at all is NaN with the flag set, never 0.
    """
    log = [
        _record("cancel", donor=True),
        _record("cancel", donor=False, time_s=_T0 + 60),
        _record("arrive_player", donor=True, time_s=_T0 + 120),
    ]
    m = dynamic_metrics(log, {})
    assert m["donor_candidate_events"].undefined is False
    assert m["donor_candidate_events"].value == 2.0

    none_flagged = [_record("cancel", donor=False)]
    m = dynamic_metrics(none_flagged, {})
    assert m["donor_candidate_events"].undefined is False
    assert m["donor_candidate_events"].value == 0.0

    no_cancel = [_record("arrive_player", donor=True)]
    m = dynamic_metrics(no_cancel, {})
    assert m["donor_candidate_events"].undefined is True
    assert math.isnan(m["donor_candidate_events"].value)
    assert m["donor_candidate_events"].value != 0
