"""Hand-built regression tests for the two v2 seed-6 locality counterexamples.

Source: ``docs/plans/PitchUp_Third_Draft_Plan.md`` lines 89-93 (finding C7) and
line 265 (step 9: keep the two Hypothesis counterexamples as regression tests).
The plan records two failures of the v2 handler:

* an arriving game changed game g5, outside the arrival's scope, through a donor
  game;
* a cancellation changed game g3, a second future game of the canceller that the
  handler did not track.

The original seed-6 inputs were never saved, so each instance below is built by
hand from the plan's description. No seed, no Hypothesis, no skips. Helpers and
constants come from ``tests/stage5/test_proposed_dynamic.py``. Explicit edges
make every Edge_Cost c = 0, so the Algorithm 2 scores are the ones worked out in
that module's docstring.

Decision D6 (plan line 33) is the written locality rule: the affected game, its
donor games (not yet kicked off), and the arrival's scope. Both tests assert the
outcome under that rule.
"""

from __future__ import annotations

import pytest

from engine.evaluator import evaluate
from engine.events import Event, loss_units
from engine.methods.dynamic_base import DynamicState
from engine.methods.proposed_dynamic import make_proposed_handler
from tests.stage5.test_proposed_dynamic import (
    _END2,
    _START2,
    _T0,
    _cancel,
    _config,
    _game,
    _player,
    _state,
)

_ZERO = {"ineligible": 0, "over_capacity": 0, "overlap": 0, "duplicate": 0}


def _assert_feasible(state: DynamicState, assignment) -> None:
    """Req 11.7: the Evaluator reports zero violations for ``assignment``."""
    ev = evaluate(state.instance, state.graph, sorted(assignment))
    assert ev.violations == _ZERO
    assert ev.feasible is True


@pytest.mark.criteria("11.3", "11.4", "11.5")
def test_arrival_through_donor_changes_only_scope_and_undecided_donor():
    """Plan C7, first counterexample: an arriving game reaches its minimum through a donor.

    Game g4 arrives at t (18:00 kickoff window, 17:00 event time). Its scope under
    Req 11.5 is {g4}, since the arrival is a game. Player p1 holds only g5 (same
    window, so g4 and g5 overlap) and has an Eligible_Edge to g4. Game g5 has
    kickoff 18:00 after t, and it keeps n5 - 1 = 1 >= L5 = 1 after p1 leaves.
    Player p2 holds g5 too, but has no edge to g4.

    Under D6 the only Player who can fill g4 is p1, and the donor move is legal
    because g5 has not kicked off and stays viable. The assignment becomes
    {(p1, g4), (p2, g5)}: g4 reaches L4 = 1 and g5 keeps p2. The changed games are
    {g4} plus the donor g5, and no other game changes.
    """
    p1 = _player("p1")
    p2 = _player("p2")
    g4 = _game("g4", 1, 2)
    g5 = _game("g5", 1, 3)
    edges = {("p1", "g4"), ("p1", "g5"), ("p2", "g5")}
    x0 = {("p1", "g5"), ("p2", "g5")}
    state = _state([p1, p2], [g4, g5], edges, x0)
    handler = make_proposed_handler(_config())

    rec = handler.handle(
        state, Event(time_s=_T0, kind="arrive_game", entity_id="g4")
    )

    assert rec.accepted is True
    assert rec.added == frozenset({("p1", "g4")})
    assert rec.removed == frozenset({("p1", "g5")})
    assert state.assignment == {("p1", "g4"), ("p2", "g5")}
    assert state.roster_size("g4") == 1  # reached L4 = 1
    assert state.roster_size("g5") == 1  # donor kept L5 = 1
    assert "g4" not in handler.pending
    # Games whose roster differs from x0: the in-scope g4 and the donor g5 only.
    changed = {g for _p, g in x0 ^ state.assignment}
    assert changed == {"g4", "g5"}
    # D6: the donor g5 has not kicked off at the event time, and it stays viable.
    assert state.kickoff_s("g5") > _T0
    assert handler.pending == {}
    _assert_feasible(state, state.assignment)


@pytest.mark.criteria("11.1", "11.3")
def test_cancel_tracks_and_recovers_the_second_future_game():
    """Plan C7, second counterexample: the canceller's second future game g3.

    Player p1 holds g1 (18:00 kickoff, L1 = 2) and g3 (20:00 kickoff, L3 = 2),
    which do not overlap. Each game holds p1 plus one other Player: g1 holds p2,
    and g3 holds p3. p1 cancels at t (17:00), so both future games lose p1 and
    both drop to n = 1 < 2. The v2 handler tracked only g1, so g3 was never
    recovered.

    Under Req 11.1 and D6 both games are handled in id order:
    - g1: p3 has no edge to g1 and no other Player qualifies, so g1 stays pending.
    - g3: p4 is unassigned with an Eligible_Edge to g3 (case (a), no donor). p4
      joins g3, which reaches L3 = 2 at t.
    The assignment becomes {(p2, g1), (p3, g3), (p4, g3)}. The removed pairs are
    (p1, g1) and (p1, g3). The record carries one loss unit per future game, and
    the second unit (g3) recovers at t. Churn is 0, because p4 was unassigned
    before the event and counts as a recruit.
    """
    p1 = _player("p1")
    p2 = _player("p2")
    p3 = _player("p3")
    p4 = _player("p4")
    g1 = _game("g1", 2, 3)
    g3 = _game("g3", 2, 3, start=_START2, end=_END2)
    edges = {
        ("p1", "g1"),
        ("p2", "g1"),
        ("p1", "g3"),
        ("p3", "g3"),
        ("p4", "g3"),
    }
    x0 = {("p1", "g1"), ("p2", "g1"), ("p1", "g3"), ("p3", "g3")}
    state = _state([p1, p2, p3, p4], [g1, g3], edges, x0)
    handler = make_proposed_handler(_config())

    rec = handler.handle(state, _cancel("p1"))

    assert rec.accepted is True
    assert rec.removed == frozenset({("p1", "g1"), ("p1", "g3")})
    assert rec.added == frozenset({("p4", "g3")})
    assert state.assignment == {("p2", "g1"), ("p3", "g3"), ("p4", "g3")}
    assert set(handler.pending) == {"g1"}

    units = loss_units(rec)
    assert [u.affected_game for u in units] == ["g1", "g3"]
    assert units[1].n_before == 2 and units[1].n_after == 1
    assert units[1].n_end == 2
    assert units[1].recovered_at_s == _T0
    assert rec.churn == 0 and rec.reassignments == 0
    _assert_feasible(state, state.assignment)
