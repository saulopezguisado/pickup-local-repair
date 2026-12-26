"""Stage 2 worked-example unit test for the Evaluator (Req 5.5).

Requirement 5.5 pins a single hand-worked scenario the Evaluator must reproduce:
one Game with L_j = 7, U_j = 11, no Overlapping_Games, and every Player holding
an Eligible_Edge to that Game. Six Raw_Assignments are checked, each by its
distinct-player count n_j:

* **6 assigned** -> a Not_Formed_Game (6 < 7); the Final_Assignment is empty and
  all 6 eligible Players are Waitlisted_Players (released by Req 5.3 / 5.4).
* **7, 9, 11 assigned** -> a Formed_Game (7 <= n_j <= 11) with zero
  Constraint_Violations of every type.
* **11 of 12 eligible assigned** -> a Formed_Game with exactly 1
  Waitlisted_Player (the single unassigned eligible Player).
* **all 12 assigned** -> exactly one type (b) Constraint_Violation (n_j = 12 >
  U_j = 11) and no violation of any other type; the over-capacity Game is
  excluded from the Final_Assignment (Req 5.2 / 5.3).

This is an example/edge-case unit test (not a property test), so it does not use
Hypothesis; it carries ``@pytest.mark.criteria("5.5")`` for the Req 19.7
coverage check. It asserts against the public contract of
:func:`engine.evaluator.evaluate` and :class:`engine.model.Instance`.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

# A single shared availability / game window. Every Player is co-located with
# the Game and time-compatible, so geometry-based eligibility holds for all
# (and there are no Overlapping_Games, since there is only one Game).
_T0 = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_T1 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)

# The single Game of the worked example: L_j = 7, U_j = 11 (Req 5.5).
_L = 7
_U = 11


def _config() -> Config:
    """A valid Config with a radius large enough that every Player is eligible."""
    return Config(
        radius_mi=10.0,
        tau=0.5,
        alpha=0.5,
        beta=1.0,
        gamma=0.0,
        seed=0,
    )


def _player(idx: int) -> Player:
    """A Player co-located and time-compatible with the Game (so it is eligible)."""
    return Player(id=f"p{idx}", lat=40.0, lon=-80.0, avail_start=_T0, avail_end=_T1)


def _game() -> Game:
    """The single worked-example Game with L_j = 7, U_j = 11."""
    return Game(
        id="g1",
        lat=40.0,
        lon=-80.0,
        start=_T0,
        end=_T1,
        min_players=_L,
        max_players=_U,
    )


def _instance(n_players: int) -> Instance:
    """An Instance with ``n_players`` eligible Players and the single Game."""
    players = tuple(_player(i) for i in range(1, n_players + 1))
    inst = Instance(players=players, games=(_game(),), config=_config())
    return inst


def _raw(n_assigned: int) -> list[tuple[str, str]]:
    """A Raw_Assignment placing the first ``n_assigned`` Players onto the Game."""
    return [(f"p{i}", "g1") for i in range(1, n_assigned + 1)]


def _eval(n_players: int, n_assigned: int):
    """Build the Instance / graph and evaluate ``n_assigned`` Players on the Game."""
    inst = _instance(n_players)
    graph = build_graph(inst)
    # Sanity: every Player really does hold an Eligible_Edge to the Game, so the
    # scenario matches the Req 5.5 premise.
    assert len(graph.pi) == n_players
    return evaluate(inst, graph, _raw(n_assigned))


# --------------------------------------------------------------------------- #
# 6 assigned -> Not_Formed_Game, 6 Waitlisted_Players (Req 5.5, 5.2, 5.3, 5.4)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("5.5")
def test_six_assigned_is_not_formed_with_six_waitlisted():
    """6 < L_j = 7: the Game is not formed, Final is empty, all 6 are waitlisted."""
    result = _eval(n_players=6, n_assigned=6)

    assert result.not_formed == frozenset({"g1"})
    assert result.formed == frozenset()
    assert result.over_capacity == frozenset()
    # The not-formed Game contributes no pair to the Final_Assignment (Req 5.3).
    assert result.final == frozenset()
    # Every eligible Player is released onto the waitlist (Req 5.4).
    assert result.waitlisted == frozenset(f"p{i}" for i in range(1, 7))
    assert len(result.waitlisted) == 6
    # No Constraint_Violations: the pairs are eligible, no duplicates, no
    # overlap, and n_j < L_j is a formation outcome, not a violation (Req 5.2).
    assert result.violations == {
        "ineligible": 0,
        "over_capacity": 0,
        "overlap": 0,
        "duplicate": 0,
    }
    assert result.feasible is True
    # Primary objective level is the Formed_Game count: zero here.
    assert result.static_obj[0] == 0


# --------------------------------------------------------------------------- #
# 7, 9, 11 assigned -> Formed_Game, zero Constraint_Violations (Req 5.5)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("5.5")
@pytest.mark.parametrize("n_assigned", [7, 9, 11])
def test_within_bounds_is_formed_with_zero_violations(n_assigned):
    """7 <= n_j <= 11: the Game is formed with zero Constraint_Violations."""
    result = _eval(n_players=12, n_assigned=n_assigned)

    assert result.formed == frozenset({"g1"})
    assert result.not_formed == frozenset()
    assert result.over_capacity == frozenset()
    # Every assigned pair survives into the Final_Assignment.
    assert result.final == frozenset((f"p{i}", "g1") for i in range(1, n_assigned + 1))
    assert len(result.final) == n_assigned
    assert result.violations == {
        "ineligible": 0,
        "over_capacity": 0,
        "overlap": 0,
        "duplicate": 0,
    }
    assert result.feasible is True
    # Exactly one Formed_Game.
    assert result.static_obj[0] == 1
    # The unfilled count is U_j - n_j on the Final_Assignment.
    assert result.unfilled["g1"] == _U - n_assigned


# --------------------------------------------------------------------------- #
# 11 of 12 eligible assigned -> Formed_Game, exactly 1 Waitlisted_Player (Req 5.5)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("5.5")
def test_eleven_of_twelve_is_formed_with_one_waitlisted():
    """11 assigned of 12 eligible: formed, with the one unassigned Player waitlisted."""
    result = _eval(n_players=12, n_assigned=11)

    assert result.formed == frozenset({"g1"})
    assert result.not_formed == frozenset()
    assert result.over_capacity == frozenset()
    assert len(result.final) == 11
    # Exactly the single unassigned eligible Player (p12) is waitlisted (Req 5.4).
    assert result.waitlisted == frozenset({"p12"})
    assert len(result.waitlisted) == 1
    assert result.violations == {
        "ineligible": 0,
        "over_capacity": 0,
        "overlap": 0,
        "duplicate": 0,
    }
    assert result.feasible is True


# --------------------------------------------------------------------------- #
# all 12 assigned -> exactly 1 type (b) Constraint_Violation (Req 5.5, 5.1b)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("5.5")
def test_twelve_assigned_is_one_type_b_violation():
    """n_j = 12 > U_j = 11: exactly one type (b) violation, and only type (b)."""
    result = _eval(n_players=12, n_assigned=12)

    # The Game is over capacity: counted only under type (b), neither formed nor
    # not-formed (Req 5.2).
    assert result.over_capacity == frozenset({"g1"})
    assert result.formed == frozenset()
    assert result.not_formed == frozenset()
    # Exactly one type (b) Constraint_Violation and no other type (Req 5.5).
    assert result.violations == {
        "ineligible": 0,
        "over_capacity": 1,
        "overlap": 0,
        "duplicate": 0,
    }
    assert result.feasible is False
    # The over-capacity Game is excluded from the Final_Assignment (Req 5.3), so
    # its pairs do not count toward the objective and it reports U_j unfilled.
    assert result.final == frozenset()
    assert result.static_obj[0] == 0
    assert result.unfilled["g1"] == _U
