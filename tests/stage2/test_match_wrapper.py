"""Stage 2 unit tests for the common ``match`` wrapper (Req 1.1, 1.7, 4.6).

Every Method is written as a small ``core`` and wrapped by
:func:`engine.methods.base.make_match` into the identical
``match(players, games, config)`` callable (Req 1.4). This module exercises that
wrapper directly with a *test-only* trivial ``core`` so the wrapper's contract is
checked independently of any real Method:

* **Req 1.1 result shape** -- every field the result object must carry is present
  and has the right type: the Raw_Assignment, the Final_Assignment,
  Formed_Games, Waitlisted_Players, the per-Game unfilled counts
  (U_j - n_j for every Game in G, computed on the Final_Assignment), the
  Constraint_Violation counts and the Static_Objective (both from the
  Evaluator), and a non-negative wall-clock ``runtime_s``.
* **Req 1.1 empty inputs** -- a call with empty ``players`` or empty ``games``
  still returns a well-formed result (empty Raw_Assignment, |E| = 0).
* **Req 1.1 unfilled = U_j for Not_Formed_Games** -- a Game that does not reach
  its minimum roster reports its full capacity U_j as unfilled.
* **Req 4.6 instance-size reports** -- |P|, |G|, |E|, and the Overlapping_Games
  pair count are reported, plus the explicit-eligibility flag and
  ``solver_info``.
* **Req 1.7 input immutability** -- the ``players``, ``games``, and ``config``
  arguments are unchanged after a normal return *and* after a ``core`` that
  raises. The wrapper's test-mode deep-compare guard is active under pytest, so
  these assertions exercise it directly.

These are example/edge-case unit tests (not property tests), so they do not use
Hypothesis; each carries ``@pytest.mark.criteria(...)`` for the Req 19.7
coverage check. They assert against the public contract of
:func:`engine.methods.base.make_match`, :class:`engine.results.MatchResult`, and
:class:`engine.model.Instance`.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine.evaluator import EvaluationResult
from engine.methods.base import make_match
from engine.model import Config, Game, Player
from engine.results import MatchResult

UTC = timezone.utc

# A single shared availability / game window. Players are co-located and
# time-compatible with the Game so geometry-based eligibility holds for all.
_T0 = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_T1 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)

_LAT = 40.0
_LON = -80.0


def _config() -> Config:
    """A valid Config with a radius large enough that every Player is eligible."""
    return Config(radius_mi=10.0, tau=0.5, alpha=0.5, beta=1.0, gamma=0.0, seed=0)


def _player(idx: int) -> Player:
    """A Player co-located and time-compatible with the Game (so it is eligible)."""
    return Player(
        id=f"p{idx}", lat=_LAT, lon=_LON, avail_start=_T0, avail_end=_T1
    )


def _game(min_players: int, max_players: int) -> Game:
    """A single Game at the shared location with the given roster bounds."""
    return Game(
        id="g1",
        lat=_LAT,
        lon=_LON,
        start=_T0,
        end=_T1,
        min_players=min_players,
        max_players=max_players,
    )


def _assign_first(n_assigned: int):
    """A test-only ``core`` that assigns the first ``n_assigned`` Players to g1.

    Signature matches the wrapper's ``core(instance, graph)`` contract and
    returns ``(raw, reported_obj, solver_info)``. It never touches its inputs,
    so the Req 1.7 immutability guard is satisfied on the return path.
    """

    def core(instance, graph):
        raw = [(f"p{i}", "g1") for i in range(1, n_assigned + 1)]
        return raw, None, {"note": "trivial-core"}

    core.method_id = "trivial"
    return core


def _raising_core(core_exc: Exception):
    """A test-only ``core`` that raises ``core_exc`` without touching inputs."""

    def core(instance, graph):
        raise core_exc

    core.method_id = "raiser"
    return core


# --------------------------------------------------------------------------- #
# Req 1.1: every result field is present with the right type
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("1.1", "4.6")
def test_result_carries_every_required_field():
    """A normal ``match`` call returns a MatchResult with every Req 1.1 field."""
    players = tuple(_player(i) for i in range(1, 8))  # 7 players
    games = (_game(min_players=3, max_players=11),)
    config = _config()

    match = make_match(_assign_first(7))
    result = match(players, games, config)

    # Same result type for every Method (Req 1.4).
    assert isinstance(result, MatchResult)

    # Raw_Assignment: a tuple of (player, game) pairs, duplicates preserved as a
    # tuple rather than a set (Req 1.1, 5.1d).
    assert isinstance(result.raw, tuple)
    assert result.raw == tuple((f"p{i}", "g1") for i in range(1, 8))

    # The Evaluator-computed fields of Req 1.1 are reachable via `evaluation`:
    # Final_Assignment, Formed_Games, Waitlisted_Players, unfilled, violation
    # counts, and the Static_Objective (Req 1.1, 5.1, 5.9).
    assert isinstance(result.evaluation, EvaluationResult)
    ev = result.evaluation
    assert ev.formed == frozenset({"g1"})  # 3 <= 7 <= 11 -> formed
    assert ev.final == frozenset((f"p{i}", "g1") for i in range(1, 8))
    assert ev.waitlisted == frozenset()
    # Unfilled is U_j - n_j on the Final_Assignment, present for every Game.
    assert ev.unfilled == {"g1": 11 - 7}
    # The four Constraint_Violation counts are present (Req 5.1).
    assert set(ev.violations) == {
        "ineligible",
        "over_capacity",
        "overlap",
        "duplicate",
    }
    # The lexicographic Static_Objective: (|formed|, quality) (Req 5.9).
    assert ev.static_obj[0] == 1

    # Wall-clock runtime: a non-negative number of seconds (Req 1.1).
    assert isinstance(result.runtime_s, float)
    assert result.runtime_s >= 0.0

    # Instance-size reports (Req 4.6): |P|, |G|, |E|, overlap-pair count.
    assert result.n_players == 7
    assert result.n_games == 1
    assert result.n_edges == 7  # every Player is eligible to the single Game
    assert result.n_overlap_pairs == 0  # only one Game -> no Overlapping_Games
    # Eligibility was built from geometry here, not supplied explicitly (Req 4.7).
    assert result.eligibility_explicit is False
    # solver_info is carried through from the core (Req 4.6).
    assert result.solver_info == {"note": "trivial-core"}


# --------------------------------------------------------------------------- #
# Req 1.1: empty inputs still return a well-formed result
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("1.1", "4.6")
def test_empty_players_returns_well_formed_result():
    """Empty ``players`` short-circuits to an empty Raw_Assignment, |E| = 0."""
    games = (_game(min_players=3, max_players=11),)
    config = _config()

    match = make_match(_assign_first(5))
    result = match((), games, config)

    assert isinstance(result, MatchResult)
    assert result.raw == ()
    assert result.n_players == 0
    assert result.n_games == 1
    assert result.n_edges == 0
    assert result.n_overlap_pairs == 0
    assert result.runtime_s >= 0.0
    assert result.evaluation.final == frozenset()
    assert result.evaluation.formed == frozenset()
    # The single Game has no assigned Players, so it is not formed and reports
    # its full capacity as unfilled (Req 1.1).
    assert result.evaluation.unfilled == {"g1": 11}


@pytest.mark.criteria("1.1", "4.6")
def test_empty_games_returns_well_formed_result():
    """Empty ``games`` short-circuits to an empty Raw_Assignment, |E| = 0."""
    players = tuple(_player(i) for i in range(1, 4))
    config = _config()

    match = make_match(_assign_first(5))
    result = match(players, (), config)

    assert isinstance(result, MatchResult)
    assert result.raw == ()
    assert result.n_players == 3
    assert result.n_games == 0
    assert result.n_edges == 0
    assert result.n_overlap_pairs == 0
    assert result.runtime_s >= 0.0
    assert result.evaluation.final == frozenset()
    # No Games, so there are no unfilled entries to report.
    assert dict(result.evaluation.unfilled) == {}


# --------------------------------------------------------------------------- #
# Req 1.1: a Not_Formed_Game reports U_j unfilled
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("1.1")
def test_not_formed_game_reports_full_capacity_unfilled():
    """A Game below its minimum roster reports U_j unfilled (Req 1.1)."""
    # 11 Players available, but only 3 assigned to a Game needing L_j = 7.
    players = tuple(_player(i) for i in range(1, 12))
    games = (_game(min_players=7, max_players=11),)
    config = _config()

    match = make_match(_assign_first(3))  # 3 < 7 -> Not_Formed_Game
    result = match(players, games, config)

    ev = result.evaluation
    assert ev.not_formed == frozenset({"g1"})
    assert ev.formed == frozenset()
    # No pair of a Not_Formed_Game survives into Final, so n_j = 0 on Final and
    # the Game reports its full capacity U_j = 11 as unfilled (Req 1.1).
    assert ev.final == frozenset()
    assert ev.unfilled == {"g1": 11}


# --------------------------------------------------------------------------- #
# Req 1.7: inputs are unchanged after the return path
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("1.7")
def test_inputs_unchanged_after_return():
    """``match`` leaves players/games/config equal to their pre-call values."""
    players = tuple(_player(i) for i in range(1, 6))
    games = (_game(min_players=3, max_players=11),)
    config = _config()

    # Independent snapshots to compare against (frozen dataclasses compare by
    # value), so a mutation anywhere in the pipeline would be observable.
    players_before = tuple(_player(i) for i in range(1, 6))
    games_before = (_game(min_players=3, max_players=11),)
    config_before = _config()

    match = make_match(_assign_first(5))
    result = match(players, games, config)

    assert isinstance(result, MatchResult)
    assert players == players_before
    assert games == games_before
    assert config == config_before


# --------------------------------------------------------------------------- #
# Req 1.7: inputs are unchanged after a raising core
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("1.7")
def test_inputs_unchanged_after_core_raises():
    """When ``core`` raises, ``match`` re-raises and leaves inputs unchanged."""
    players = tuple(_player(i) for i in range(1, 6))
    games = (_game(min_players=3, max_players=11),)
    config = _config()

    players_before = tuple(_player(i) for i in range(1, 6))
    games_before = (_game(min_players=3, max_players=11),)
    config_before = _config()

    sentinel = RuntimeError("core failure")
    match = make_match(_raising_core(sentinel))

    with pytest.raises(RuntimeError) as excinfo:
        match(players, games, config)
    # The original exception propagates (the wrapper only checks inputs, it does
    # not swallow or wrap the error).
    assert excinfo.value is sentinel

    assert players == players_before
    assert games == games_before
    assert config == config_before
