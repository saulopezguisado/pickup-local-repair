"""Stage 5 tests for the two Requirement 11.14 checks missing from the invariant function.

Requirement 11.14 lists six invariants that the Engine checks after every handler call.
:func:`~engine.methods.dynamic_base.check_dynamic_invariants` checked four of them. The
two added here are:

- every assigned pair is an Eligible_Edge of the Eligibility_Graph;
- every pair removed by the event (minus any pair the same event also added) is absent
  from the assignment afterward.

The tests use hand-built states, so each check's failure and pass cases are fixed.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from engine.eligibility import build_graph
from engine.methods.dynamic_base import DynamicState, check_dynamic_invariants
from engine.model import Config, Game, Instance, Player
from engine.timeutil import to_engine_time

_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=timezone.utc)
_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=timezone.utc)
# An event time one hour before kickoff, so every Game has s_j > t.
_T = to_engine_time(_START, "g", "start") - 3600


def _config() -> Config:
    return Config(radius_mi=50.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)


def _player(pid: str) -> Player:
    return Player(id=pid, lat=0.0, lon=0.0, avail_start=_START, avail_end=_END)


def _game(gid: str, min_players: int, max_players: int) -> Game:
    return Game(
        id=gid, lat=0.0, lon=0.0, start=_START, end=_END,
        min_players=min_players, max_players=max_players,
    )


def _state(players, games, edges, assignment) -> DynamicState:
    """A DynamicState whose Eligibility_Graph is exactly ``edges`` (explicit, c = 0).

    Every Player has arrival 0, so the arrival check never fires in these tests.
    """
    inst = Instance(
        players=tuple(players),
        games=tuple(games),
        config=_config(),
        explicit_edges=frozenset(edges),
    )
    return DynamicState(instance=inst, graph=build_graph(inst), assignment=set(assignment))


@pytest.mark.criteria("11.14")
def test_eligible_edge_check_rejects_an_assigned_pair_outside_the_graph():
    """A pair in the assignment with no Eligible_Edge fails invariant 11.14, naming p2."""
    g = _game("g", 1, 3)
    # Only (p1, g) is an Eligible_Edge, but the assignment also holds (p2, g).
    state = _state(
        [_player("p1"), _player("p2")], [g],
        edges={("p1", "g")},
        assignment={("p1", "g"), ("p2", "g")},
    )

    with pytest.raises(ValueError, match=r"invariant 11.14.*p2.*Eligible_Edge"):
        check_dynamic_invariants(state, _T, frozenset())


@pytest.mark.criteria("11.14")
def test_removed_pair_check_rejects_a_removed_pair_still_assigned():
    """A pair the event removed that is still in the assignment fails invariant 11.14."""
    g = _game("g", 1, 3)
    state = _state(
        [_player("p1")], [g],
        edges={("p1", "g")},
        assignment={("p1", "g")},
    )

    with pytest.raises(ValueError, match=r"invariant 11.14.*p1.*removed"):
        check_dynamic_invariants(state, _T, frozenset(), removed={("p1", "g")})


@pytest.mark.criteria("11.14")
def test_valid_state_passes_both_new_checks():
    """A valid state passes, including a pair removed and re-added by the same event.

    Every assigned pair is an Eligible_Edge, and p2 holds g and h, which touch at an
    endpoint and do not overlap. The event removes (p2, h) and re-adds it (not a
    violation), and removes (p3, g), which is absent afterward.
    """
    g = _game("g", 1, 3)
    # h starts when g ends, so the two Games touch at an endpoint and do not overlap.
    h = Game(
        id="h", lat=0.0, lon=0.0, start=_END, end=_END + timedelta(hours=1),
        min_players=1, max_players=3,
    )
    state = _state(
        [_player("p1"), _player("p2"), _player("p3")], [g, h],
        edges={("p1", "g"), ("p2", "g"), ("p2", "h"), ("p3", "g")},
        assignment={("p1", "g"), ("p2", "g"), ("p2", "h")},
    )

    check_dynamic_invariants(
        state,
        _T,
        frozenset({("p2", "h")}),
        removed={("p2", "h"), ("p3", "g")},
    )
