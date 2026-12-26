"""Stage 3 tests for the v3 baselines under the overlap rule (decision D1).

Fixture: p1 and p2 are co-located and available 18:00-22:00. g1 (18:00-20:00) and g2
(20:00-22:00) do not overlap, since they touch at 20:00. g3 (18:00-20:00) overlaps g1.
Capacities are large enough that no game fills, so the outcome does not depend on
the order in which players are processed.

Expected under the overlap rule: p1 holds g1 and g2, never g3 (it overlaps g1).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine import get_method
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc
_A0 = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_A1 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_B0 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_B1 = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)


def _instance() -> Instance:
    config = Config(radius_mi=50.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)
    players = (
        Player(id="p1", lat=0.0, lon=0.0, avail_start=_A0, avail_end=_B1),
        Player(id="p2", lat=0.0, lon=0.0, avail_start=_A0, avail_end=_B1),
    )
    games = (
        Game(id="g1", lat=0.0, lon=0.0, start=_A0, end=_A1, min_players=1, max_players=5),
        Game(id="g2", lat=0.0, lon=0.0, start=_B0, end=_B1, min_players=1, max_players=5),
        Game(id="g3", lat=0.0, lon=0.0, start=_A0, end=_A1, min_players=1, max_players=5),
    )
    return Instance(players=players, games=games, config=config)


@pytest.mark.criteria("8.5", "8.6")
@pytest.mark.parametrize("method", ["B1", "B2", "B3", "B4"])
def test_baseline_gives_a_player_two_non_overlapping_games_only(method):
    """Each baseline joins p1 to g1 and g2, and never to the overlapping g3 (D1)."""
    inst = _instance()
    result = get_method(method)(inst.players, inst.games, inst.config)
    raw = set(result.raw)
    p1_games = {g for (p, g) in raw if p == "p1"}
    assert p1_games == {"g1", "g2"}, (method, raw)
    # No Player holds two overlapping games (the overlap rule).
    assert result.evaluation.violations.get("overlap", 0) == 0
