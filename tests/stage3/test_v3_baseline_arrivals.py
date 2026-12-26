"""Stage 3 test: a baseline arrival joins every open, non-overlapping game (v3, Req 8.10).

p1 arrives before kickoff. g1 (18:00-20:00) and g2 (20:00-22:00) are open and do not
overlap, so p1 joins both. g3 (18:00-20:00) overlaps g1, which p1 now holds, so p1
does not join it.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine.eligibility import build_graph
from engine.events import Event
from engine.methods.dynamic_base import DynamicState, make_baseline_handler
from engine.model import Config, Game, Instance, Player
from engine.timeutil import to_engine_time

UTC = timezone.utc
_A0 = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_A1 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_B0 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_B1 = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)


@pytest.mark.criteria("8.10")
@pytest.mark.parametrize("rule", ["B1", "B2", "B3", "B4"])
def test_arrival_joins_every_open_non_overlapping_game(rule):
    config = Config(radius_mi=50.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)
    p1 = Player(id="p1", lat=0.0, lon=0.0, avail_start=_A0, avail_end=_B1)
    games = (
        Game(id="g1", lat=0.0, lon=0.0, start=_A0, end=_A1, min_players=1, max_players=5),
        Game(id="g2", lat=0.0, lon=0.0, start=_B0, end=_B1, min_players=1, max_players=5),
        Game(id="g3", lat=0.0, lon=0.0, start=_A0, end=_A1, min_players=1, max_players=5),
    )
    inst = Instance(players=(p1,), games=games, config=config)
    state = DynamicState(instance=inst, graph=build_graph(inst), assignment=set())
    before = to_engine_time(_A0, "t", "start") - 3600

    rec = make_baseline_handler(rule).handle(
        state, Event(time_s=before, kind="arrive_player", entity_id="p1")
    )

    assert rec.accepted is True
    assert {g for (p, g) in state.assignment if p == "p1"} == {"g1", "g2"}, rule
