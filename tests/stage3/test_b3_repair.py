"""Tests for the B3 repair step (V3.11, B3-repair).

* A hand instance where greedy B3 leaves one Game unformed and the repair forms it by moving
  surplus Players, with the overlap rule respected.
* Property over generated baseline instances: the repair never loses a formed Game, its result is
  feasible (no Constraint_Violations), and it is deterministic.
"""

from __future__ import annotations

import dataclasses
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from engine.methods.b3_flow import match as greedy_match
from engine.methods.b3_repair import match as repair_match
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc
WIN_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
WIN_END = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)
ROOT = Path(__file__).resolve().parents[2]


def _config() -> Config:
    return Config(radius_mi=100.0, tau=0.5, alpha=1.0, beta=0.0, gamma=0.0, seed=0)


def _player(pid: str, lon: float = 0.0) -> Player:
    return Player(id=pid, lat=0.0, lon=lon, avail_start=WIN_START, avail_end=WIN_END)


def _game(gid: str, lon: float, lo: int, hi: int) -> Game:
    return Game(
        id=gid, lat=0.0, lon=lon, start=WIN_START, end=WIN_END, min_players=lo, max_players=hi
    )


def test_repair_forms_a_game_that_greedy_leaves_unformed():
    players = (_player("p1"), _player("p2"), _player("p3"))
    # gA and gB share one window, so a Player cannot hold both (overlap rule).
    games = (_game("gA", lon=0.0, lo=1, hi=5), _game("gB", lon=0.05, lo=2, hi=2))
    inst = Instance(players=players, games=games, config=_config(), metadata={})

    greedy = greedy_match(inst.players, inst.games, inst.config)
    repaired = repair_match(inst.players, inst.games, inst.config)

    assert greedy.evaluation.static_obj[0] == 1, "greedy forms only gA"
    assert repaired.evaluation.static_obj[0] == 2, "repair forms gB with two surplus Players"
    held = {}
    for pid, gid in repaired.raw:
        held.setdefault(gid, set()).add(pid)
    assert held["gB"] == {"p1", "p2"}
    assert held["gA"] == {"p3"}
    assert sum(repaired.evaluation.violations.values()) == 0


def _instance_from_seed(seed: int) -> Instance:
    from evaluation import generator as gen
    from evaluation.runner import _config_from, _scenario_from

    cfg = tomllib.loads((ROOT / "evaluation" / "configs" / "baseline.toml").read_text(encoding="utf-8"))
    # Baseline size (500 players, 10 games): at smaller sizes no Game forms, so the repair is inert.
    scenario = _scenario_from(cfg["scenario"])
    inst = gen.generate(seed, scenario)
    return Instance(
        players=inst.players,
        games=inst.games,
        config=_config_from(cfg["config"], seed),
        metadata=inst.metadata,
    )


def test_repair_forms_extra_games_on_baseline_instances():
    """The repair is active at baseline size: some seeds gain formed Games."""
    gains = []
    for seed in range(1000, 1030):
        inst = _instance_from_seed(seed)
        greedy = greedy_match(inst.players, inst.games, inst.config)
        repaired = repair_match(inst.players, inst.games, inst.config)
        gains.append(repaired.evaluation.static_obj[0] - greedy.evaluation.static_obj[0])
    assert min(gains) >= 0
    assert sum(1 for g in gains if g > 0) > 0


@pytest.mark.parametrize("seed", range(1000, 1010))
def test_repair_keeps_formed_games_feasible_and_deterministic(seed):
    inst = _instance_from_seed(seed)
    greedy = greedy_match(inst.players, inst.games, inst.config)
    repaired = repair_match(inst.players, inst.games, inst.config)
    again = repair_match(inst.players, inst.games, inst.config)

    assert repaired.evaluation.static_obj[0] >= greedy.evaluation.static_obj[0]
    assert sum(repaired.evaluation.violations.values()) == 0
    assert sorted(repaired.raw) == sorted(again.raw), "the repair must be deterministic"
