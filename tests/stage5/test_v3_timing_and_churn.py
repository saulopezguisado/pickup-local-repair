"""Stage 5 tests for the v3 timing, displacement, and baseline-cancellation rules.

Covers Req 6.8 (churn as displacement), 8.10 (baseline cancellation removes only
future Games), 11.6 (same-event recovery flag), 12.5 (determinism excluding
wall-clock), and 20.2 and 20.3 (timing measures and Recruits).
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

import pytest

from engine.eligibility import build_graph
from engine.events import Event, displacement_counts, loss_units
from engine.methods.dynamic_base import DynamicState, make_baseline_handler
from engine.model import Config, Game, Instance, Player
from engine.timeutil import to_engine_time
from evaluation import generator as gen
from evaluation.simulator import SimParams, run

UTC = timezone.utc
_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_T_BEFORE = to_engine_time(_START, "t", "start") - 3600


def _config() -> Config:
    return Config(radius_mi=50.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)


@pytest.mark.criteria("6.8", "20.3")
def test_displacement_counts_separate_churn_moves_and_recruits():
    """Players who moved or were removed are churn; new players are recruits (D3).

    Before: a and b hold g1. After: a holds g2, b has left, c joins g1.
    a moved (churn and reassignment), b was removed (churn only), c was
    unassigned before (recruit, not churn).
    """
    before = {("a", "g1"), ("b", "g1")}
    after = {("a", "g2"), ("c", "g1")}
    assert displacement_counts(before, after, None) == (2, 1, 1)


@pytest.mark.criteria("6.8")
def test_displacement_excludes_the_cancelling_player():
    """The cancelling Player is excluded from churn (Glossary, Req 6.8)."""
    before = {("a", "g1"), ("b", "g1")}
    after = {("b", "g1")}
    assert displacement_counts(before, after, "a") == (0, 0, 0)


def _players_and_games():
    p1 = Player(id="p1", lat=0.0, lon=0.0, avail_start=_START, avail_end=_END)
    p2 = Player(id="p2", lat=0.0, lon=0.0, avail_start=_START, avail_end=_END)
    g_past = Game(
        id="g_past", lat=0.0, lon=0.0,
        start=datetime(2024, 6, 1, 16, 0, 0, tzinfo=UTC),
        end=datetime(2024, 6, 1, 17, 30, 0, tzinfo=UTC),
        min_players=1, max_players=3,
    )
    g_future = Game(
        id="g_future", lat=0.0, lon=0.0, start=_START, end=_END,
        min_players=1, max_players=3,
    )
    return [p1, p2], [g_past, g_future]


@pytest.mark.criteria("8.10", "12.3")
def test_baseline_cancellation_never_changes_a_kicked_off_game():
    """A baseline removes the Player only from Games still ahead of kickoff (v3).

    p1 holds g_past (kicked off at 16:00 before the event) and g_future (18:00).
    The cancellation at 17:00 must remove p1 from g_future only, and must leave
    the kicked-off g_past roster unchanged.
    """
    players, games = _players_and_games()
    inst = Instance(
        players=tuple(players),
        games=tuple(games),
        config=_config(),
        explicit_edges=frozenset({("p1", "g_past"), ("p1", "g_future")}),
    )
    state = DynamicState(
        instance=inst,
        graph=build_graph(inst),
        assignment={("p1", "g_past"), ("p1", "g_future")},
    )
    handler = make_baseline_handler("B1")

    rec = handler.handle(state, Event(time_s=_T_BEFORE, kind="cancel", entity_id="p1"))

    assert rec.accepted is True
    assert rec.removed == frozenset({("p1", "g_future")})
    assert ("p1", "g_past") in state.assignment


@pytest.mark.criteria("11.6", "20.2")
def test_recovery_instants_follow_their_latest_loss():
    """A recovery instant recorded by the Simulator never precedes its loss (C3 fix).

    The v2 baselines reported negative recovery times: a recovery instant recorded
    for an earlier loss was reused for a later loss of the same Game. A new loss
    now clears the old instant, so each recorded instant is at or after the most
    recent loss of that Game.
    """
    from evaluation import runner as rn
    import tomllib

    from pathlib import Path

    with open(
        Path(__file__).resolve().parents[2] / "evaluation" / "configs" / "baseline.toml",
        "rb",
    ) as fh:
        cfg = tomllib.load(fh)
    scenario = dataclasses.replace(rn._scenario_from(cfg["scenario"]), n_players=60, n_games=8)
    for seed in (1000, 1001, 1002):
        inst = gen.generate(seed, scenario)
        params = SimParams(
            arrival_rate_per_min=0.28, horizon_min=180.0, cancel_prob=0.3,
            cancel_time_dist="uniform",
        )
        for method in ("B1", "B2", "B3", "B4", "Proposed"):
            result = run(inst, params, seed, method)
            assert result.failure is None, result.failure
            last_loss: dict[str, int] = {}
            for rec in result.event_log:
                if rec.accepted and rec.event.kind == "cancel":
                    for unit in loss_units(rec):
                        if unit.affected_game is not None and unit.n_after is not None:
                            if unit.n_after < (inst_lower := {g.id: g.min_players for g in inst.games}).get(unit.affected_game, 0):
                                last_loss[unit.affected_game] = rec.event.time_s
            for gid, instant in result.recovery_time_by_game.items():
                if gid in last_loss:
                    assert instant >= last_loss[gid], (method, seed, gid, instant, last_loss[gid])
