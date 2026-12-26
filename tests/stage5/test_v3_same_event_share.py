"""Stage 5 tests for the same-event share (V3.A7, Req 6.5, 20.2).

``same_event_share`` is the share of lost Games (set C, one unit per Game) whose roster
was restored inside the cancellation event itself, that is, a unit with
``recovered_at_s`` equal to the event time. It lies in [0, 1]. A run with no lost Game
has no share to read, so the metric is undefined (NaN with the flag set), never 0.

Three groups of tests:

* hand cases on a two-Game instance (g with L = 2, h with L = 1), each run through the
  real :func:`evaluation.simulator.run` with its event stream written by hand: a loss
  restored within its own event (Proposed), a loss that is not restored (B1), and a
  mixed pair of losses (Proposed);
* runs with no lost Game, which must read as undefined;
* a property over six seeded simulated runs of each Method.
"""

from __future__ import annotations

import dataclasses
import math
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from engine import Instance
from engine.events import Event
from engine.metrics import dynamic_metrics
from engine.model import Config, Game, Player
from engine.timeutil import to_engine_time
from evaluation import generator as gen
from evaluation import runner as rn
from evaluation import simulator as sim
from evaluation.simulator import SimParams

ROOT = Path(__file__).resolve().parents[2]

_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=timezone.utc)
_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=timezone.utc)
_KICK = to_engine_time(_START, "g", "start")

# Hand cases: the probe-verified stream parameters, with the event stream replaced.
PARAMS = SimParams(arrival_rate_per_min=0.0125, horizon_min=180.0, cancel_prob=0.3)

# Seeded property: the 60-Player baseline shape used by the neighbouring stage5 tests.
SEEDS = range(1000, 1006)
METHODS = ("B1", "B2", "B3", "B4", "Proposed")
SMALL_PARAMS = SimParams(
    arrival_rate_per_min=0.28,
    horizon_min=180.0,
    cancel_prob=0.3,
    cancel_time_dist="uniform",
)


def _at(offset_s: int) -> int:
    """Engine_Time ``offset_s`` seconds after 17:00, one hour before the hand kickoff."""
    return _KICK - 3600 + offset_s


def _config() -> Config:
    return Config(radius_mi=50.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)


def _instance() -> Instance:
    """Four Players, all available 18:00 to 20:00, at one point.

    Game g needs 2 Players and holds 2 (p1, p2), so one cancellation drops it below L.
    Game h needs 1 Player and holds p4. Both kick off at 18:00.
    """
    players = tuple(
        Player(id=f"p{i}", lat=0.0, lon=0.0, avail_start=_START, avail_end=_END)
        for i in range(1, 5)
    )
    games = (
        Game(id="g", lat=0.0, lon=0.0, start=_START, end=_END, min_players=2, max_players=2),
        Game(id="h", lat=0.0, lon=0.0, start=_START, end=_END, min_players=1, max_players=3),
    )
    return Instance(players=players, games=games, config=_config())


def _hand_run(monkeypatch, events, method: str):
    """Run ``method`` on the hand instance with the given event stream, through sim.run."""
    inst = _instance()
    stream = sim.EventStream(
        events=tuple(events),
        arriving_players={},
        origin_s=_KICK - 180 * 60,
        latest_kickoff_s=_KICK,
    )
    monkeypatch.setattr(sim, "sample_event_stream", lambda _inst, _params, _seed: stream)
    run = sim.run(inst, PARAMS, 0, method)
    assert run.failure is None, run.failure
    return inst, run


def _same_event_share(inst, run):
    games = {g.id: g for g in inst.games}
    metrics = dynamic_metrics(
        run.event_log,
        run.kickoff_formed,
        games,
        viability_instants_by_game=run.viability_instants_by_game,
    )
    return metrics["same_event_share"]


# ---------------------------------------------------------------------------
# Hand cases (Req 6.5, 20.2)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("6.5", "20.2")
def test_lost_game_restored_within_its_event_reads_one(monkeypatch):
    """Proposed refills g inside the 17:00 cancellation, so its one lost Game is same-event.

    p1 leaves g, which drops to 1 below L = 2. The donor search restores g at 17:00, and
    the share is 1 of 1 lost Games.
    """
    inst, run = _hand_run(
        monkeypatch,
        [Event(time_s=_at(0), kind="cancel", entity_id="p1")],
        "Proposed",
    )
    assert run.event_log[0].recovered_at_s == _at(0)

    share = _same_event_share(inst, run)

    assert share.undefined is False
    assert 0.0 <= share.value <= 1.0
    assert share.value == pytest.approx(1.0)


@pytest.mark.criteria("6.5", "20.2")
def test_lost_game_not_restored_at_its_event_reads_zero(monkeypatch):
    """B1 does not refill g at 17:00, so the one lost Game is not same-event.

    The share is 0 of 1 lost Games. It is defined and equal to 0.0, not undefined.
    """
    inst, run = _hand_run(
        monkeypatch,
        [Event(time_s=_at(0), kind="cancel", entity_id="p1")],
        "B1",
    )
    assert run.event_log[0].recovered_at_s is None
    assert run.event_log[0].n_before == 2 and run.event_log[0].n_after == 1

    share = _same_event_share(inst, run)

    assert share.undefined is False
    assert 0.0 <= share.value <= 1.0
    assert share.value == pytest.approx(0.0)


@pytest.mark.criteria("6.5", "20.2")
def test_mixed_losses_give_the_hand_count(monkeypatch):
    """Two lost Games, one restored within its event and one not: the share is 1/2.

    p1 leaves g at 17:00 and g is refilled in that event (same-event). p2 then leaves
    g at 17:30 and g falls below L again with no restoration (not same-event). The two
    lost units give 1 same-event unit out of 2, so the share is 0.5.
    """
    inst, run = _hand_run(
        monkeypatch,
        [
            Event(time_s=_at(0), kind="cancel", entity_id="p1"),
            Event(time_s=_at(1800), kind="cancel", entity_id="p2"),
        ],
        "Proposed",
    )
    assert run.event_log[0].recovered_at_s == _at(0)
    assert run.event_log[1].recovered_at_s is None
    assert all(rec.accepted for rec in run.event_log)

    share = _same_event_share(inst, run)

    assert share.undefined is False
    assert 0.0 <= share.value <= 1.0
    assert share.value == pytest.approx(1 / 2)


# ---------------------------------------------------------------------------
# No lost Game: the share is undefined (Req 6.5, 6.11)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("6.5", "20.2")
@pytest.mark.parametrize("method", ["B1", "Proposed"])
@pytest.mark.parametrize(
    "events",
    [
        pytest.param((), id="no-cancellations"),
        pytest.param(
            (Event(time_s=_at(0), kind="cancel", entity_id="nobody"),),
            id="rejected-cancellation",
        ),
    ],
)
def test_no_lost_game_reads_undefined_not_zero(monkeypatch, method, events):
    """With no lost Game the share is undefined: NaN with the flag set, never 0.

    The first case has no cancellation at all. The second names a Player who is not in
    the Instance, so the event is rejected and no Game is lost.
    """
    inst, run = _hand_run(monkeypatch, events, method)
    assert not any(rec.accepted and rec.event.kind == "cancel" for rec in run.event_log)

    share = _same_event_share(inst, run)

    assert share.undefined is True
    assert math.isnan(share.value)


# ---------------------------------------------------------------------------
# Property over seeded simulated runs
# ---------------------------------------------------------------------------
def _scenario():
    raw = tomllib.loads((ROOT / "evaluation" / "configs" / "baseline.toml").read_text(encoding="utf-8"))
    return dataclasses.replace(rn._scenario_from(raw["scenario"]), n_players=60, n_games=8)


@pytest.mark.criteria("6.5", "20.2")
@pytest.mark.parametrize("method", METHODS)
def test_same_event_share_is_undefined_or_in_unit_interval_over_seeds(method):
    """For each Method and seed, same_event_share is undefined or within [0, 1].

    Each run is a real simulator run on a seeded generated instance. The share is read
    from the metric, not recomputed, so the check tests the value the runner reports.
    """
    scenario = _scenario()
    out_of_range = []
    defined = 0
    for seed in SEEDS:
        inst = gen.generate(seed, scenario)
        run = sim.run(inst, SMALL_PARAMS, seed, method)
        assert run.failure is None, run.failure
        share = _same_event_share(inst, run)
        if share.undefined:
            assert math.isnan(share.value), (method, seed)
            continue
        defined += 1
        if not 0.0 <= share.value <= 1.0:
            out_of_range.append((seed, share.value))
    assert out_of_range == [], f"{method}: seeds with share outside [0, 1] (seed, value): {out_of_range}"
    assert defined > 0, f"{method}: no seed had a lost Game, so the range check ran on nothing"
