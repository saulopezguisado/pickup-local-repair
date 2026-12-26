"""Stage 5 gate V3.7: recovery times are non-negative for every Method (Req 6.6, 20.2).

For each of the eight Methods (B1 to B4, Proposed, Proposed-NER, Proposed-GR,
Proposed-BLR) and six seeded simulated runs, the test checks:

* each Game in ``SimRun.recovery_time_by_game`` has an instant that is non-negative and
  not earlier than the event time of that Game's latest loss;
* each lost Game in C_r that is restored has an instant not earlier than its
  cancellation event. The instant is read the way the metric reads it: the restoration
  within the event, else the first viability record at or after the loss;
* each defined ``recovery_time_mean_min`` is non-negative and equals the mean of those
  restored instants, and each defined ``recovery_later_mean_min`` is non-negative.

Every run goes through the real :func:`evaluation.simulator.run`. Nothing is mocked.
"""

from __future__ import annotations

import dataclasses
import math
import tomllib
from pathlib import Path

import pytest

from engine.events import first_viability_at_or_after, loss_units
from engine.metrics import dynamic_metrics
from evaluation import generator as gen
from evaluation import runner as rn
from evaluation import simulator as sim
from evaluation.simulator import SimParams

ROOT = Path(__file__).resolve().parents[2]

METHODS = (
    "B1",
    "B2",
    "B3",
    "B4",
    "Proposed",
    "Proposed-NER",
    "Proposed-GR",
    "Proposed-BLR",
)
SEEDS = range(1000, 1006)
# The cancellation settings of the neighbouring stage5 tests (test_v3_timing_and_churn).
PARAMS = SimParams(
    arrival_rate_per_min=0.28,
    horizon_min=180.0,
    cancel_prob=0.3,
    cancel_time_dist="uniform",
)


def _scenario():
    raw = tomllib.loads((ROOT / "evaluation" / "configs" / "baseline.toml").read_text(encoding="utf-8"))
    return dataclasses.replace(rn._scenario_from(raw["scenario"]), n_players=60, n_games=8)


def _lost_units(event_log, games):
    """Set C as ``(event index, LossUnit)``: a Game dropped from n_before >= L to n_after < L."""
    out = []
    for idx, rec in enumerate(event_log):
        if not (rec.accepted and rec.event.kind == "cancel"):
            continue
        for unit in loss_units(rec):
            if unit.affected_game is None or unit.n_before is None or unit.n_after is None:
                continue
            lo = games[unit.affected_game].min_players
            if unit.n_before >= lo and unit.n_after < lo:
                out.append((idx, unit))
    return out


def _check_run(inst, run, method, seed, problems) -> int:
    """Append each non-negativity violation of one run to ``problems``.

    Returns the number of restored C_r units that were checked, so the caller can
    confirm the test read real recovery instants.
    """
    games = {g.id: g for g in inst.games}
    losses = _lost_units(run.event_log, games)

    # Latest loss per Game, as the Simulator defines it (SimRun.recovery_time_by_game).
    latest_loss: dict[str, int] = {}
    for idx, unit in losses:
        latest_loss[unit.affected_game] = idx
    for gid, instant in run.recovery_time_by_game.items():
        if gid not in latest_loss:
            problems.append((method, seed, "by_game: no loss", gid, instant))
            continue
        t_loss = run.event_log[latest_loss[gid]].event.time_s
        if instant < 0 or instant < t_loss:
            problems.append((method, seed, "by_game", gid, instant, t_loss))

    # Restored C_r units and their minutes, read as the metric reads them.
    deltas_min = []
    for idx, unit in losses:
        gid = unit.affected_game
        if not run.kickoff_formed.get(gid, False):
            continue
        if unit.recovered_at_s is not None:
            instant = unit.recovered_at_s
        else:
            instant = first_viability_at_or_after(run.viability_instants_by_game.get(gid, ()), idx)
        if instant is None:
            continue
        if instant < unit.event_time_s:
            problems.append((method, seed, "unit", gid, instant, unit.event_time_s))
        deltas_min.append((instant - unit.event_time_s) / 60.0)

    metrics = dynamic_metrics(
        run.event_log,
        run.kickoff_formed,
        games,
        viability_instants_by_game=run.viability_instants_by_game,
    )
    mean = metrics["recovery_time_mean_min"]
    if deltas_min:
        if mean.undefined:
            problems.append((method, seed, "mean undefined with restored units"))
        else:
            if mean.value < 0:
                problems.append((method, seed, "mean negative", mean.value))
            expected = sum(deltas_min) / len(deltas_min)
            if not math.isclose(mean.value, expected, abs_tol=1e-9):
                problems.append((method, seed, "mean differs from units", mean.value, expected))
    elif not mean.undefined:
        problems.append((method, seed, "mean defined with no restored unit", mean.value))

    later = metrics["recovery_later_mean_min"]
    if not later.undefined and later.value < 0:
        problems.append((method, seed, "later mean negative", later.value))

    return len(deltas_min)


@pytest.mark.criteria("6.6", "20.2")
@pytest.mark.parametrize("method", METHODS)
def test_recovery_times_are_non_negative_for_every_method(method):
    """Every recovery time, instant and mean for one Method is non-negative (V3.7 gate).

    The test also requires at least one restored unit over the six seeds, so the check
    cannot pass on runs that never recover a Game.
    """
    scenario = _scenario()
    problems: list = []
    checked = 0
    for seed in SEEDS:
        inst = gen.generate(seed, scenario)
        run = sim.run(inst, PARAMS, seed, method)
        assert run.failure is None, run.failure
        checked += _check_run(inst, run, method, seed, problems)
    assert problems == [], f"{method}: non-negativity violations: {problems}"
    assert checked > 0, f"{method}: no restored C_r unit over seeds {SEEDS.start} to {SEEDS.stop - 1}"
