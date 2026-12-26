"""Stage 5 tests for the v3 cancellation-timing models (Req 12.3, 12.11).

Decision (v3): both settings use the Engine's Eligible_Edge set, that is, the Games a
Player could actually join under the experiment Config.

* ``near_kickoff``: a cancellation falls in the 60 minutes before the earliest kickoff
  of an eligible Game that is still ahead of the Player's arrival. A Player with no
  such Game keeps the uniform window, so the set of cancelling Players does not change.
* Correlated shocks (rho): a shocked Game's eligible Players who arrived before its
  kickoff cancel with probability 0.5, within the 60 minutes before that kickoff. A
  shock never delays a Player's own cancellation.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import tomllib

import pytest

from engine.eligibility import build_graph
from engine.model import Config
from engine.timeutil import to_engine_time
from evaluation import generator as gen
from evaluation import runner as rn
from evaluation.simulator import SimParams, sample_event_stream

_BASE = str(Path(__file__).resolve().parents[2] / "evaluation" / "configs" / "baseline.toml")


def _instance(seed: int = 1000, radius_mi: float = 10.0):
    """A baseline-shaped instance with an explicit experiment Config (radius, tau)."""
    with open(_BASE, "rb") as fh:
        cfg = tomllib.load(fh)
    scenario = dataclasses.replace(
        rn._scenario_from(cfg["scenario"]), n_players=60, n_games=8
    )
    inst = gen.generate(seed, scenario)
    config = Config(
        radius_mi=radius_mi, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0
    )
    return dataclasses.replace(inst, config=config)


def _eligible_kickoffs(inst) -> dict[str, list[int]]:
    """Kickoffs of the Games each initial Player has an Eligible_Edge to."""
    graph = build_graph(inst)
    kick = {g.id: to_engine_time(g.start, g.id, "start") for g in inst.games}
    out: dict[str, list[int]] = {}
    for e in range(int(graph.pi.size)):
        pid = graph.player_ids[int(graph.pi[e])]
        gid = graph.game_ids[int(graph.gj[e])]
        out.setdefault(pid, []).append(kick[gid])
    return out


def _kickoffs(inst) -> list[int]:
    return [to_engine_time(g.start, g.id, "start") for g in inst.games]


def _cancels(stream) -> dict[str, int]:
    return {ev.entity_id: ev.time_s for ev in stream.events if ev.kind == "cancel"}


@pytest.mark.criteria("12.3")
def test_near_kickoff_window_is_the_hour_before_the_earliest_eligible_kickoff():
    """Each initial Player's cancellation lies before their earliest eligible Game."""
    inst = _instance()
    params = SimParams(
        arrival_rate_per_min=0.28,
        horizon_min=180.0,
        cancel_prob=1.0,
        cancel_time_dist="near_kickoff",
    )
    stream = sample_event_stream(inst, params, 1000)
    eligible = _eligible_kickoffs(inst)
    checked = 0
    for pid, t in _cancels(stream).items():
        if pid not in eligible:
            continue
        k_min = min(eligible[pid])
        assert k_min - 3600 <= t < k_min, (pid, t, k_min)
        checked += 1
    assert checked > 0, "the test must exercise at least one eligible Player"


@pytest.mark.criteria("12.3")
def test_near_kickoff_changes_timing_not_which_players_cancel():
    """The same seed gives the same cancelling Players under both timing settings."""
    inst = _instance()
    base = dict(arrival_rate_per_min=0.28, horizon_min=180.0, cancel_prob=0.5)
    uniform = sample_event_stream(inst, SimParams(**base, cancel_time_dist="uniform"), 1000)
    near = sample_event_stream(inst, SimParams(**base, cancel_time_dist="near_kickoff"), 1000)
    assert set(_cancels(uniform)) == set(_cancels(near))


@pytest.mark.criteria("12.3")
def test_no_eligible_games_falls_back_to_the_uniform_stream():
    """With a radius so small that no Player is eligible, near_kickoff is uniform."""
    inst = _instance(radius_mi=0.0001)
    base = dict(arrival_rate_per_min=0.28, horizon_min=180.0, cancel_prob=0.5)
    uniform = sample_event_stream(inst, SimParams(**base, cancel_time_dist="uniform"), 1000)
    near = sample_event_stream(inst, SimParams(**base, cancel_time_dist="near_kickoff"), 1000)
    assert near.events == uniform.events


@pytest.mark.criteria("12.11")
def test_correlation_rho_zero_leaves_the_stream_unchanged():
    """rho = 0 is the default: the stream equals the uncorrelated stream."""
    inst = _instance()
    base = SimParams(arrival_rate_per_min=0.28, horizon_min=180.0, cancel_prob=0.3)
    zero = dataclasses.replace(base, correlation_rho=0.0)
    assert sample_event_stream(inst, base, 1000).events == (
        sample_event_stream(inst, zero, 1000).events
    )


@pytest.mark.criteria("12.11")
def test_correlated_shocks_only_add_or_move_cancellations_earlier():
    """With rho > 0 every uncorrelated cancellation is kept, no later than before."""
    inst = _instance()
    base = SimParams(arrival_rate_per_min=0.28, horizon_min=180.0, cancel_prob=0.2)
    correlated = dataclasses.replace(base, correlation_rho=0.5)
    before = _cancels(sample_event_stream(inst, base, 1000))
    after = _cancels(sample_event_stream(inst, correlated, 1000))
    assert set(before) <= set(after)
    for pid, t in before.items():
        assert after[pid] <= t, (pid, t, after[pid])
    assert len(after) >= len(before)


@pytest.mark.criteria("12.11")
def test_full_shock_cancels_only_eligible_players_before_an_eligible_kickoff():
    """With p = 0 and rho = 1, each shock cancellation is an eligible Player's.

    Every cancelling initial Player must have an eligible Game, and the cancellation
    must fall in the hour before one of that Player's eligible kickoffs.
    """
    inst = _instance()
    params = SimParams(
        arrival_rate_per_min=0.28,
        horizon_min=180.0,
        cancel_prob=0.0,
        correlation_rho=1.0,
    )
    stream = sample_event_stream(inst, params, 1000)
    eligible = _eligible_kickoffs(inst)
    cancels = _cancels(stream)
    assert cancels, "rho = 1 must produce shock cancellations"
    initial = {pl.id for pl in inst.players}
    for pid, t in cancels.items():
        if pid not in initial:
            continue
        assert pid in eligible, f"{pid} cancelled without any eligible Game"
        assert any(k - 3600 <= t < k for k in eligible[pid]), (pid, t)
