"""Stage 5 tests for the E3K near-kickoff config (V3.A9, Req 12.3, 20.4).

The config ``evaluation/configs/e3k_near_kickoff.toml`` sets ``cancel_time_dist =
"near_kickoff"``. Each cancellation it produces must fall in the 60 minutes before
kickoff. The window the simulator uses for a Player is ``[max(arrival, K - 60 min), K)``,
where ``K`` is the earliest eligible kickoff after the Player's arrival. A Player with
no such kickoff keeps the uniform window, so those cancellations are not checked here.
"""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path

import pytest

from engine.eligibility import build_graph
from engine.model import Config
from engine.timeutil import to_engine_time
from evaluation import generator as gen
from evaluation import runner as rn
from evaluation.simulator import SimParams, sample_event_stream

_REPO = Path(__file__).resolve().parents[2]
_E3K = _REPO / "evaluation" / "configs" / "e3k_near_kickoff.toml"
_BASE = _REPO / "evaluation" / "configs" / "baseline.toml"
_SEEDS = (1000, 1001, 1002)


def _instance(seed: int):
    """A small seeded baseline-shaped instance (60 Players, 8 Games)."""
    cfg = tomllib.loads(_BASE.read_text(encoding="utf-8"))
    scenario = dataclasses.replace(
        rn._scenario_from(cfg["scenario"]), n_players=60, n_games=8
    )
    inst = gen.generate(seed, scenario)
    config = Config(radius_mi=10.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)
    return dataclasses.replace(inst, config=config)


def _check_cancellations_in_hour_before_kickoff(inst, stream) -> int:
    """Assert each checked cancellation lies in the near-kickoff window; return the count.

    The eligible kickoffs come from the Engine's Eligible_Edge set, as in the simulator.
    An initial Player's arrival is the run origin, which is before every kickoff, so all
    of that Player's kickoffs are ahead of them. An arriving Player keeps only the
    kickoffs after their arrival time.
    """
    kick = {g.id: to_engine_time(g.start, g.id, "start") for g in inst.games}
    graph = build_graph(inst)
    eligible: dict[str, list[int]] = {}
    for e in range(int(graph.pi.size)):
        pid = graph.player_ids[int(graph.pi[e])]
        gid = graph.game_ids[int(graph.gj[e])]
        eligible.setdefault(pid, []).append(kick[gid])

    arrival_of = {pid: ap.arrival_s for pid, ap in stream.arriving_players.items()}
    checked = 0
    for ev in stream.events:
        if ev.kind != "cancel":
            continue
        pid, t = ev.entity_id, ev.time_s
        arrival = arrival_of.get(pid)  # None for an initial Player
        ahead = [k for k in eligible.get(pid, ()) if arrival is None or k > arrival]
        if not ahead:
            continue  # uniform fallback window: not a near-kickoff cancellation
        k_i = min(ahead)
        lo = k_i - 3600 if arrival is None else max(arrival, k_i - 3600)
        assert lo <= t < k_i, (pid, t, lo, k_i)
        checked += 1
    return checked


@pytest.mark.criteria("12.3", "20.4")
def test_e3k_cancellation_times_fall_within_the_hour_before_kickoff():
    """Every E3K cancellation lies in the 60 minutes before the Player's kickoff."""
    spec = tomllib.loads(_E3K.read_text(encoding="utf-8"))
    sim = spec["sim"]
    assert sim["cancel_time_dist"] == "near_kickoff"

    total = 0
    for seed in _SEEDS:
        inst = _instance(seed)
        for p in spec["sweep"]["values"]:
            params = SimParams(**{**sim, "cancel_prob": float(p)})
            stream = sample_event_stream(inst, params, seed)
            total += _check_cancellations_in_hour_before_kickoff(inst, stream)
    assert total > 0, "the E3K sweep must produce at least one checked cancellation"


@pytest.mark.criteria("12.3")
def test_e3k_config_matches_the_e3_grid_and_timing():
    """E3K uses the E3 grid, arrival rate, horizon and 30 seeds, with near_kickoff timing."""
    e3k = tomllib.loads(_E3K.read_text(encoding="utf-8"))
    e3 = tomllib.loads(
        (_REPO / "evaluation" / "configs" / "e3_cancellation.toml").read_text(encoding="utf-8")
    )
    assert e3k["id"] == "E3K"
    assert e3k["sweep"]["values"] == [0.0, 0.01, 0.05, 0.10, 0.20, 0.30]
    assert e3k["sweep"]["values"] == e3["sweep"]["values"]
    assert e3k["run"]["n_seeds"] == 30
    assert e3k["sim"]["arrival_rate_per_min"] == e3["sim"]["arrival_rate_per_min"]
    assert e3k["sim"]["horizon_min"] == e3["sim"]["horizon_min"]
    assert e3k["sim"]["cancel_time_dist"] == "near_kickoff"
