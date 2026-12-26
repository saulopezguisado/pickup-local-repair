"""Stage 6 tests for the dynamic feasibility check over arriving Players (Req 11.7).

The Experiment_Runner scores the final assignment of every dynamic Replication with
``evaluate``. Before V3.A22 it kept only the pairs whose Player was an initial
Player, so a pair held by an arriving Player was never counted. The Simulator now
exposes its arriving Players on ``SimRun``, and the runner scores the final
assignment over them. These tests pin that behaviour.
"""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path

import pytest

from engine import Instance
from evaluation import generator as gen
from evaluation import runner as rn
from evaluation import simulator as sim
from evaluation.simulator import SimParams

ROOT = Path(__file__).resolve().parents[2]
_SEED = 1000
# The baseline arrival rate (D5, D5b): about 50 expected arrivals per run.
_ARRIVAL_RATE = 0.0063


def _baseline_scenario_and_config():
    """The baseline [scenario] and [config] tables, shrunk to a fast size."""
    raw = tomllib.loads((ROOT / "evaluation" / "configs" / "baseline.toml").read_text(encoding="utf-8"))
    scenario = dataclasses.replace(rn._scenario_from(raw["scenario"]), n_players=60, n_games=8)
    config = rn._config_from(raw["config"], _SEED)
    return scenario, config


def _instance(scenario: gen.ScenarioParams, config) -> Instance:
    """The Instance built the same way the runner builds it for a Replication."""
    inst = gen.generate(_SEED, scenario)
    return Instance(players=inst.players, games=inst.games, config=config, metadata=inst.metadata)


class _InjectIneligibleArrival:
    """Wraps the real handler and adds one ineligible pair for the first arriving Player.

    The pair names a Game the arriving Player has no Eligible_Edge to. The Game is
    still ahead of kickoff, has a free seat, and does not overlap a Game the Player
    holds. So the Eligible_Edge check is the only Req 11.14 invariant the pair breaks,
    and that check names the arriving Player.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self.injected: list[tuple[str, str]] = []

    def handle(self, state, ev):
        rec = self._inner.handle(state, ev)
        if self.injected or ev.kind != "arrive_player":
            return rec
        pid = ev.entity_id
        held = {gid for (p, gid) in state.assignment if p == pid}
        overlap = {frozenset(pair) for pair in state.graph.overlap_pairs}
        for game in state.instance.games:
            gid = game.id
            if state.graph.lookup(pid, gid) is not None:
                continue
            if state.kickoff_s(gid) <= ev.time_s:
                continue
            if state.roster_size(gid) >= state.capacity(gid):
                continue
            if any(frozenset((gid, h)) in overlap for h in held):
                continue
            state.assignment.add((pid, gid))
            self.injected.append((pid, gid))
            return dataclasses.replace(rec, added=frozenset(set(rec.added) | {(pid, gid)}))
        return rec


@pytest.mark.criteria("11.7")
def test_sim_run_exposes_every_arriving_player():
    """SimRun lists exactly the arriving Players that the event stream introduced (Req 11.7)."""
    scenario, config = _baseline_scenario_and_config()
    inst = _instance(scenario, config)
    params = SimParams(arrival_rate_per_min=_ARRIVAL_RATE, horizon_min=180.0, cancel_prob=0.0)
    stream = sim.sample_event_stream(inst, params, _SEED)
    arrived = {e.entity_id for e in stream.events if e.kind == "arrive_player"}
    assert arrived, "the baseline stream should contain arrivals"

    run = sim.run(inst, params, _SEED, "B1")

    assert run.failure is None
    assert {p.id for p in run.arriving_players} == arrived


@pytest.mark.criteria("11.7", "11.14")
def test_req_11_14_stops_an_injected_ineligible_arrival(monkeypatch):
    """The Req 11.14 check stops an injected ineligible pair held by an arriving Player.

    The Req 11.14 invariants run after every handler call. The Eligible_Edge check
    therefore fires on the injected pair before the runner scores the final assignment
    for the feasibility count (Req 11.7). The Replication stops with an error that
    names the invariant and the arriving Player, and no violation count is recorded.
    The counting of ineligible pairs is covered on a path without the dynamic
    invariant by tests/stage2/test_evaluator.py::test_ineligible_pair_is_infeasible_with_type_a_count.
    """
    scenario, config = _baseline_scenario_and_config()
    params = SimParams(arrival_rate_per_min=_ARRIVAL_RATE, horizon_min=180.0, cancel_prob=0.0)
    real_resolve = sim._resolve_handler
    wrappers: list[_InjectIneligibleArrival] = []

    def _resolve_with_injection(method_id, cfg):
        wrapper = _InjectIneligibleArrival(real_resolve(method_id, cfg))
        wrappers.append(wrapper)
        return wrapper

    monkeypatch.setattr(sim, "_resolve_handler", _resolve_with_injection)

    repl = rn._run_dynamic_replication(scenario, config, _SEED, "B1", params)

    (wrapper,) = wrappers
    assert wrapper.injected, "no arrival had a Game to take the injected pair; the case is vacuous"
    arriving_pid, _gid = wrapper.injected[0]
    assert arriving_pid.startswith("arr")
    assert repl.error is not None
    assert "invariant 11.14" in repl.error
    assert "Eligible_Edge" in repl.error
    assert f"player {arriving_pid} assigned" in repl.error
