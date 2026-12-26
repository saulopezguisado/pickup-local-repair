"""Stage 5 tests for the V3.A28 arrival guard (Req 11.3, 11.5, 11.14).

Proposed_Dynamic must add a Player to a Game only at or after that Player's arrival
event. Before V3.A28, ``_candidates`` and ``_fill_scope`` read every Player in the
augmented graph, so a Player who had not arrived could be assigned early. On seeds
1000 to 1099 at the verification settings this added 1006 (Player, Game) pairs.

The fix gives :class:`~engine.methods.dynamic_base.DynamicState` each Player's arrival
time (the Simulator sets it), skips later Players in the candidate and fill loops, and
adds an arrival check to :func:`~engine.methods.dynamic_base.check_dynamic_invariants`.

The baselines B1 to B4 add only at their own arrival events, so their output must not
change. The baseline test pins a SHA-256 digest of each run's event log, final assignment,
and formation data, recorded on the committed code before the V3.A28 change.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from engine.eligibility import build_graph
from engine.events import Event
from engine.methods.dynamic_base import DynamicState, check_dynamic_invariants
from engine.methods.proposed_dynamic import ProposedDynamicHandler, make_proposed_handler
from engine.model import Config, Game, Instance, Player
from engine.timeutil import to_engine_time
from evaluation import generator as gen
from evaluation import runner as rn
from evaluation import simulator as sim

ROOT = Path(__file__).resolve().parents[2]

# Verification settings (tasks.md, V3.A3 verification block): 100 Players and 10 Games
# from baseline.toml, lambda = 0.0125 per minute, p = 0.3, H = 180 minutes, uniform
# cancellation times. baseline.toml has no [sim] table, so these also serve as the
# SimParams for the baseline config.
PARAMS = sim.SimParams(arrival_rate_per_min=0.0125, horizon_min=180.0, cancel_prob=0.3)

# SHA-256 digests of the baseline runs (B1 to B4) on the verification settings, recorded
# on the committed code before the V3.A28 change (see ``_run_digest``).
_BASELINE_DIGESTS: dict[tuple[str, int], str] = {
    ("B1", 1000): "562657614b211af129088c286e3245c97e482552a802133ed3cc6f88b3a9c859",
    ("B1", 1001): "b49bf3d4f747caae546e6a2351289bd52ee7a6f36a48fa686de8937a58cffe43",
    ("B1", 1002): "53f4dde8e4005591954b41a0bb6e4dd5121a6125342a53cdf736450da39c862d",
    ("B2", 1000): "5f05baf408c5e8c82afac9608da362f03d146f6a8b9b61e61548aeba781c2c77",
    ("B2", 1001): "296f4b3cd71c45ef6e0f5d57924d4b6cec231c986f03620fbe6d87be9c21459a",
    ("B2", 1002): "0b32411e3cc478b7cac5e17b13e2c4780ab4f4be282608ffb6e35805cc052081",
    ("B3", 1000): "562657614b211af129088c286e3245c97e482552a802133ed3cc6f88b3a9c859",
    ("B3", 1001): "b49bf3d4f747caae546e6a2351289bd52ee7a6f36a48fa686de8937a58cffe43",
    ("B3", 1002): "a6baad7cae157f9f32f4e712fd6f8a8d903fcbea3de15d839c49a95b3ccfcbb0",
    ("B4", 1000): "fc52811fbdef7f57695ca6ca558ed0a13d7c2f20348cbf9531a64e02b5ee8647",
    ("B4", 1001): "296f4b3cd71c45ef6e0f5d57924d4b6cec231c986f03620fbe6d87be9c21459a",
    ("B4", 1002): "a6baad7cae157f9f32f4e712fd6f8a8d903fcbea3de15d839c49a95b3ccfcbb0",
}

_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=timezone.utc)
_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=timezone.utc)
# An event time one hour before kickoff, so every Game still has s_j > t.
_T0 = to_engine_time(_START, "g", "start") - 3600


# ---------------------------------------------------------------------------
# Simulator-level helpers
# ---------------------------------------------------------------------------
def _baseline_toml() -> dict:
    """The parsed evaluation/configs/baseline.toml."""
    path = ROOT / "evaluation" / "configs" / "baseline.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _replication_instance(raw: dict, scenario, seed: int) -> Instance:
    """The Instance the runner builds for one Replication (the same for every Method)."""
    inst = gen.generate(seed, scenario)
    config = rn._config_from(raw["config"], seed)
    return Instance(players=inst.players, games=inst.games, config=config, metadata=inst.metadata)


def _verification_instance(seed: int) -> Instance:
    """The verification-settings Instance: baseline.toml with 100 Players and 10 Games."""
    raw = _baseline_toml()
    scenario = dataclasses.replace(rn._scenario_from(raw["scenario"]), n_players=100, n_games=10)
    return _replication_instance(raw, scenario, seed)


def _pre_arrival_adds(exp: Instance, seed: int, method: str):
    """Run ``method`` and list every added pair whose Player arrives after the event.

    The arrival time of an initial Player is 0. The arrival time of an arriving Player
    is its ``arrival_s`` from the event stream, sampled again here, so the check does
    not read any field the fix adds to the handler state. Returns the SimRun and the
    rows ``(seed, event_time_s, player_id, game_id, arrival_s)``.
    """
    stream = sim.sample_event_stream(exp, PARAMS, seed)
    arrival = {pl.id: 0 for pl in exp.players}
    arrival.update({pid: ap.arrival_s for pid, ap in stream.arriving_players.items()})
    run = sim.run(exp, PARAMS, seed, method)
    rows = []
    for rec in run.event_log:
        for pid, gid in sorted(rec.added):
            if arrival[pid] > rec.event.time_s:
                rows.append((seed, rec.event.time_s, pid, gid, arrival[pid]))
    return run, rows


def _run_digest(run) -> str:
    """SHA-256 over the deterministic parts of one Replication (wall-clock time excluded)."""
    records = [
        [
            r.event.time_s, r.event.kind, r.event.entity_id, r.accepted, r.reason,
            sorted(map(list, r.added)), sorted(map(list, r.removed)),
            r.affected_game, r.n_before, r.n_after, r.n_end,
            r.churn, r.reassignments, r.recruits, r.recovered_at_s,
            [list(unit) for unit in r.per_game],
        ]
        for r in run.event_log
    ]
    payload = {
        "failure": None if run.failure is None else run.failure.error,
        "events": records,
        "final_assignment": sorted(map(list, run.final_assignment)),
        "kickoff_formed": sorted(run.kickoff_formed.items()),
        "recovery_time_by_game": sorted(run.recovery_time_by_game.items()),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Proposed: no pair before arrival on the simulator streams (Req 11.3, 11.5, 11.14)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.5", "11.14")
def test_proposed_adds_no_pair_before_the_player_arrives_on_seeds_1000_to_1099():
    """No Proposed pair names a Player who arrives after the event (verification settings).

    Before V3.A28 this count was 1006 pairs on these seeds (tasks.md, V3.A3 verification block).
    """
    violations = []
    for seed in range(1000, 1100):
        run, rows = _pre_arrival_adds(_verification_instance(seed), seed, "Proposed")
        assert run.failure is None, run.failure
        violations.extend(rows)
    assert len(violations) == 0, (
        f"{len(violations)} pre-arrival pairs on seeds 1000-1099; first three: {violations[:3]}"
    )


@pytest.mark.criteria("11.3", "11.5", "11.14")
def test_proposed_adds_no_pair_before_the_player_arrives_on_baseline_config():
    """The same check on baseline.toml as shipped (scenario, Config, and [run] seeds).

    The seeds come from the [run] table (seed0 = 1000, n_seeds = 30). baseline.toml has
    no [sim] table, so the verification SimParams apply.
    """
    raw = _baseline_toml()
    scenario = rn._scenario_from(raw["scenario"])
    violations = []
    for seed in rn._seed_list(raw["run"]):
        run, rows = _pre_arrival_adds(_replication_instance(raw, scenario, seed), seed, "Proposed")
        assert run.failure is None, run.failure
        violations.extend(rows)
    assert len(violations) == 0, (
        f"{len(violations)} pre-arrival pairs on the baseline config; first three: {violations[:3]}"
    )


# ---------------------------------------------------------------------------
# Baseline output is unchanged (Req 8.10, 11.14)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.10", "11.14")
@pytest.mark.parametrize("method", ["B1", "B2", "B3", "B4"])
@pytest.mark.parametrize("seed", [1000, 1001, 1002])
def test_baseline_output_is_unchanged_and_has_no_pre_arrival_pairs(method, seed):
    """Each baseline on seeds 1000 to 1002 matches the digest recorded before V3.A28.

    The baselines add only at their own arrival events, so the arrival guard must leave
    their event log, final assignment, and formation data identical, with no pre-arrival
    pair.
    """
    run, rows = _pre_arrival_adds(_verification_instance(seed), seed, method)
    assert run.failure is None, run.failure
    assert rows == []
    assert _run_digest(run) == _BASELINE_DIGESTS[(method, seed)]


# ---------------------------------------------------------------------------
# Hand-built states for the handler and the invariant (Req 11.3, 11.5, 11.14)
# ---------------------------------------------------------------------------
def _config() -> Config:
    """gamma = 1.0, so an unassigned candidate scores 1 - 1 = 0 when c = 0."""
    return Config(radius_mi=50.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)


def _player(pid: str) -> Player:
    return Player(id=pid, lat=0.0, lon=0.0, avail_start=_START, avail_end=_END)


def _game(gid: str, min_players: int, max_players: int) -> Game:
    return Game(
        id=gid, lat=0.0, lon=0.0, start=_START, end=_END,
        min_players=min_players, max_players=max_players,
    )


def _state(players, games, edges, assignment, arrival_s) -> DynamicState:
    """A DynamicState with an explicit edge set (c = 0) and the given arrival times."""
    inst = Instance(
        players=tuple(players),
        games=tuple(games),
        config=_config(),
        explicit_edges=frozenset(edges),
    )
    return DynamicState(
        instance=inst,
        graph=build_graph(inst),
        assignment=set(assignment),
        arrival_s=dict(arrival_s),
    )


@pytest.mark.criteria("11.14")
def test_arrival_check_rejects_a_pair_for_a_player_who_has_not_arrived():
    """A pair added at t for a Player who arrives after t fails invariant 11.14."""
    t = _T0
    g = _game("g", 2, 3)
    players = [_player("p1"), _player("p2")]
    state = _state(
        players, [g], {("p1", "g"), ("p2", "g")},
        {("p1", "g"), ("p2", "g")}, {"p1": 0, "p2": t + 600},
    )

    with pytest.raises(ValueError, match=r"invariant 11.14.*p2"):
        check_dynamic_invariants(state, t, frozenset({("p2", "g")}))


@pytest.mark.criteria("11.14")
def test_arrival_check_accepts_a_player_who_arrives_at_the_event_time():
    """Arrival at or before t passes the check: an initial Player and a Player arriving at t."""
    t = _T0
    g = _game("g", 2, 3)
    players = [_player("p1"), _player("p2")]
    state = _state(
        players, [g], {("p1", "g"), ("p2", "g")},
        {("p1", "g"), ("p2", "g")}, {"p1": 0, "p2": t},
    )

    check_dynamic_invariants(state, t, frozenset({("p1", "g")}))
    check_dynamic_invariants(state, t, frozenset({("p2", "g")}))


@pytest.mark.criteria("11.3", "11.5")
def test_recovery_does_not_pull_a_player_who_has_not_arrived():
    """A cancellation that leaves g below L takes an arrived Player, not an earlier-id one.

    g has L = 2 and U = 3, with roster {p1, p2}. Cancelling p1 leaves n = 1. p3 has an
    Eligible_Edge to g and arrives 600 s after the event. p4 is unassigned and arrived
    at the origin. With c = 0 and gamma = 1, p3 and p4 both score 0, so the id order
    alone would pick p3. Only p4 may be added.
    """
    t = _T0
    players = [_player(f"p{i}") for i in (1, 2, 3, 4)]
    g = _game("g", 2, 3)
    edges = {(p.id, "g") for p in players}
    state = _state(
        players, [g], edges, {("p1", "g"), ("p2", "g")},
        {"p1": 0, "p2": 0, "p3": t + 600, "p4": 0},
    )
    handler = make_proposed_handler(_config())

    rec = handler.handle(state, Event(time_s=t, kind="cancel", entity_id="p1"))

    assert rec.accepted is True
    assert ("p3", "g") not in rec.added
    assert ("p4", "g") in rec.added
    assert state.assignment == {("p2", "g"), ("p4", "g")}


@pytest.mark.criteria("11.5", "11.3")
def test_arrival_fill_skips_a_later_player_and_takes_one_arriving_now():
    """An arrival fills the open slot with the Player arriving now, not one arriving later.

    g is formed (n = 2 = L, U = 3). p3 has an Eligible_Edge to g and arrives 600 s after
    t. p4 has an edge and arrives exactly at t, so it is admitted (arrival at or before t).
    """
    t = _T0
    players = [_player(f"p{i}") for i in (1, 2, 3, 4)]
    g = _game("g", 2, 3)
    edges = {(p.id, "g") for p in players}
    state = _state(
        players, [g], edges, {("p1", "g"), ("p2", "g")},
        {"p1": 0, "p2": 0, "p3": t + 600, "p4": t},
    )
    handler = make_proposed_handler(_config())

    rec = handler.handle(state, Event(time_s=t, kind="arrive_player", entity_id="p4"))

    assert rec.accepted is True
    assert ("p3", "g") not in state.assignment
    assert state.assignment == {("p1", "g"), ("p2", "g"), ("p4", "g")}


@pytest.mark.criteria("11.3", "11.14")
def test_candidates_takes_the_event_time_as_a_required_argument():
    """``_candidates`` has no default for ``t``, so no call can skip the arrival check.

    ``inspect.Parameter.empty`` is the marker for a parameter with no default
    (Python documentation, inspect module).
    """
    param = inspect.signature(ProposedDynamicHandler._candidates).parameters["t"]
    assert param.default is inspect.Parameter.empty
