"""Stage 5 tests for the V3.5 viability instants (Req 6.6, 20.2).

The Simulator used to keep one recovery instant per Game. A later loss of the same
Game overwrote, or cleared, the instant of an earlier loss, so the time read for the
earlier loss was wrong. V3.5 keeps every viability instant of each Game in order, as
``(event index, Engine_Time)`` pairs. The recovery instant of a loss is the first
viability instant recorded at or after that loss in event order.

Three groups of tests:

* a hand case (one Game, two losses, each followed by a repair) run through the real
  :func:`evaluation.simulator.run`, with its event stream written by hand;
* the B1 replay on seeds 1000 to 1099, compared with a replay that reads only the
  event log and the kickoff formation. The 500-Player setting is the baseline as
  shipped in ``baseline.toml``, and it reproduces the V3.A3 verification counts (79
  later repairs, 2 mismatches). The 100-Player setting is the size named in the V3.A3
  settings line.
* the event-order rule of :func:`engine.events.first_viability_at_or_after`.

"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from engine import Instance
from engine.events import Event, first_viability_at_or_after, loss_units
from engine.metrics import dynamic_metrics, later_repair_instants
from engine.model import Config, Game, Player
from engine.timeutil import to_engine_time
from evaluation import generator as gen
from evaluation import runner as rn
from evaluation import simulator as sim
from evaluation.simulator import SimParams

ROOT = Path(__file__).resolve().parents[2]

# Verification settings (tasks.md, V3.A3 verification block): seeds 1000 to 1099,
# lambda = 0.0125 per minute, p = 0.3, H = 180 minutes, uniform cancellation times.
PARAMS = SimParams(arrival_rate_per_min=0.0125, horizon_min=180.0, cancel_prob=0.3)
SEEDS = range(1000, 1100)

# Later repairs in C_r for B1 on seeds 1000 to 1099. 79 is the V3.A3 verification
# count at 500 Players. 1 is the count at 100 Players (V3.5 pre-fix capture).
EXPECTED_LATER_REPAIRS = {500: 79, 100: 1}

_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=timezone.utc)
_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=timezone.utc)
_KICK = to_engine_time(_START, "g", "start")


def _at(offset_s: int) -> int:
    """Engine_Time ``offset_s`` seconds after one hour before the hand case's kickoff."""
    return _KICK - 3600 + offset_s


def _config() -> Config:
    return Config(radius_mi=50.0, tau=0.5, alpha=0.5, beta=1.0, gamma=1.0, seed=0)


def _player(pid: str) -> Player:
    return Player(id=pid, lat=0.0, lon=0.0, avail_start=_START, avail_end=_END)


def _baseline_toml() -> dict:
    return tomllib.loads((ROOT / "evaluation" / "configs" / "baseline.toml").read_text(encoding="utf-8"))


def _scenario(raw: dict, n_players: int):
    return dataclasses.replace(rn._scenario_from(raw["scenario"]), n_players=n_players, n_games=10)


def _replication(raw: dict, scenario, seed: int):
    """The Instance and Config the runner builds for one B1 Replication."""
    inst = gen.generate(seed, scenario)
    config = rn._config_from(raw["config"], seed)
    return Instance(players=inst.players, games=inst.games, config=config, metadata=inst.metadata), config


def _replay_later_repairs(log, kickoff_formed, games, kickoffs) -> dict:
    """Later repairs of C_r, rebuilt from the event log only (Req 6.5, 20.2).

    For each cancellation unit that drops its Game below L_j, the roster starts at the
    unit's end-of-event size. Every later event's added and removed pairs on that Game
    are applied in order, and the first event that brings the roster to L_j or more
    gives the repair. A repair counts only when the Game is formed at kickoff, the
    repair comes strictly after the cancellation, and it comes before the kickoff. A
    unit already restored within its own event is not a later repair.

    Returns ``{(event index, game id): (cancellation time, repair time)}``.
    """
    lower = {g.id: g.min_players for g in games}
    repairs: dict = {}
    for idx, rec in enumerate(log):
        if not (rec.accepted and rec.event.kind == "cancel"):
            continue
        for unit in loss_units(rec):
            gid = unit.affected_game
            if gid is None or unit.n_before is None or unit.n_after is None:
                continue
            lo = lower[gid]
            if not (unit.n_before >= lo and unit.n_after < lo):
                continue
            if not kickoff_formed.get(gid, False) or unit.n_end >= lo:
                continue
            t_c = rec.event.time_s
            roster = unit.n_end
            for later in log[idx + 1:]:
                roster += sum(1 for (_p, g) in later.added if g == gid)
                roster -= sum(1 for (_p, g) in later.removed if g == gid)
                if roster >= lo:
                    if t_c < later.event.time_s < kickoffs[gid]:
                        repairs[(idx, gid)] = (t_c, later.event.time_s)
                    break
    return repairs


def _mean_min(repairs: dict):
    """Mean minutes from cancellation to repair over ``repairs``, or None when empty."""
    if not repairs:
        return None
    return sum((instant - t_c) / 60.0 for t_c, instant in repairs.values()) / len(repairs)


# ---------------------------------------------------------------------------
# Hand case: a Game viable before its losses, each followed by a later repair
# ---------------------------------------------------------------------------
@pytest.mark.criteria("6.6", "20.2")
def test_hand_case_restores_each_loss_at_its_first_later_viability(monkeypatch):
    """Two losses on one Game, each repaired later; no recovery time is negative.

    Game ``g`` has L = 2 and holds p1 and p2 at the start, so it is viable before any
    cancellation. The events are:

    - 600 s: p1 cancels. g drops to 1, below L (loss 0).
    - 900 s: p3 arrives and joins g. g is viable again (repair of loss 0, 300 s later).
    - 1500 s: p2 cancels. g drops to 1 again (loss 2).
    - 2700 s: p4 arrives and joins g (repair of loss 2, 1200 s later).

    The first loss must read 900 s, not 2700 s, and the second must read 2700 s. The
    mean over the two later repairs is (5 + 20) / 2 = 12.5 minutes.
    """
    game = Game(id="g", lat=0.0, lon=0.0, start=_START, end=_END, min_players=2, max_players=3)
    inst = Instance(players=(_player("p1"), _player("p2")), games=(game,), config=_config())
    arriving = {
        "p3": sim._ArrivingPlayer(player=_player("p3"), arrival_s=_at(900)),
        "p4": sim._ArrivingPlayer(player=_player("p4"), arrival_s=_at(2700)),
    }
    events = (
        Event(time_s=_at(600), kind="cancel", entity_id="p1"),
        Event(time_s=_at(900), kind="arrive_player", entity_id="p3"),
        Event(time_s=_at(1500), kind="cancel", entity_id="p2"),
        Event(time_s=_at(2700), kind="arrive_player", entity_id="p4"),
    )
    stream = sim.EventStream(
        events=events,
        arriving_players=arriving,
        origin_s=_KICK - 180 * 60,
        latest_kickoff_s=_KICK,
    )
    monkeypatch.setattr(sim, "sample_event_stream", lambda _inst, _params, _seed: stream)

    run = sim.run(inst, PARAMS, 0, "B1")

    assert run.failure is None, run.failure
    assert run.event_log[0].n_before == 2
    assert all(rec.accepted for rec in run.event_log)
    assert run.kickoff_formed == {"g": True}
    # The single instant per Game is still the instant of the Game's latest loss.
    assert run.recovery_time_by_game == {"g": _at(2700)}
    # Every viability instant of g, in event order, as (event index, Engine_Time).
    assert run.viability_instants_by_game["g"] == ((1, _at(900)), (3, _at(2700)))

    games = {"g": game}
    repairs = later_repair_instants(
        run.event_log, run.kickoff_formed, games,
        viability_instants_by_game=run.viability_instants_by_game,
    )
    assert repairs == [(0, "g", _at(600), _at(900)), (2, "g", _at(1500), _at(2700))]
    waits_min = [(instant - t_c) / 60.0 for _idx, _gid, t_c, instant in repairs]
    assert all(wait >= 0 for wait in waits_min)
    assert waits_min == pytest.approx([5.0, 20.0])

    m = dynamic_metrics(
        run.event_log, run.kickoff_formed, games,
        viability_instants_by_game=run.viability_instants_by_game,
    )
    assert m["recovery_later_mean_min"].value == pytest.approx(12.5)


# ---------------------------------------------------------------------------
# B1 replay on seeds 1000 to 1099
# ---------------------------------------------------------------------------
@pytest.mark.criteria("6.6", "20.2")
@pytest.mark.parametrize("n_players", [500, 100])
def test_b1_recovery_later_mean_matches_the_event_log_replay(n_players):
    """The production recovery_later_mean_min agrees with the replay for every seed.

    The runner's dynamic worker computes the metric. The replay uses only the event log
    and the kickoff formation of the same run. A seed fails when the two means differ
    or when one is defined and the other is not.
    """
    raw = _baseline_toml()
    scenario = _scenario(raw, n_players)
    disagreements = []
    for seed in SEEDS:
        exp, config = _replication(raw, scenario, seed)
        run = sim.run(exp, PARAMS, seed, "B1")
        assert run.failure is None, run.failure
        replay = _replay_later_repairs(
            run.event_log, run.kickoff_formed, exp.games, sim._kickoff_seconds(exp)
        )
        expected = _mean_min(replay)
        worker = rn._run_dynamic_replication(scenario, config, seed, "B1", PARAMS)
        value, undefined = worker.metrics["recovery_later_mean_min"]
        if expected is None:
            agrees = bool(undefined)
        else:
            agrees = (not undefined) and abs(value - expected) <= 1e-9
        if not agrees:
            disagreements.append((seed, value, undefined, expected))
    assert disagreements == [], (
        f"{len(disagreements)} seeds disagree with the replay (seed, metric, undefined, replay): "
        f"{disagreements}"
    )


@pytest.mark.criteria("6.6", "20.2")
@pytest.mark.parametrize("n_players", [500, 100])
def test_each_b1_later_repair_matches_the_event_log_replay(n_players):
    """Every later repair on seeds 1000 to 1099 has the replay instant (0 mismatches).

    Each unit is compared with the instant the metric uses for it. The count of later
    repairs must equal the expected count, so the check cannot pass on an empty set.
    """
    raw = _baseline_toml()
    scenario = _scenario(raw, n_players)
    replayed = 0
    mismatches = []
    for seed in SEEDS:
        exp, _config = _replication(raw, scenario, seed)
        run = sim.run(exp, PARAMS, seed, "B1")
        assert run.failure is None, run.failure
        replay = _replay_later_repairs(
            run.event_log, run.kickoff_formed, exp.games, sim._kickoff_seconds(exp)
        )
        replayed += len(replay)
        metric = {
            (idx, gid): (t_c, instant)
            for idx, gid, t_c, instant in later_repair_instants(
                run.event_log,
                run.kickoff_formed,
                {g.id: g for g in exp.games},
                viability_instants_by_game=run.viability_instants_by_game,
            )
        }
        for key in set(replay) | set(metric):
            if replay.get(key) != metric.get(key):
                mismatches.append((seed, key, replay.get(key), metric.get(key)))
    assert replayed == EXPECTED_LATER_REPAIRS[n_players]
    assert mismatches == [], f"{len(mismatches)} mismatches: {mismatches[:5]}"


# Aggregate digests of B1 on seeds 1000 to 1099 at 500 Players, recorded on the tree
# before V3.5. Each value is SHA-256 over the 100 per-seed digests of one field, in seed
# order. The event records, final assignment, kickoff formation, and recovery-instant map
# are the four fields. The per-run payloads are the ones the baseline digest test uses.
_B1_500_PRE_V35_FIELDS = {
    "events": "fc6722ef6965a4d515776531f606c29013b3175577a61103adc3aa6992b1c6f6",
    "final": "e04bd516563873ac973f3d7cc890c907b9c348290275c865faefb593307d7f80",
    "kickoff": "1ffe6df71eaffbd97766e91621af071869e6bea9d02f5da74dae3b74ae354ece",
    "map": "abeb8163c227b9f981525261e84ab5df18238fa8a1b749ae9d88d29206c9a5be",
}


def _sha(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _field_digests(run) -> dict[str, str]:
    """Digest of each of the four fields of one run (wall-clock time excluded)."""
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
    return {
        "events": _sha(records),
        "final": _sha(sorted(map(list, run.final_assignment))),
        "kickoff": _sha(sorted(run.kickoff_formed.items())),
        "map": _sha(sorted(run.recovery_time_by_game.items())),
    }


@pytest.mark.criteria("8.10", "6.6")
def test_b1_fields_match_the_output_recorded_before_v35():
    """B1 keeps every recorded field from before V3.5 on seeds 1000 to 1099 (500 Players).

    V3.5 changes how a loss is resolved to its repair. It does not change the event
    records, the final assignment, the kickoff formation, or the single recovery instant
    per Game, so each aggregate must match the value recorded before the change.
    """
    raw = _baseline_toml()
    scenario = _scenario(raw, 500)
    per_field: dict[str, list[str]] = {name: [] for name in _B1_500_PRE_V35_FIELDS}
    for seed in SEEDS:
        exp, _config = _replication(raw, scenario, seed)
        run = sim.run(exp, PARAMS, seed, "B1")
        assert run.failure is None, run.failure
        for name, digest in _field_digests(run).items():
            per_field[name].append(digest)
    actual = {name: _sha(digests) for name, digests in per_field.items()}
    assert actual == _B1_500_PRE_V35_FIELDS


# ---------------------------------------------------------------------------
# Event-order rule (Req 6.6)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("6.6", "20.2")
def test_first_viability_at_or_after_follows_event_order():
    """The repair of a loss is the first viability record at or after it in event order.

    Records are ``(event index, Engine_Time)``. The loss at index 5 happens at time 600,
    as does the record at index 3. That record comes before the loss in event order, so
    it is not the repair, even though the times are equal.
    """
    records = ((3, 600), (7, 900))
    assert first_viability_at_or_after(records, 5) == 900
    assert first_viability_at_or_after(records, 3) == 600
    assert first_viability_at_or_after(records, 8) is None
    assert first_viability_at_or_after((), 0) is None
