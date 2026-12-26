"""Frozen-game-aware recovery replay and donor audit (task 13).

The tests cover the effective-set rule (frozen-game pairs are ignored and
counted), reverse recovery of the time-zero Raw_Assignment, deterministic
forward replay, donor accounting/viability, publication refusal on mismatch,
and all six S9 combined recovery ids on real Simulator runs.  No test performs
a production static re-solve inside the audit; direct static calls are
test-only evidence.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from engine import (
    Event,
    EventRecord,
    Instance,
    evaluate,
    get_method,
)
from engine.methods import registry
from engine.methods.s9_recovery import S9_COMBINED_HANDLER_IDS
from evaluation import generator as gen
from evaluation import simulator as sim
from evaluation.s9 import recovery_audit
from evaluation.s9.recovery_audit import (
    audit_sim_run,
    build_effective_events,
    effective_event,
    event_stream_sha256,
    recovery_identity_row,
    recovery_rate_identity,
    replay_forward,
    snapshot_frozen_games,
    time_zero_raw_sha256,
)
from evaluation.s9.runner import (
    SEARCH_STOP_REASON_COMPLETED,
    S9WorkerResult,
    build_s9_raw_row,
    dynamic_worker,
    resolve_cells,
)
from evaluation.s9.config import RECOVERY_SEEDS, load_s9_config
from tests.s9.capture_v3_golden_fixtures import _fixed_instances


def _record(
    event: Event,
    *,
    added=(),
    removed=(),
    affected_game=None,
) -> EventRecord:
    return EventRecord(
        event=event,
        accepted=True,
        reason=None,
        added=frozenset(added),
        removed=frozenset(removed),
        affected_game=affected_game,
        n_before=None,
        n_after=None,
        n_end=None,
        churn=0,
        reassignments=0,
        recovered_at_s=None,
        per_game=(),
        recruits=0,
        wall_s=0.0,
        donor_candidate=False,
    )


def _sim_run(event_log, final_assignment):
    return SimpleNamespace(
        event_log=tuple(event_log),
        final_assignment=frozenset(final_assignment),
    )


def _game_bounds(inst):
    snapshot = snapshot_frozen_games(inst)
    ordered = sorted(snapshot.kickoff_s, key=lambda gid: (snapshot.kickoff_s[gid], gid))
    return snapshot, ordered[0], ordered[-1]


def _transition_pending(monkeypatch, target: str) -> None:
    for method_id in registry.S9_PENDING_FREEZE_IDS:
        monkeypatch.setitem(registry._METHOD_TARGETS, method_id, target)


# ---------------------------------------------------------------------------
# Effective sets: frozen games are excluded and counted
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.13")
def test_frozen_game_pairs_are_excluded_from_effective_replay():
    spec = _fixed_instances()[0]
    inst = spec.build()
    snapshot, frozen_gid, open_gid = _game_bounds(inst)
    assert snapshot.kickoff_s[frozen_gid] < snapshot.kickoff_s[open_gid]
    event = Event(
        time_s=snapshot.kickoff_s[frozen_gid],
        kind="arrive_player",
        entity_id="arr0",
    )
    record = _record(
        event,
        added={("p1", frozen_gid), ("p2", open_gid)},
        removed={("p3", frozen_gid), ("p4", open_gid)},
        affected_game=open_gid,
    )
    effective = effective_event(record, 0, snapshot)
    assert effective.effective_added == frozenset({("p2", open_gid)})
    assert effective.effective_removed == frozenset({("p4", open_gid)})
    assert effective.frozen_added_ignored == 1
    assert effective.frozen_removed_ignored == 1

    run = _sim_run([record], {("p2", open_gid)})
    audit = audit_sim_run(inst, run)
    assert audit.time_zero_raw == frozenset({("p4", open_gid)})
    assert audit.replay_final_assignment == frozenset({("p2", open_gid)})
    assert audit.replay_final_equal
    assert audit.reverse_consistent
    assert not audit.event_replay_mismatch
    assert audit.donor_games_used == 1
    assert audit.donor_players_displaced == 1
    assert audit.effective_events[0].frozen_added_ignored == 1
    assert audit.effective_events[0].frozen_removed_ignored == 1


@pytest.mark.criteria("11.13")
def test_event_order_is_log_order_not_resorted():
    spec = _fixed_instances()[0]
    inst = spec.build()
    snapshot = snapshot_frozen_games(inst)
    gid = sorted(snapshot.kickoff_s)[0]
    early = Event(time_s=snapshot.kickoff_s[gid] - 10, kind="cancel", entity_id="p1")
    late = Event(time_s=snapshot.kickoff_s[gid] - 5, kind="cancel", entity_id="p2")
    # Deliberately pass records out of chronological order.
    records = [
        _record(late, removed={("p2", gid)}),
        _record(early, removed={("p1", gid)}),
    ]
    effective = build_effective_events(records, snapshot)
    assert [event.event.entity_id for event in effective] == ["p2", "p1"]
    time_zero = frozenset({("p1", gid), ("p2", gid)})
    trace = replay_forward(time_zero, effective)
    assert [event.event.entity_id for event in effective] == ["p2", "p1"]
    assert trace.pre_event_states[0] == time_zero
    assert trace.post_event_states[0] == frozenset({("p1", gid)})
    assert trace.pre_event_states[1] == frozenset({("p1", gid)})
    assert trace.post_event_states[1] == frozenset()


# ---------------------------------------------------------------------------
# Donor accounting and viability
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.13", "11.14")
def test_one_player_leaving_two_donor_games_is_displaced_once():
    # Under the overlap rule a player may hold several games; a single CP-SAT
    # re-solve can remove that player from two donor games in one event.
    # Design: displaced_players counts distinct donor players per event, and
    # the analysis reconciliation must agree with the audit's event row.
    from evaluation.s9.analyze_recovery import reconcile_donor_audit
    import pandas as pd
    from evaluation.s9.schemas import S9_DONOR_AUDIT_COLUMNS, S9_DONOR_EVENT_COLUMNS

    spec = _fixed_instances()[0]
    inst = spec.build()
    snapshot = snapshot_frozen_games(inst)
    target, donor_a, donor_b = sorted(snapshot.kickoff_s)[:3]
    pre = {("pX", target), ("p1", donor_a), ("p1", donor_b)}
    pre |= {(f"a{i}", donor_a) for i in range(snapshot.lower[donor_a])}
    pre |= {(f"b{i}", donor_b) for i in range(snapshot.lower[donor_b])}
    event = Event(
        time_s=min(snapshot.kickoff_s.values()) - 1, kind="cancel", entity_id="pX"
    )
    record = _record(
        event,
        added={("p1", target)},
        removed={("pX", target), ("p1", donor_a), ("p1", donor_b)},
        affected_game=target,
    )
    post = (set(pre) - set(record.removed)) | set(record.added)
    audit = audit_sim_run(inst, _sim_run([record], post))
    assert not audit.event_replay_mismatch
    assert audit.donor_games_used == 2
    assert audit.donor_players_displaced == 1
    keys = dict(config_id="S9R_COMP_p030", method="S9D-Recovery-CPSAT", seed=1305)
    event_rows = recovery_audit.donor_event_rows(audit, **keys)
    details = recovery_audit.donor_audit_rows(audit, **keys)
    assert [r["displaced_players"] for r in event_rows] == [1]
    assert len(details) == 2 and {r["donor_player"] for r in details} == {"p1"}
    reconciliation = reconcile_donor_audit(
        pd.DataFrame(event_rows, columns=list(S9_DONOR_EVENT_COLUMNS)),
        pd.DataFrame(details, columns=list(S9_DONOR_AUDIT_COLUMNS)),
        source_csv="raw.csv",
    )
    assert reconciliation.ok is True
    assert bool(reconciliation.checks.iloc[0]["check_passed"]) is True


@pytest.mark.criteria("11.13", "11.14")
def test_cancellation_donor_counts_viability_and_rate_identity():
    spec = _fixed_instances()[0]
    inst = spec.build()
    snapshot = snapshot_frozen_games(inst)
    target, donor_ok, donor_bad = sorted(snapshot.kickoff_s)[:3]
    lt = snapshot.lower[target]
    lo = snapshot.lower[donor_ok]
    lb = snapshot.lower[donor_bad]

    pre = {("pX", target), ("p1", donor_ok), ("p2", donor_bad)}
    pre |= {(f"t{i}", target) for i in range(lt - 1)}
    pre |= {(f"o{i}", donor_ok) for i in range(lo)}
    pre |= {(f"b{i}", donor_bad) for i in range(lb - 1)}
    event = Event(
        time_s=min(snapshot.kickoff_s.values()) - 1,
        kind="cancel",
        entity_id="pX",
    )
    record = _record(
        event,
        added={("p1", target), ("p2", target)},
        removed={("pX", target), ("p1", donor_ok), ("p2", donor_bad)},
        affected_game=target,
    )
    post = (set(pre) - set(record.removed)) | set(record.added)
    run = _sim_run([record], post)
    audit = audit_sim_run(inst, run)

    assert not audit.event_replay_mismatch
    assert audit.donor_games_used == 2
    assert audit.donor_players_displaced == 2
    assert audit.donor_viability_failures == 1

    details = recovery_audit.donor_audit_rows(
        audit, config_id="S9R_p030", method="S9-Recovery-Main", seed=1500
    )
    assert len(details) == 2
    by_game = {row["donor_game"]: row for row in details}
    assert by_game[donor_ok]["donor_viable"] is True
    assert by_game[donor_ok]["donor_n_before"] == lo + 1
    assert by_game[donor_ok]["donor_n_after"] == lo
    assert by_game[donor_bad]["donor_viable"] is False
    assert by_game[donor_bad]["donor_n_before"] == lb
    assert by_game[donor_bad]["donor_n_after"] == lb - 1
    # The cancelling player is never a donor.
    assert all(row["donor_player"] != "pX" for row in details)

    event_rows = recovery_audit.donor_event_rows(
        audit, config_id="S9R_p030", method="S9-Recovery-Main", seed=1500
    )
    assert len(event_rows) == 1
    assert event_rows[0]["donor_games_used"] == 2
    assert event_rows[0]["displaced_players"] == 2
    assert event_rows[0]["donor_viability_failures"] == 1

    identity = recovery_identity_row(
        audit,
        config_id="S9R_p030",
        method="S9-Recovery-Main",
        seed=1500,
        lost_games=2,
        restored_games=1,
        recovery_rate=0.5,
        direct_time_zero_raw=audit.time_zero_raw,
    )
    assert identity["identity_applicable"] is True
    assert identity["identity_passed"] is True
    assert identity["time_zero_raw_equal"] is True
    assert identity["check_passed"] is False  # donor viability failure


@pytest.mark.criteria("11.14")
def test_recovery_identity_domains_and_zero_loss_rule():
    assert recovery_rate_identity(0, 0, None) == (False, None)
    assert recovery_rate_identity(0, 0, 0.0) == (False, None)
    assert recovery_rate_identity(2, 1, 0.5) == (True, True)
    assert recovery_rate_identity(2, 1, 0.4) == (True, False)


# ---------------------------------------------------------------------------
# Real Simulator runs for all six combined ids
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.3", "11.13")
def test_all_s9_recovery_ids_replay_to_direct_selected_static_raw(monkeypatch):
    spec = _fixed_instances()[0]
    inst = spec.build()
    _transition_pending(monkeypatch, "engine.methods.proposed_static:match")
    direct_raw = frozenset(
        (pid, gid)
        for pid, gid in get_method("Proposed")(
            inst.players, inst.games, inst.config
        ).raw
    )
    stream = sim.sample_event_stream(inst, spec.sim_params, spec.seed)
    expected_events = tuple(stream.events)
    expected_stream_hash = event_stream_sha256(expected_events)

    for method_id in S9_COMBINED_HANDLER_IDS[:6]:  # the six Proposed-based ids
        run = sim.run(inst, spec.sim_params, spec.seed, method_id)
        assert run.failure is None
        # The requested combined id is propagated, not replaced by the
        # underlying Proposed handler's label.
        assert run.method_id == method_id
        assert tuple(record.event for record in run.event_log) == expected_events
        assert run.event_log == tuple(
            sorted(run.event_log, key=lambda rec: sim._sort_key(rec.event))
        )

        audit = audit_sim_run(inst, run, direct_time_zero_raw=direct_raw)
        assert audit.event_replay_mismatch is False
        assert audit.replay_final_equal is True
        assert audit.reverse_consistent is True
        assert audit.time_zero_raw == direct_raw
        assert audit.time_zero_raw_sha256 == time_zero_raw_sha256(direct_raw)
        assert audit.event_stream_sha256 == expected_stream_hash
        assert audit.raw_fields()["event_replay_mismatch"] is False


@pytest.mark.criteria("11.13")
def test_p0_lambda0_static_limit_equals_selected_static_raw(monkeypatch):
    spec = _fixed_instances()[0]
    inst = spec.build()
    _transition_pending(monkeypatch, "engine.methods.proposed_static:match")
    direct = get_method("Proposed")(inst.players, inst.games, inst.config)
    direct_raw = frozenset((pid, gid) for pid, gid in direct.raw)
    params = sim.SimParams(
        arrival_rate_per_min=0.0,
        horizon_min=120.0,
        cancel_prob=0.0,
        cancel_time_dist="uniform",
        correlation_rho=0.0,
    )
    run = sim.run(inst, params, spec.seed, "S9-Recovery-Main")
    assert run.failure is None
    assert run.event_log == ()
    assert run.final_assignment == direct_raw

    # Scoring the raw set through the unchanged Evaluator gives the same
    # Final_Assignment and objective as the direct static result.
    from engine import build_graph

    graph = build_graph(inst)
    ev = evaluate(inst, graph, tuple(direct_raw))
    assert ev.final == direct.evaluation.final
    assert ev.static_obj == direct.evaluation.static_obj


@pytest.mark.criteria("1.3", "11.13")
def test_fallback_transition_preserves_unchanged_b3_repair_semantics(monkeypatch):
    spec = _fixed_instances()[1]
    inst = spec.build()
    _transition_pending(
        monkeypatch, "engine.methods.s9_b3_repair_fallback:match"
    )
    assert get_method("S9-B3-repair") is get_method("B3-repair")
    direct_raw = frozenset(
        (pid, gid)
        for pid, gid in get_method("B3-repair")(
            inst.players, inst.games, inst.config
        ).raw
    )
    run = sim.run(inst, spec.sim_params, spec.seed, "S9-Recovery-Main")
    assert run.failure is None
    audit = audit_sim_run(inst, run, direct_time_zero_raw=direct_raw)
    assert audit.event_replay_mismatch is False
    assert audit.time_zero_raw == direct_raw
    for method_id in S9_COMBINED_HANDLER_IDS[:6]:  # the six Proposed-based ids
        assert get_method(method_id) is get_method("B3-repair")


@pytest.mark.criteria("11.13")
def test_dynamic_worker_populates_replay_counters_and_audit(monkeypatch):
    spec = _fixed_instances()[0]
    _transition_pending(monkeypatch, "engine.methods.proposed_static:match")
    worker = dynamic_worker(
        {
            "scenario": spec.scenario,
            "config": spec.config,
            "seed": spec.seed,
            "method": "S9-Recovery-Main",
            "sim_params": spec.sim_params,
        }
    )
    assert worker.error is None
    assert worker.info["event_replay_mismatch"] is False
    assert worker.info["donor_viability_failures"] == 0
    assert isinstance(worker.info["time_zero_raw_sha256"], str)
    assert len(worker.info["time_zero_raw_sha256"]) == 64
    assert worker.info["recovery_audit"].event_replay_mismatch is False

    inst = gen.generate(spec.seed, spec.scenario)
    exp_inst = Instance(
        players=inst.players,
        games=inst.games,
        config=spec.config,
        metadata=inst.metadata,
    )
    direct_raw = frozenset(
        (pid, gid)
        for pid, gid in get_method("Proposed")(
            exp_inst.players, exp_inst.games, exp_inst.config
        ).raw
    )
    assert worker.info["recovery_audit"].time_zero_raw == direct_raw


# ---------------------------------------------------------------------------
# Mismatch detection and publication refusal
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.13")
def test_reverse_forward_mismatch_sets_staging_flag_and_blocks_publication():
    spec = _fixed_instances()[0]
    inst = spec.build()
    snapshot = snapshot_frozen_games(inst)
    gid = sorted(snapshot.kickoff_s)[0]
    event = Event(
        time_s=snapshot.kickoff_s[gid] - 1,
        kind="arrive_player",
        entity_id="arr0",
    )
    record = _record(event, added={("p1", gid)}, removed=set())
    # The log adds p1 but the recorded final assignment is empty: replay must
    # not be able to reproduce it.
    audit = audit_sim_run(inst, _sim_run([record], set()))
    assert audit.event_replay_mismatch is True
    assert audit.replay_final_equal is False

    worker = S9WorkerResult(
        metrics={},
        info={
            "search_stop_reason": SEARCH_STOP_REASON_COMPLETED,
            "event_replay_mismatch": True,
        },
        violations={
            "ineligible": 0,
            "over_capacity": 0,
            "overlap": 0,
            "duplicate": 0,
        },
        raw=(),
    )
    with pytest.raises(AssertionError, match="event_replay_mismatch=false"):
        build_s9_raw_row(
            worker,
            experiment="S9R",
            config_id="S9R_p030",
            method="S9-Recovery-Main",
            seed=1500,
            run_id="test-run",
            method_role="candidate",
            family_id="S9_RECOVERY_PRIMARY",
            method_version="s9-v1",
            method_code_sha256="0" * 64,
            resolved_method_id="S9-V4-LS",
            dynamic_rule="Proposed",
        )


@pytest.mark.criteria("11.13")
def test_reverse_recovery_is_locally_invertible_but_final_mismatch_is_detected():
    spec = _fixed_instances()[0]
    inst = spec.build()
    snapshot = snapshot_frozen_games(inst)
    gid = sorted(snapshot.kickoff_s)[0]
    event = Event(
        time_s=snapshot.kickoff_s[gid] - 1,
        kind="arrive_player",
        entity_id="arr0",
    )
    # Reverse recovery always constructs a locally invertible trajectory.
    # A final-assignment mismatch is therefore the decisive global failure,
    # and it propagates to every event's replay_consistent flag.
    record = _record(event, added={("p1", gid)}, removed=set())
    audit = audit_sim_run(inst, _sim_run([record], set()))
    assert audit.reverse_consistent is True
    assert audit.replay_final_equal is False
    assert audit.event_replay_consistent == (False,)
    assert audit.effective_events[0].replay_consistent is False
    assert audit.event_replay_mismatch is True


@pytest.mark.criteria("11.13", "2.9")
def test_recovery_config_uses_fresh_seeds_all_methods_and_both_probabilities():
    config = load_s9_config(
        "evaluation/configs/s9/s9_recovery.toml",
        enforce_method_roles=True,
    )
    assert config.config_ids == ("S9R_p020", "S9R_p030")
    assert config.seed_role == "recovery"
    assert config.seeds == RECOVERY_SEEDS
    assert config.methods == (
        "B1",
        "B2",
        "B3",
        "B4",
        "S9-Recovery-Main",
        "S9-Recovery-no_recovery",
        "S9-Recovery-no_arrival_repair",
        "Proposed",
        "S9-Recovery-NER",
        "S9-Recovery-GR",
        "S9-Recovery-BLR",
    )
    cells = {
        cell.config_id: cell
        for cell in resolve_cells(config, run_type="recovery")
    }
    assert set(cells) == {"S9R_p020", "S9R_p030"}
    assert cells["S9R_p020"].sim_params.cancel_prob == 0.20
    assert cells["S9R_p030"].sim_params.cancel_prob == 0.30
    for cell in cells.values():
        assert cell.simulate is True
        assert cell.sim_params.arrival_rate_per_min == 0.0063
        assert cell.sim_params.horizon_min == 180.0
        assert cell.sim_params.cancel_time_dist == "uniform"
        assert cell.seeds == RECOVERY_SEEDS

@pytest.mark.criteria("11.13", "13.2")
def test_competitor_runs_replay_to_the_selected_static_raw_with_frozen_pairs():
    """Frozen-game-aware replay reproduces every competitor's final assignment."""
    spec = _fixed_instances()[1]
    inst = spec.build()
    direct_raw = frozenset(
        (pid, gid)
        for pid, gid in get_method("S9-V4-LS")(
            inst.players, inst.games, inst.config
        ).raw
    )
    for method_id in (
        "S9D-Recovery-LQ-Greedy",
        "S9D-Recovery-CPSAT",
        "S9D-Recovery-Rolling-H60-D30",
    ):
        run = sim.run(inst, spec.sim_params, spec.seed, method_id)
        assert run.failure is None
        audit = audit_sim_run(inst, run, direct_time_zero_raw=direct_raw)
        assert audit.event_replay_mismatch is False
        assert audit.time_zero_raw == direct_raw
        # No event records a change on a game that has already kicked off.
        for record in run.event_log:
            for _pid, gid in record.added | record.removed:
                kickoff = audit.snapshot.kickoff_s[gid]
                assert kickoff > record.event.time_s
