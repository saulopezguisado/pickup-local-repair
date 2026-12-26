"""S10 task 7: the Observer and its Counters (R8.2, R9.1 to R9.9, R9.17; Property 11).

Property 11 compares ``observer.count`` with the independent naive model of
``tests/s10/helpers/synthetic_simrun.py`` on generated runs. The examples run real Replications
of the 60 x 4 fixture Cell on Fixture_Seeds.
"""
from __future__ import annotations

import pytest
from hypothesis import given, settings

from evaluation import simulator as sim
from evaluation.s9 import recovery_audit
from evaluation.s10 import constants as C
from evaluation.s10 import observer, outputs
from evaluation.s10 import shadow as shadow_mod
from evaluation.s10 import worker as W
from evaluation.s10.placement import build_instance
from evaluation.s9.runner import _build_exp_instance
from evaluation.s10.failures import FailureLog
from evaluation.s10.outcomes import ConstraintStop, OutcomeRules
from tests.s10.helpers.fixtures import small_cell
from tests.s10.helpers.synthetic_simrun import (
    make_run,
    reference_counters,
    synthetic_runs,
)

NON_GAMMA = tuple(c for c in outputs.COUNTER_COLUMNS if c not in observer.GAMMA_COUNTERS)


def _count(run):
    audit = recovery_audit.audit_sim_run(run.exp_inst, run.sim_run)
    return audit, observer.count(run.inst_sim, run.exp_inst, run.sim_run, audit)


@pytest.mark.criteria("S10-R9.8")
def test_definitions_have_the_counter_columns_in_order_with_units():
    assert tuple(observer.COUNTER_DEFINITIONS) == tuple(outputs.COUNTER_COLUMNS)
    assert len(observer.COUNTER_DEFINITIONS) == 25
    for name, meta in observer.COUNTER_DEFINITIONS.items():
        assert meta["definition"] and meta["unit"], name
    assert set(observer.MUST_BE_ZERO) == {
        "cx_excl_readded",
        "cx_roster_changed_after_kickoff",
        "cx_elig_failed",
        "cx_cap_failed",
        "cx_overlap_failed",
        "cx_dup_failed",
        "cx_arrival_failed",
        "cx_donor_failed",
    }


# Feature: s10-robustness-v5, Property 11: Observer Counters equal the reference model
@pytest.mark.criteria("S10-R9.1", "S10-R9.2", "S10-R9.3", "S10-R9.5", "S10-R9.6", "S10-R9.7")
@pytest.mark.criteria("S10-R9.8", "S10-R9.9")
@settings(max_examples=100, deadline=None, derandomize=True)
@given(synthetic_runs())
def test_counters_equal_the_reference_model(run):
    audit, row = _count(run)
    assert tuple(row) == tuple(outputs.COUNTER_COLUMNS)
    expected = reference_counters(run, audit)
    assert {k: row[k] for k in NON_GAMMA} == expected
    assert all(row[k] == observer.NOT_APPLICABLE for k in observer.GAMMA_COUNTERS)
    # multi-game Counters are not_applicable exactly when every accepted cancel record is empty
    accepted = [r for r in run.sim_run.event_log if r.event.kind == "cancel" and r.accepted]
    na = all(not r.per_game for r in accepted)
    assert (row["cx_multi_game_records"] == observer.NOT_APPLICABLE) is na
    assert (row["cx_multi_game_games_listed"] == observer.NOT_APPLICABLE) is na


# Feature: s10-robustness-v5, Property 11: Observer Counters equal the reference model
@pytest.mark.criteria("S10-R9.1")
@settings(max_examples=100, deadline=None, derandomize=True)
@given(run=synthetic_runs())
def test_count_calls_no_handler_and_no_simulator_function(run):
    audit = recovery_audit.audit_sim_run(run.exp_inst, run.sim_run)

    def boom(*args, **kwargs):
        raise AssertionError("the Observer called the simulator")

    with pytest.MonkeyPatch.context() as m:
        m.setattr(sim, "run", boom)
        m.setattr(sim, "sample_event_stream", boom)
        row = observer.count(run.inst_sim, run.exp_inst, run.sim_run, audit)
    assert row["cx_events_handled"] == len(run.sim_run.event_log)


@pytest.mark.criteria("S10-R9.3")
def test_multi_game_counters_count_two_or_more_games_and_not_applicable_when_empty():
    base = dict(instance_seed=0, n_arriving=0, final_pairs=[])
    multi = make_run(
        events=[
            {"time_s": 1000, "kind": "cancel", "entity_id": "x", "per_game": (("a", 5, 4, 5, None),) * 3},
            {"time_s": 1010, "kind": "cancel", "entity_id": "y", "per_game": (("a", 5, 4, 5, None),)},
            {"time_s": 1020, "kind": "cancel", "entity_id": "z", "accepted": False,
             "per_game": (("a", 5, 4, 5, None),) * 2},
        ],
        **base,
    )
    _audit, row = _count(multi)
    assert row["cx_multi_game_records"] == 1 and row["cx_multi_game_games_listed"] == 3
    empty = make_run(events=[{"time_s": 1000, "kind": "cancel", "entity_id": "x"}], **base)
    _audit, row = _count(empty)
    assert row["cx_multi_game_records"] == observer.NOT_APPLICABLE
    assert row["cx_multi_game_games_listed"] == observer.NOT_APPLICABLE


@pytest.mark.criteria("S10-R9.5", "S10-R9.17")
def test_readded_cancelled_player_is_counted_and_is_a_must_be_zero_failure():
    from tests.s10.helpers.synthetic_simrun import _base_instance

    inst = _base_instance(0)
    pid, gid = inst.players[0].id, inst.games[0].id
    run = make_run(
        instance_seed=0,
        n_arriving=0,
        events=[
            {"time_s": 1000, "kind": "cancel", "entity_id": pid, "removed": [(pid, gid)]},
            {"time_s": 1100, "kind": "arrive_player", "entity_id": "q", "added": [(pid, gid)]},
        ],
        final_pairs=[(pid, gid)],
    )
    _audit, row = _count(run)
    assert row["cx_excl_pairs_examined"] == 1 and row["cx_excl_readded"] == 1
    assert observer.must_be_zero_failures(row)["cx_excl_readded"] == 1
    rules = OutcomeRules(FailureLog("r", "smoke"), experiment="S10D", stage="smoke")
    with pytest.raises(ConstraintStop) as stop:
        rules.check_counters(row, config_id="S10_BASE", method=C.METHOD_LR, seed=1300)
    assert stop.value.exit_code == C.EXIT_VIOLATION == 5
    (failure,) = rules.log.rows
    assert failure["failure_type"] == "constraint_violation"
    assert "cx_excl_readded" in failure["counter_values"] and "cx_excl_readded=1" in failure["description"]


@pytest.mark.criteria("S10-R9.17")
def test_check_counters_accepts_zero_and_not_applicable_values():
    rules = OutcomeRules(FailureLog("r", "smoke"), experiment="S10D", stage="smoke")
    row = {name: 0 for name in outputs.COUNTER_COLUMNS}
    row["cx_donor_failed"] = observer.NOT_APPLICABLE
    rules.check_counters(row, config_id="S10_BASE", method=C.METHOD_LR, seed=1300)
    assert rules.log.row_count == 0


@pytest.mark.criteria("S10-R9.4")
def test_injected_replay_mismatch_is_flagged_by_the_audit():
    from tests.s10.helpers.synthetic_simrun import _base_instance

    inst = _base_instance(0)
    pid, gid = inst.players[0].id, inst.games[0].id
    run = make_run(
        instance_seed=0,
        n_arriving=0,
        events=[{"time_s": 1000, "kind": "cancel", "entity_id": pid, "added": [(pid, gid)]}],
        final_pairs=[],  # the record adds a pair that the final assignment does not hold
    )
    audit = recovery_audit.audit_sim_run(run.exp_inst, run.sim_run)
    assert audit.event_replay_mismatch  # the outcome rules turn this into a stop (task 6, step 6)


@pytest.mark.criteria("S10-R9.1", "S10-R9.7", "S10-R9.8", "S10-R9.9")
@pytest.mark.parametrize("method", [C.METHOD_LR, C.METHOD_SG, C.METHOD_B3, C.METHOD_LQ])
def test_real_replications_have_zero_must_be_zero_counters(method):
    c = small_cell()
    for seed in (3, 7, 11):
        res = W.replication_worker({"cell": c, "seed": seed, "method": method, "config_id": c.config_id})
        audit = res.worker.info["recovery_audit"]
        exp_inst = _build_exp_instance(build_instance(c, seed), c.config)
        row = observer.count(observer.sim_instance(exp_inst, res.sim_run), exp_inst, res.sim_run, audit)
        assert observer.must_be_zero_failures(row) == {}, (method, seed, row)
        assert row["cx_events_handled"] == len(res.sim_run.event_log)
        assert row["cx_elig_checks"] == row["cx_state_pairs_sum"]
        assert row["cx_donor_checks"] == audit.donor_games_used


@pytest.mark.criteria("S10-R8.2")
def test_no_observer_or_shadow_function_runs_inside_the_timed_region(monkeypatch):
    """Spy: every Observer and Shadow_Pass entry point records its calls; the replication worker
    must make none, and ``sim.run`` (the Timed_Region) must see none. The spy is shown to work by
    a call made after the worker returned."""
    calls: list[tuple[str, bool]] = []
    in_region = {"on": False}
    real_run = sim.run

    def timed_run(*args, **kwargs):
        in_region["on"] = True
        try:
            return real_run(*args, **kwargs)
        finally:
            in_region["on"] = False

    def spy(module, name):
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            calls.append((f"{module.__name__}.{name}", in_region["on"]))
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    for name in ("count", "with_gamma_counters", "must_be_zero_failures", "sim_instance"):
        spy(observer, name)
    for name in ("shadow_run", "gamma_decision_counts", "compare_runs", "shadow_outcome"):
        spy(shadow_mod, name)
    monkeypatch.setattr(sim, "run", timed_run)

    c = small_cell()
    for method in (C.METHOD_LR, C.METHOD_SG):
        W.replication_worker({"cell": c, "seed": 5, "method": method, "config_id": c.config_id})
    assert calls == []

    observer.must_be_zero_failures({})  # the spy records a call made outside the region
    assert calls == [("evaluation.s10.observer.must_be_zero_failures", False)]
