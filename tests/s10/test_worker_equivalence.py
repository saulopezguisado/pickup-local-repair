"""S10 task 5: the replication, reference and shadow workers and the golden equivalence test.

Covers R2.7, R4.8, R8.1, R8.5, R10.1, R10.5 and the deferred Non_Timing_Column comparison of
R6.17 (Constant stream supplied through the substitution).
"""
from __future__ import annotations

import functools
import pickle

import pytest

from evaluation import simulator as sim
from evaluation.s9.recovery_audit import event_stream_sha256
from evaluation.s9.runner import dynamic_worker, run_one_worker
from evaluation.s10 import arrivals, substitution
from evaluation.s10 import constants as C
from evaluation.s10 import worker as W
from tests.s10.helpers.compare import sim_run_differences, worker_differences
from tests.s10.helpers.fixtures import baseline_cell, cell, small_cell

GOLDEN_SEEDS = tuple(range(10))  # Fixture_Seeds only (R2.5)
ALL_METHODS = (*C.S10_METHOD_SET, C.METHOD_GLOBAL_CP)


def _payload(c, seed, method):
    return {"cell": c, "seed": seed, "method": method, "config_id": c.config_id}


def _v4_payload(c, seed, method):
    return {
        "scenario": c.scenario,
        "config": c.config,
        "seed": seed,
        "method": method,
        "sim_params": c.sim_params,
        "config_id": c.config_id,
    }


@pytest.mark.criteria("S10-R8.1", "S10-R10.1", "S10-R2.7")
@pytest.mark.parametrize("method", ALL_METHODS)
def test_golden_equivalence_with_dynamic_worker_at_baseline(method):
    c = baseline_cell()
    for seed in GOLDEN_SEEDS:
        mine = W.replication_worker(_payload(c, seed, method))
        v4 = dynamic_worker(_v4_payload(c, seed, method))
        assert worker_differences(mine.worker, v4) == [], (method, seed)
        assert mine.worker.metrics["runtime_s"][0] >= 0.0
        assert mine.sim_run is not None and mine.sim_run.failure is None


@pytest.mark.criteria("S10-R8.1")
def test_worker_has_no_observer_or_shadow_code():
    import inspect

    src = inspect.getsource(W.replication_worker) + inspect.getsource(W._replicate)
    for banned in ("observer", "shadow", "Shadow", "Observer"):
        assert banned not in src


@pytest.mark.criteria("S10-R10.5", "S10-R4.8")
def test_per_replication_values_match_direct_computation():
    from engine import build_graph, evaluate

    c = baseline_cell()
    for method in (C.METHOD_LR, C.METHOD_ROLLING):
        res = W.replication_worker(_payload(c, 4, method))
        run = res.sim_run
        assert res.accepted_cancellations == sum(
            1 for r in run.event_log if r.event.kind == "cancel" and r.accepted
        )
        audit = res.worker.info["recovery_audit"]
        inst = W.build_instance(c, 4)
        exp = W._build_exp_instance(inst, c.config)
        ev = evaluate(exp, build_graph(exp), tuple(sorted(audit.time_zero_raw)))
        assert res.formed_count_t0 == ev.static_obj[0]
        assert res.formation_rate_t0 == ev.static_obj[0] / len(exp.games)
    assert res.solve_counts is not None and res.solve_counts["optimal"] > 0
    lr = W.replication_worker(_payload(c, 4, C.METHOD_LR))
    assert lr.solve_counts is None


@pytest.mark.criteria("S10-R2.7")
def test_reference_worker_hash_equals_every_method_hash():
    c = baseline_cell()
    ref = W.reference_worker({"cell": c, "seed": 5})
    assert ref.reference_event_stream_sha256 == ref.stream.reference_event_stream_sha256
    for method in C.CORE_METHOD_SET:
        res = W.replication_worker(_payload(c, 5, method))
        assert res.worker.info["recovery_audit"].event_stream_sha256 == ref.reference_event_stream_sha256
    assert ref.instance.field_count == c.field_count
    assert ref.stream.stream_builder == arrivals.BUILDER_FROZEN


@pytest.mark.criteria("S10-R6.17", "S10-R2.7")
def test_constant_substitution_changes_no_core_method_output():
    c = small_cell(C.BASELINE_CELL)
    for seed in GOLDEN_SEEDS:
        for method in C.CORE_METHOD_SET:
            plain = W._replicate(_payload(c, seed, method), None)
            subst = W._replicate(_payload(c, seed, method), arrivals.MODE_CONSTANT)
            assert subst.stream_substituted and not plain.stream_substituted
            assert sim_run_differences(plain.sim_run, subst.sim_run) == [], (method, seed)
            assert worker_differences(plain.worker, subst.worker) == [], (method, seed)
            assert sim.sample_event_stream is substitution.ORIGINAL_SAMPLER


@pytest.mark.criteria("S10-R6.16", "S10-R6.21")
@pytest.mark.parametrize("config_id", ["S10_AR_PEAK", "S10_AR_BURST"])
def test_arrival_cell_uses_s10_stream_and_restores_sampler(config_id):
    c = cell(config_id)
    res = W.replication_worker(_payload(c, 6, C.METHOD_LR))
    ref = W.reference_worker({"cell": c, "seed": 6})
    assert res.stream_substituted
    assert res.stream_builder == arrivals.BUILDER_NAMES[c.arrival_mode]
    assert res.worker.info["recovery_audit"].event_stream_sha256 == ref.reference_event_stream_sha256
    assert sim.sample_event_stream is substitution.ORIGINAL_SAMPLER


@pytest.mark.criteria("S10-R5.1")
def test_placement_cell_stream_hash_equals_baseline_reference():
    base = W.reference_worker({"cell": baseline_cell(), "seed": 7})
    for config_id in ("S10_PL_UNIFORM", "S10_PL_FIELD"):
        res = W.replication_worker(_payload(cell(config_id), 7, C.METHOD_LR))
        assert res.worker.info["recovery_audit"].event_stream_sha256 == base.reference_event_stream_sha256
        assert not res.stream_substituted


@pytest.mark.criteria("S10-R8.1", "S10-R8.5")
@pytest.mark.parametrize("config_id", ["S10_PL_FIELD", "S10_AR_BURST"])
def test_spawned_worker_returns_picklable_result(config_id):
    c = cell(config_id)
    out = run_one_worker(W.replication_worker, _payload(c, 8, C.METHOD_LR), timeout_s=300.0)
    assert out.failure_type is None, out.description
    res = out.result
    assert isinstance(res, W.S10WorkerResult)
    again = pickle.loads(pickle.dumps(res))
    assert sim_run_differences(res.sim_run, again.sim_run) == []
    local = W.replication_worker(_payload(c, 8, C.METHOD_LR))
    assert sim_run_differences(res.sim_run, local.sim_run) == []
    assert worker_differences(res.worker, local.worker) == []
    ref = run_one_worker(W.reference_worker, {"cell": c, "seed": 8}, timeout_s=300.0)
    assert ref.failure_type is None, ref.description
    assert ref.result.reference_event_stream_sha256 == res.worker.info["recovery_audit"].event_stream_sha256


@pytest.mark.criteria("S10-R5.11")
def test_placement_failure_is_reported_as_worker_error(monkeypatch):
    from tests.s10.test_placement import _NeverInside

    c = small_cell("S10_PL_UNIFORM")
    real = W.build_instance
    monkeypatch.setattr(W, "build_instance", functools.partial(real, region=_NeverInside()))
    out = run_one_worker(W.reference_worker, {"cell": c, "seed": 1}, timeout_s=300.0, in_process=True)
    assert out.failure_type == "error"
    assert out.description.startswith("PlacementRejectionError: placement_rejection_limit")


@pytest.mark.criteria("S10-R8.2")
def test_shadow_worker_delegates_and_refuses_a_non_gamma_cell():
    # task 7 replaced the stub: the body is evaluation.s10.shadow.shadow_run
    with pytest.raises(ValueError, match="no Shadow_Pass"):
        W.shadow_worker({"cell": small_cell(), "seed": 1, "method": C.METHOD_LR})
