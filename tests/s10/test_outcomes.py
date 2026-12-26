"""S10 task 6: outcome rules and failure log (R2.8, R2.9, R17.1 to R17.4, R17.9).

Each test drives ``OutcomeRules.apply`` with real worker results of the 60 x 4 fixture Cell on
Fixture_Seeds. The branches mirror ``evaluation/s9/runner.py`` lines 3797 to 3901.
"""
from __future__ import annotations

import dataclasses
import functools

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation.s9.runner import D38_STOP_THRESHOLD, EXIT_D38, EXIT_VIOLATION, _WorkerOutcome
from evaluation.s10 import constants as C
from evaluation.s10 import worker as W
from evaluation.s10.failures import (
    D38_STOP_THRESHOLD as S10_THRESHOLD,
    FAILURE_COLUMNS,
    FAILURE_TYPES,
    FailureLog,
)
from evaluation.s10.outcomes import (
    ConstraintStop,
    D38Stop,
    OutcomeRules,
    SeedCheckStop,
    SolverTraceMissingStop,
)
from tests.s10.helpers.fixtures import small_cell

SEED = 3
RUN_ID = "t-run"


@functools.lru_cache(maxsize=None)
def _result(method: str, seed: int = SEED):
    c = small_cell()
    return W.replication_worker({"cell": c, "seed": seed, "method": method, "config_id": c.config_id})


@functools.lru_cache(maxsize=None)
def _reference_hash(seed: int = SEED) -> str:
    return W.reference_worker({"cell": small_cell(), "seed": seed}).reference_event_stream_sha256


def _rules() -> OutcomeRules:
    return OutcomeRules(FailureLog(RUN_ID, "smoke"), experiment="S10D", stage="smoke")


def _apply(rules, outcome, method, seed=SEED, ref=None):
    return rules.apply(
        outcome,
        config_id=small_cell().config_id,
        method=method,
        seed=seed,
        run_id=RUN_ID,
        reference_hash=ref if ref is not None else _reference_hash(seed),
    )


def _with_worker(method, **changes):
    res = _result(method)
    worker = dataclasses.replace(res.worker, **changes)
    return _WorkerOutcome(result=dataclasses.replace(res, worker=worker))


def _with_info(method, **info_changes):
    res = _result(method)
    return _with_worker(method, info={**res.worker.info, **info_changes})


@pytest.mark.criteria("S10-R17.1")
def test_constants_match_s9_and_failure_columns_extend_s9():
    assert S10_THRESHOLD == D38_STOP_THRESHOLD == 20
    assert EXIT_D38 == C.EXIT_D38 == 10 and EXIT_VIOLATION == C.EXIT_VIOLATION == 5
    assert FAILURE_COLUMNS[-2:] == ("excluded_from_aggregates", "counter_values")
    with pytest.raises(ValueError):
        FailureLog().add(
            experiment="x", config_id="c", method="m", seed=1, failure_type="nope", description=""
        )


@pytest.mark.criteria("S10-R17.1", "S10-R17.2")
def test_published_replication_resets_the_d38_counter():
    rules = _rules()
    rules.log.consecutive_excluded = 7
    decision = _apply(rules, _WorkerOutcome(result=_result(C.METHOD_B1)), C.METHOD_B1)
    assert decision.published and decision.result is _result(C.METHOD_B1)
    assert rules.log.consecutive_excluded == 0 and rules.log.row_count == 0


@pytest.mark.criteria("S10-R17.1", "S10-R17.2")
@pytest.mark.parametrize("failure_type", ["timeout", "error"])
@pytest.mark.parametrize("method", [C.METHOD_B1, C.METHOD_ROLLING])
def test_timeout_and_worker_exception_are_excluded_and_counted(failure_type, method):
    rules = _rules()
    decision = _apply(rules, _WorkerOutcome(failure_type=failure_type, description="boom"), method)
    assert not decision.published and decision.failure_type == failure_type
    (row,) = rules.log.rows
    assert row["failure_type"] == failure_type and row["excluded_from_aggregates"] is True
    assert rules.log.consecutive_excluded == 1
    if method == C.METHOD_ROLLING:  # a traced method leaves a marker (runner lines 3790 to 3813)
        (marker,) = decision.solver_rows
        assert marker["reason"] == ("timeout" if failure_type == "timeout" else "worker_error")
        assert marker["applied"] is False and marker["method"] == method
    else:
        assert decision.solver_rows == []


@pytest.mark.criteria("S10-R17.1")
def test_worker_error_is_excluded_and_counted():
    rules = _rules()
    decision = _apply(rules, _with_worker(C.METHOD_B1, error="ValueError: bad"), C.METHOD_B1)
    assert decision.failure_type == "error"
    assert rules.log.rows[0]["description"] == "ValueError: bad"
    assert rules.log.consecutive_excluded == 1


@pytest.mark.criteria("S10-R17.9", "S10-R17.2")
def test_solver_failed_is_a_disclosed_failure_that_does_not_move_d38():
    rules = _rules()
    rules.log.consecutive_excluded = 4
    outcome = _with_info(C.METHOD_ROLLING, solver_failed=True, solver_n_failed=2, solver_n_solves=9)
    decision = _apply(rules, outcome, C.METHOD_ROLLING)
    assert decision.failure_type == "solver_failed" and not decision.published
    assert rules.log.consecutive_excluded == 4  # neither +1 nor reset
    (row,) = rules.log.rows
    assert row["failure_type"] == "solver_failed" and row["excluded_from_aggregates"] is True
    assert "2 of 9" in row["description"]
    assert len(decision.solver_rows) == len(_result(C.METHOD_ROLLING).worker.solver_trace)


@pytest.mark.criteria("S10-R17.3")
def test_evaluator_violation_stops_with_all_four_counts():
    rules = _rules()
    viol = {"ineligible": 1, "over_capacity": 0, "overlap": 2, "duplicate": 0}
    with pytest.raises(ConstraintStop) as err:
        _apply(rules, _with_worker(C.METHOD_B1, violations=viol), C.METHOD_B1)
    assert err.value.exit_code == C.EXIT_VIOLATION
    (row,) = rules.log.rows
    assert row["failure_type"] == "constraint_violation"
    assert (row["viol_ineligible"], row["viol_over_capacity"], row["viol_overlap"], row["viol_duplicate"]) == (
        1,
        0,
        2,
        0,
    )
    assert rules.log.consecutive_excluded == 0  # constraint failures never count toward D38


@pytest.mark.criteria("S10-R17.3")
def test_replay_mismatch_and_donor_failure_stop_with_exit_5():
    for key, value in (("event_replay_mismatch", True), ("donor_viability_failures", 2)):
        rules = _rules()
        with pytest.raises(ConstraintStop) as err:
            _apply(rules, _with_info(C.METHOD_LR, **{key: value}), C.METHOD_LR)
        assert err.value.exit_code == 5
        assert rules.log.rows[0]["failure_type"] == "constraint_violation"


@pytest.mark.criteria("S10-R2.8")
def test_stream_hash_differing_from_the_reference_stops_with_exit_6():
    rules = _rules()
    with pytest.raises(SeedCheckStop) as err:
        _apply(rules, _WorkerOutcome(result=_result(C.METHOD_B1)), C.METHOD_B1, ref="0" * 64)
    assert err.value.exit_code == C.EXIT_ANALYSIS == 6
    assert rules.log.rows[0]["failure_type"] == "stream_mismatch"


@pytest.mark.criteria("S10-R2.9")
def test_time_zero_hash_must_agree_among_lr_lq_and_rolling_only():
    rules = _rules()
    _apply(rules, _WorkerOutcome(result=_result(C.METHOD_LR)), C.METHOD_LR)
    _apply(rules, _WorkerOutcome(result=_result(C.METHOD_LQ)), C.METHOD_LQ)  # equal hash: passes
    _apply(rules, _WorkerOutcome(result=_result(C.METHOD_B1)), C.METHOD_B1)  # not in the set
    other = _with_info(C.METHOD_ROLLING, time_zero_raw_sha256="f" * 64)
    with pytest.raises(SeedCheckStop) as err:
        _apply(rules, other, C.METHOD_ROLLING)
    assert err.value.exit_code == 6
    assert rules.log.rows[0]["failure_type"] == "time_zero_mismatch"


@pytest.mark.criteria("S10-R17.1")
def test_traced_method_without_a_trace_stops_with_exit_6():
    rules = _rules()
    with pytest.raises(SolverTraceMissingStop) as err:
        _apply(rules, _with_worker(C.METHOD_ROLLING, solver_trace=None), C.METHOD_ROLLING)
    assert err.value.exit_code == 6


@pytest.mark.criteria("S10-R17.2")
def test_d38_stops_at_the_20th_consecutive_exclusion():
    rules = _rules()
    for i in range(19):
        _apply(rules, _WorkerOutcome(failure_type="timeout", description="t"), C.METHOD_B1, seed=100 + i)
    assert rules.log.consecutive_excluded == 19 and not rules.log.stop_required
    with pytest.raises(D38Stop) as err:
        _apply(rules, _WorkerOutcome(failure_type="error", description="e"), C.METHOD_B1, seed=200)
    assert err.value.exit_code == C.EXIT_D38 == 10
    assert rules.log.consecutive_excluded == 20 and rules.log.row_count == 20


@pytest.mark.criteria("S10-R17.4")
def test_instance_without_an_eligible_edge_is_published_not_failed():
    c = small_cell()
    c0 = dataclasses.replace(c, config=dataclasses.replace(c.config, radius_mi=1e-9))
    res = W.replication_worker({"cell": c0, "seed": SEED, "method": C.METHOD_LR, "config_id": c0.config_id})
    ref = W.reference_worker({"cell": c0, "seed": SEED})
    assert res.worker.info["n_edges"] == 0 and ref.instance.eligible_edges_initial == 0
    rules = _rules()
    decision = rules.apply(
        _WorkerOutcome(result=res),
        config_id=c0.config_id,
        method=C.METHOD_LR,
        seed=SEED,
        run_id=RUN_ID,
        reference_hash=ref.reference_event_stream_sha256,
    )
    assert decision.published and rules.log.row_count == 0


@pytest.mark.criteria("S10-R5.15", "S10-R17.1")
def test_reference_failure_writes_one_excluded_row_per_method():
    rules = _rules()
    n = rules.reference_failure(
        "S10_PL_UNIFORM",
        SEED,
        C.S10_METHOD_SET,
        "placement_rejection_limit: no accepted point in 1000 rounds",
    )
    assert n == len(C.S10_METHOD_SET) == rules.log.row_count
    assert {r["failure_type"] for r in rules.log.rows} == {"error"}
    assert all(r["description"].startswith("placement_rejection_limit") for r in rules.log.rows)
    assert rules.log.excluded_keys == {("S10_PL_UNIFORM", m, SEED) for m in C.S10_METHOD_SET}


@pytest.mark.criteria("S10-R9.17")
def test_must_be_zero_counter_failure_carries_the_counter_values():
    rules = _rules()
    with pytest.raises(ConstraintStop):
        rules.fail_constraint(
            "c", C.METHOD_LR, 1, "cx_excl_readded > 0", counter_values={"cx_excl_readded": 2}
        )
    assert rules.log.rows[0]["counter_values"] == '{"cx_excl_readded": 2}'


@pytest.mark.criteria("S10-R17.1")
def test_duplicate_failure_rows_are_not_added_twice():
    log = FailureLog(RUN_ID, "smoke")
    args = dict(experiment="S10D", config_id="c", method="m", seed=1, failure_type="timeout", description="")
    assert log.add(**args) is True and log.add(**args) is False
    assert log.row_count == 1 and log.consecutive_excluded == 1


@pytest.mark.criteria("S10-R10.2")
def test_shadow_failures_stay_in_aggregates():
    log = FailureLog(RUN_ID, "smoke")
    for t in ("shadow_mismatch", "shadow_timeout", "shadow_error"):
        log.add(experiment="S10D", config_id="c", method="m", seed=1, failure_type=t, description="")
    assert all(r["excluded_from_aggregates"] is False for r in log.rows)
    assert log.consecutive_excluded == 0 and log.excluded_keys == frozenset()
    assert set(FAILURE_TYPES) >= {"stream_mismatch", "time_zero_mismatch"}


# Feature: s10-robustness-v5, Property 16: Every planned Replication has one row or one failure
@pytest.mark.criteria("S10-R17.2", "S10-R2.6")
@settings(max_examples=100, deadline=None, derandomize=True)
@given(st.lists(st.sampled_from(["published", "timeout", "error", "solver_failed"]), min_size=1, max_size=60))
def test_property_one_row_or_one_failure_and_d38_stops_exactly_at_the_20th(sequence):
    """**Validates: Requirements 2.6, 17.2, 19.1**"""
    rules = _rules()
    streak = 0  # model: solver_failed leaves the streak alone, published resets it
    rows = failures = 0
    stopped_at = None
    for i, kind in enumerate(sequence):
        seed = 1000 + i  # one Replication per distinct seed
        if kind == "published":
            outcome = _WorkerOutcome(result=_result(C.METHOD_B1))
            streak = 0
        elif kind == "solver_failed":
            outcome = _with_info(C.METHOD_ROLLING, solver_failed=True, solver_n_failed=1, solver_n_solves=3)
        else:
            outcome = _WorkerOutcome(failure_type=kind, description="x")
            streak += 1
        method = C.METHOD_ROLLING if kind == "solver_failed" else C.METHOD_B1
        try:
            decision = rules.apply(
                outcome,
                config_id="c",
                method=method,
                seed=seed,
                run_id=RUN_ID,
                reference_hash=_reference_hash(SEED),  # the published result is the SEED stream's
            )
        except D38Stop:
            failures += 1
            stopped_at = i
            break
        rows += 1 if decision.published else 0
        failures += 0 if decision.published else 1
        assert rules.log.consecutive_excluded == streak
    assert rules.log.row_count == failures
    if stopped_at is None:
        assert streak < 20
    else:
        assert streak == 20 and sequence[stopped_at] in ("timeout", "error")
    assert rows + failures == (stopped_at + 1 if stopped_at is not None else len(sequence))
