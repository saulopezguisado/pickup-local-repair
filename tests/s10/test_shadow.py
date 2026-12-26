"""S10 task 7: the Shadow_Pass and the gamma-decision Counter (R9.10 to R9.13; Property 12).

The real-run examples use the 60 x 4 fixture shrunk from a Gamma_Cell on Fixture_Seeds.
"""
from __future__ import annotations

import dataclasses
import functools

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engine.methods import proposed_dynamic as pd
from evaluation.s9.runner import run_one_worker
from evaluation.s10 import constants as C
from evaluation.s10 import observer, shadow
from evaluation.s10 import worker as W
from evaluation.s10.failures import FailureLog
from evaluation.s10.outcomes import OutcomeRules
from tests.s10.helpers.fixtures import small_cell

GAMMA_METHODS = (C.METHOD_LR, C.METHOD_SG)


def _gamma_cell(config_id: str = "S10_GAM200", gamma: float | None = None):
    c = small_cell(config_id)
    if gamma is not None:
        c = dataclasses.replace(c, config=dataclasses.replace(c.config, gamma=gamma))
    return c


def _payload(c, seed, method):
    return {"cell": c, "seed": seed, "method": method, "config_id": c.config_id}


@functools.lru_cache(maxsize=None)
def _timed_and_shadow(config_id: str, seed: int, method: str):
    c = _gamma_cell(config_id)
    timed = W.replication_worker(_payload(c, seed, method))
    shd = shadow.shadow_run(_payload(c, seed, method))
    return timed, shd


def _naive_count(records):
    """Direct statement of R9.10: sort by (-rescored, pid) and compare the first player."""
    out = {"sc": 0, "dc": 0, "sa": 0, "da": 0}
    for is_arrival, gamma, cands in records:
        rescored = sorted(
            ((-(s + (gamma if d is None else 2 * gamma)), p) for s, p, d in cands),
        )
        key = "a" if is_arrival else "c"
        out["s" + key] += 1
        if rescored[0][1] != cands[0][1]:
            out["d" + key] += 1
    return out


@st.composite
def candidate_records(draw):
    gamma = draw(st.sampled_from([0.0, 0.05, 0.1, 0.5, 1.0, 2.0]))
    records = []
    for _ in range(draw(st.integers(0, 8))):
        n = draw(st.integers(1, 6))
        pids = draw(st.lists(st.integers(0, 50), min_size=n, max_size=n, unique=True))
        cands = []
        for pid in pids:
            donor = draw(st.sampled_from([None, "g1", "g2"]))
            # scores of case (a) and (b) as the handler builds them, from one base score
            base = draw(st.integers(-8, 8)) / 4.0
            cands.append((base - (gamma if donor is None else 2 * gamma), f"p{pid:03d}", donor))
        cands.sort(key=lambda c: (-c[0], c[1]))
        records.append((draw(st.booleans()), gamma, tuple(cands)))
    return gamma, records


# Feature: s10-robustness-v5, Property 12: gamma-decision Counter is the rescoring count and is zero at gamma = 0
@pytest.mark.criteria("S10-R9.10", "S10-R9.11")
@settings(max_examples=100, deadline=None, derandomize=True)
@given(candidate_records())
def test_gamma_decision_counter_is_the_rescoring_count(case):
    gamma, records = case
    got = shadow.gamma_decision_counts(records)
    want = _naive_count(records)
    assert got == {
        "cx_gamma_sel_cancel": want["sc"],
        "cx_gamma_dec_cancel": want["dc"],
        "cx_gamma_sel_arrival": want["sa"],
        "cx_gamma_dec_arrival": want["da"],
    }
    assert set(got) == set(observer.GAMMA_COUNTERS)
    if gamma == 0.0:
        assert got["cx_gamma_dec_cancel"] == got["cx_gamma_dec_arrival"] == 0


@pytest.mark.criteria("S10-R9.10")
def test_a_known_list_changes_its_first_candidate_when_rescored():
    gamma = 0.25
    # Rescored at gamma = 0: p1 (case (a)) 0.10 + 0.25 = 0.35, p2 (case (b)) 0.05 + 0.50 = 0.55.
    # The case (b) candidate wins without the penalty, so the decision changes.
    flips = [(False, gamma, ((0.1, "p1", None), (0.05, "p2", "g1")))]
    got = shadow.gamma_decision_counts(flips)
    assert got["cx_gamma_sel_cancel"] == 1 and got["cx_gamma_dec_cancel"] == 1
    assert got["cx_gamma_sel_arrival"] == got["cx_gamma_dec_arrival"] == 0
    # Rescored: p1 (case (b)) 0.30 + 0.50 = 0.80 against p2 (case (a)) 0.10 + 0.25 = 0.35.
    # The first candidate stays first, so the decision is unchanged; the same list after an
    # arrival is counted in the arrival columns.
    keeps = [(True, gamma, ((0.3, "p1", "g1"), (0.1, "p2", None)))]
    got = shadow.gamma_decision_counts(keeps)
    assert got["cx_gamma_sel_arrival"] == 1 and got["cx_gamma_dec_arrival"] == 0
    assert got["cx_gamma_sel_cancel"] == got["cx_gamma_dec_cancel"] == 0


@pytest.mark.criteria("S10-R9.10")
def test_shadow_applies_only_to_gamma_cells_and_lr_and_sg():
    assert shadow.shadow_applies(_gamma_cell(), C.METHOD_LR)
    assert shadow.shadow_applies(_gamma_cell(), C.METHOD_SG)
    assert not shadow.shadow_applies(_gamma_cell(), C.METHOD_B3)
    assert not shadow.shadow_applies(small_cell(), C.METHOD_LR)
    with pytest.raises(ValueError, match="no Shadow_Pass"):
        shadow.shadow_run(_payload(small_cell(), 1, C.METHOD_LR))


@pytest.mark.criteria("S10-R9.12", "S10-R9.13")
@pytest.mark.parametrize("method", GAMMA_METHODS)
@pytest.mark.parametrize("seed", [2, 5, 8, 13])
def test_shadow_run_equals_the_timed_run_and_restores_the_handler(method, seed):
    original = pd.ProposedDynamicHandler._candidates
    timed, shd = _timed_and_shadow("S10_GAM200", seed, method)
    assert pd.ProposedDynamicHandler._candidates is original
    assert shadow.compare_runs(timed.sim_run, shd.sim_run) == []
    outcome = shadow.shadow_outcome(timed.sim_run, shd)
    assert outcome.identical and outcome.shadow_status == "identical"
    assert set(outcome.counters) == set(observer.GAMMA_COUNTERS)
    c = outcome.counters
    assert c["cx_gamma_dec_cancel"] <= c["cx_gamma_sel_cancel"]
    assert c["cx_gamma_dec_arrival"] <= c["cx_gamma_sel_arrival"]
    assert c["cx_gamma_sel_cancel"] == sum(
        len(r.added) for r in timed.sim_run.event_log if r.event.kind == "cancel"
    )


@pytest.mark.criteria("S10-R9.10", "S10-R9.11")
def test_some_fixture_replication_makes_selections_and_gamma_counters_use_the_cell_gamma():
    total_sel = 0
    for seed in range(0, 24):
        c = _gamma_cell()
        shd = shadow.shadow_run(_payload(c, seed, C.METHOD_LR))
        assert all(abs(gamma - c.config.gamma) < 1e-12 for _a, gamma, _l in shd.records)
        total_sel += len(shd.records)
    assert total_sel > 0


@pytest.mark.criteria("S10-R9.10")
def test_gamma_zero_gives_zero_decisions_on_real_runs():
    c = _gamma_cell(gamma=0.0)
    total = 0
    for seed in range(0, 12):
        shd = shadow.shadow_run(_payload(c, seed, C.METHOD_LR))
        counts = shadow.gamma_decision_counts(shd.records)
        total += counts["cx_gamma_sel_cancel"] + counts["cx_gamma_sel_arrival"]
        assert counts["cx_gamma_dec_cancel"] == counts["cx_gamma_dec_arrival"] == 0
    assert total > 0  # the zero is not because no selection was made


@pytest.mark.criteria("S10-R9.13")
def test_injected_shadow_mismatch_withholds_the_gamma_counters_only():
    timed, shd = _timed_and_shadow("S10_GAM200", 5, C.METHOD_LR)
    bad_final = frozenset(shd.sim_run.final_assignment) | {("zz", "zz")}
    bad = dataclasses.replace(shd, sim_run=dataclasses.replace(shd.sim_run, final_assignment=bad_final))
    outcome = shadow.shadow_outcome(timed.sim_run, bad)
    assert outcome.status == "shadow_mismatch" and outcome.shadow_status == "not_published"
    assert outcome.differences == ["final_assignment"]
    assert all(v == observer.NOT_PUBLISHED for v in outcome.counters.values())

    log = list(shd.sim_run.event_log)
    if log:
        changed = dataclasses.replace(log[0], churn=log[0].churn + 1)
        bad2 = dataclasses.replace(
            shd, sim_run=dataclasses.replace(shd.sim_run, event_log=tuple([changed, *log[1:]]))
        )
        assert shadow.shadow_outcome(timed.sim_run, bad2).differences == ["event_log[0].churn"]
        # wall_s alone is not a difference
        same = dataclasses.replace(log[0], wall_s=log[0].wall_s + 1.0)
        ok = dataclasses.replace(
            shd, sim_run=dataclasses.replace(shd.sim_run, event_log=tuple([same, *log[1:]]))
        )
        assert shadow.compare_runs(timed.sim_run, ok.sim_run) == []

    # a wrong selection count is a mismatch too (cross-check with the added pairs)
    short = dataclasses.replace(shd, records=())
    cancel_added = sum(len(r.added) for r in timed.sim_run.event_log if r.event.kind == "cancel")
    assert (shadow.shadow_outcome(timed.sim_run, short).status == "shadow_mismatch") is (cancel_added > 0)


@pytest.mark.criteria("S10-R9.13", "S10-R17.1")
def test_shadow_failures_are_logged_without_excluding_the_timed_row_or_moving_d38():
    rules = OutcomeRules(FailureLog("r", "pilot"), experiment="S10D", stage="pilot")
    for failure_type in ("shadow_mismatch", "shadow_timeout", "shadow_error"):
        assert rules.shadow_failure(
            config_id="S10_GAM100", method=C.METHOD_LR, seed=1300, failure_type=failure_type,
            description="x",
        )
    assert rules.log.row_count == 3
    assert rules.log.consecutive_excluded == 0 and not rules.log.stop_required
    assert rules.log.excluded_keys == frozenset()
    with pytest.raises(ValueError):
        rules.shadow_failure(
            config_id="S10_GAM100", method=C.METHOD_LR, seed=1300, failure_type="error", description="x"
        )


@pytest.mark.criteria("S10-R9.12")
def test_shadow_runs_in_its_own_process_and_pickles_back():
    c = _gamma_cell()
    timed = W.replication_worker(_payload(c, 5, C.METHOD_LR))
    out = run_one_worker(W.shadow_worker, _payload(c, 5, C.METHOD_LR), timeout_s=300.0)
    assert out.failure_type is None, out.description
    assert shadow.shadow_outcome(timed.sim_run, out.result).identical
    # the parent process never substituted anything
    assert pd.ProposedDynamicHandler._candidates.__name__ == "_candidates"
