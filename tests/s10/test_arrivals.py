"""S10 task 4: arrival builders (R6.2 to R6.15, R6.19) and stream descriptors (R6.18, Property 10)."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from hypothesis import given, settings

from evaluation import simulator as sim
from evaluation.s10 import arrivals as A
from evaluation.s10 import constants as C
from evaluation.s10.descriptors import stream_descriptors
from evaluation.s10.placement import build_instance
from evaluation.s10.substitution import ORIGINAL_SAMPLER
from evaluation.s9.recovery_audit import event_stream_sha256
from tests.s10.helpers.fixtures import baseline_cell, cell, fixture_seeds, small_cell

PBT = settings(max_examples=100, deadline=None, derandomize=True)
MODES = (A.MODE_PEAK, A.MODE_BURSTY)


def _params():
    return baseline_cell().sim_params


# Feature: s10-robustness-v5, Property 4: Constant mode reproduces the frozen stream
@pytest.mark.criteria("S10-R6.15")
@PBT
@given(seed=fixture_seeds)
def test_property_4_constant_mode_reproduces_frozen_stream(seed):
    c = small_cell()
    inst = build_instance(c, seed)
    mine = A.build_stream(inst, c.sim_params, seed, mode=A.MODE_CONSTANT)
    frozen = ORIGINAL_SAMPLER(inst, c.sim_params, seed)
    assert event_stream_sha256(mine.events) == event_stream_sha256(frozen.events)
    assert mine.origin_s == frozen.origin_s and mine.latest_kickoff_s == frozen.latest_kickoff_s
    assert mine.arriving_players == frozen.arriving_players


@pytest.mark.criteria("S10-R6.15")
def test_constant_mode_hash_equals_frozen_on_100_fixture_seeds_at_baseline():
    c = baseline_cell()
    for seed in range(100):
        inst = build_instance(c, seed)
        mine = A.build_stream(inst, c.sim_params, seed, mode=A.MODE_CONSTANT)
        frozen = ORIGINAL_SAMPLER(inst, c.sim_params, seed)
        assert event_stream_sha256(mine.events) == event_stream_sha256(frozen.events), seed


# Feature: s10-robustness-v5, Property 5: Arrival-mode streams keep the frozen attribute and cancellation streams
@pytest.mark.criteria("S10-R6.6", "S10-R6.9", "S10-R6.10", "S10-R6.11", "S10-R6.13", "S10-R6.14")
@pytest.mark.parametrize("mode", MODES)
@PBT
@given(seed=fixture_seeds)
def test_property_5_attribute_and_cancellation_streams_are_frozen(mode, seed):
    c = small_cell()
    params = dataclasses.replace(c.sim_params, arrival_rate_per_min=0.05)  # more arrivals per example
    inst = build_instance(c, seed)
    stream = A.build_stream(inst, params, seed, mode=mode)
    again = A.build_stream(inst, params, seed, mode=mode)
    assert stream == again  # deterministic

    # Integer seconds inside [origin, latest kickoff).
    arrivals = [e for e in stream.events if e.kind == "arrive_player"]
    for e in arrivals:
        assert isinstance(e.time_s, int)
        assert stream.origin_s <= e.time_s < stream.latest_kickoff_s

    # The k-th retained arrival's attributes equal the frozen attribute draw sequence.
    _ss_arr, ss_attr, _ss_cancel = np.random.SeedSequence(seed).spawn(3)
    rng_attr = np.random.default_rng(ss_attr)
    scenario, avail = sim._scenario_from_metadata(inst)
    expected = []
    for e in sorted(arrivals, key=lambda ev: ev.entity_id):
        ap = stream.arriving_players[e.entity_id]
        expected.append(
            sim._sample_arriving_player(
                rng_attr, e.entity_id, scenario.bbox, avail, e.time_s, stream.origin_s,
                stream.latest_kickoff_s,
            )
        )
    got = [stream.arriving_players[e.entity_id].player for e in sorted(arrivals, key=lambda ev: ev.entity_id)]
    assert got == expected

    # Initial players' cancellation decisions and times equal the Constant stream's.
    const = A.build_stream(inst, params, seed, mode=A.MODE_CONSTANT)
    initial = {p.id for p in inst.players}

    def initial_cancels(s):
        return sorted((e.time_s, e.entity_id) for e in s.events if e.kind == "cancel" and e.entity_id in initial)

    assert initial_cancels(stream) == initial_cancels(const)


# Feature: s10-robustness-v5, Property 6: Peak-hour rate integrates to Expected_Arrivals and thinning uses the dominating stream
@pytest.mark.criteria("S10-R6.2", "S10-R6.3", "S10-R6.4")
@PBT
@given(seed=fixture_seeds)
def test_property_6_peak_rate_integral_and_thinning(seed):
    c = small_cell()
    inst = build_instance(c, seed)
    params = c.sim_params
    target = A.expected_arrivals(inst, params)
    assert math.isclose(A.peak_rate_integral(inst, params), target, rel_tol=1e-9)
    kick_min = A.kickoff_minutes(inst, params)
    cc = A.peak_scale(inst, params)
    for t in (0.0, 17.3, 120.0, 190.0, 250.5):
        assert A.peak_rate(inst, params, t) == pytest.approx(cc * np.count_nonzero((kick_min > t) & (kick_min <= t + 120.0)))
    accepted, candidates = A.peak_hour_minutes(inst, params, seed)
    assert set(accepted) <= set(candidates)
    assert all(0.0 <= t < A.run_window_min(inst, params) for t in candidates)


@pytest.mark.criteria("S10-R6.3")
def test_peak_integral_equals_expected_arrivals_on_every_baseline_fixture():
    c = baseline_cell()
    for seed in range(20):
        inst = build_instance(c, seed)
        assert math.isclose(
            A.peak_rate_integral(inst, c.sim_params), A.expected_arrivals(inst, c.sim_params), rel_tol=1e-9
        )


# Feature: s10-robustness-v5, Property 7: Bursty structure and truncation bound
@pytest.mark.criteria("S10-R6.5", "S10-R6.7")
@PBT
@given(seed=fixture_seeds)
def test_property_7_bursty_structure_and_truncation_bound(seed):
    c = small_cell()
    inst = build_instance(c, seed)
    params = dataclasses.replace(c.sim_params, arrival_rate_per_min=0.05)
    members, starts = A.bursty_minutes(inst, params, seed)
    assert members == sorted(members)
    assert len(members) >= len(starts)
    for s in starts:
        # every burst has at least one member, within the 10 minutes after its start
        assert any(0.0 <= m - s <= A.BURST_SPREAD_MIN for m in members)
    for m in members:
        assert any(0.0 <= m - s <= A.BURST_SPREAD_MIN for s in starts)
    lam = params.arrival_rate_per_min
    trunc = A.expected_bursty_truncation(inst, params)
    assert trunc <= lam * 10.0
    # direct integration of the closed form: E[lost] = lam * integral over burst starts of P(member >= W)
    w = A.run_window_min(inst, params)
    grid = np.linspace(max(0.0, w - 10.0), w, 200001)
    integrand = np.clip((grid + 10.0 - w) / 10.0, 0.0, 1.0)
    direct = lam * float(np.trapezoid(integrand, grid))
    assert trunc == pytest.approx(direct, rel=1e-6)


@pytest.mark.criteria("S10-R6.7")
def test_bursty_truncation_bound_on_baseline_fixtures():
    c = baseline_cell()
    for seed in range(20):
        inst = build_instance(c, seed)
        lam = c.sim_params.arrival_rate_per_min
        trunc = A.expected_bursty_truncation(inst, c.sim_params)
        assert trunc <= lam * 10.0
        assert trunc == pytest.approx(lam * 5.0)


@pytest.mark.criteria("S10-R6.8")
@pytest.mark.parametrize("mode", (A.MODE_CONSTANT, A.MODE_PEAK, A.MODE_BURSTY))
def test_mean_realised_arrivals_within_four_standard_errors(mode):
    # Fixture_Seeds are 0 to 999, so 2,000 independent streams need two Fixture_Seed instances
    # (instance seeds 0 and 1, each with stream seeds 0 to 999). Each count is compared with its
    # own instance's target and the 2,000 residuals are tested together (decision log T4-D1).
    c = baseline_cell()
    residuals = []
    for inst_seed in (0, 1):
        inst = build_instance(c, inst_seed)
        params = c.sim_params
        target = A.expected_arrivals(inst, params)
        if mode == A.MODE_BURSTY:
            target -= A.expected_bursty_truncation(inst, params)
        for seed in range(1000):
            n = len(A.build_stream(inst, params, seed, mode=mode).arriving_players)
            residuals.append(n - target)
    res = np.array(residuals, dtype=float)
    assert res.size == 2000
    se = res.std(ddof=1) / math.sqrt(res.size)
    assert abs(res.mean()) <= 4.0 * se, (mode, res.mean(), se)


@pytest.mark.criteria("S10-R6.19")
def test_arrival_constants_fixed_for_v1():
    assert (A.PEAK_WINDOW_MIN, A.BURST_MEAN, A.BURST_SPREAD_MIN) == (120, 5, 10)
    assert C.ARRIVAL_STREAM_TAG == 0x53314152


@pytest.mark.criteria("S10-R6.1")
def test_only_the_two_arrival_cells_use_the_s10_builder():
    users = [cid for cid in C.CELL_IDS if A.cell_uses_substitution(cell(cid))]
    assert users == ["S10_AR_PEAK", "S10_AR_BURST"]


# Feature: s10-robustness-v5, Property 10: Instance and stream descriptors equal direct computation (stream part)
@pytest.mark.criteria("S10-R6.18", "S10-R7.3")
@pytest.mark.parametrize("cid", ["S10_BASE", "S10_AR_PEAK", "S10_AR_BURST"])
@PBT
@given(seed=fixture_seeds)
def test_property_10_stream_descriptors_equal_direct_computation(cid, seed):
    c = small_cell(cid)
    inst = build_instance(c, seed)
    desc, stream = stream_descriptors(c, inst, seed)
    kick = sim._kickoff_seconds(inst)
    origin = sim._origin_s(inst, c.sim_params)
    w = (max(kick.values()) - origin) / 60.0
    assert desc.expected_arrivals == pytest.approx(c.sim_params.arrival_rate_per_min * w)
    assert desc.realised_arrivals == sum(1 for e in stream.events if e.kind == "arrive_player")
    assert desc.realised_cancellations == sum(1 for e in stream.events if e.kind == "cancel")
    assert desc.reference_event_stream_sha256 == event_stream_sha256(stream.events)
    assert desc.shock_added_cancellations == "not_applicable"
    assert desc.stream_builder == A.BUILDER_NAMES[c.arrival_mode]
    assert desc.stream_build_s >= 0.0
