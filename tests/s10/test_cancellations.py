"""S10 task 4: cancellation patterns through the frozen sampler (R7) and stream hash of placement Cells (R5.3)."""
from __future__ import annotations

import dataclasses

import pytest
from hypothesis import given, settings

from evaluation.s10 import arrivals as A
from evaluation.s10 import constants as C
from evaluation.s10.descriptors import count_cancel_events, stream_descriptors
from evaluation.s10.placement import build_instance
from evaluation.s10.substitution import ORIGINAL_SAMPLER
from tests.s10.helpers.fixtures import cell, fixture_seeds, small_cell

PBT = settings(max_examples=100, deadline=None, derandomize=True)


def _cancelling(stream) -> set:
    return {e.entity_id for e in stream.events if e.kind == "cancel"}


@pytest.mark.criteria("S10-R7.1", "S10-R7.2")
def test_cancellation_cells_use_the_frozen_sampler_with_the_documented_parameters():
    ko = cell("S10_CX_NEARKO")
    rho = cell("S10_CX_RHO050")
    base = cell(C.BASELINE_CELL)
    assert ko.sim_params == dataclasses.replace(base.sim_params, cancel_time_dist="near_kickoff")
    assert rho.sim_params == dataclasses.replace(base.sim_params, correlation_rho=0.5)
    for c in (ko, rho):
        assert not A.cell_uses_substitution(c)
        inst = build_instance(c, 5)
        stream, builder, _ = A.cell_stream(c, inst, 5)
        assert builder == A.BUILDER_FROZEN
        frozen = ORIGINAL_SAMPLER(inst, c.sim_params, 5)
        assert stream == frozen


# Feature: s10-robustness-v5, Property 9: Correlated cancellations only add cancelling players
@pytest.mark.criteria("S10-R7.4", "S10-R7.5")
@PBT
@given(seed=fixture_seeds)
def test_property_9_correlated_cancellations_only_add_players(seed):
    c = small_cell("S10_CX_RHO050")
    inst = build_instance(c, seed)
    with_shock = ORIGINAL_SAMPLER(inst, c.sim_params, seed)
    without = ORIGINAL_SAMPLER(inst, dataclasses.replace(c.sim_params, correlation_rho=0.0), seed)
    assert _cancelling(without) <= _cancelling(with_shock)
    desc, stream = stream_descriptors(c, inst, seed)
    assert stream == with_shock
    assert desc.shock_added_cancellations == len(_cancelling(with_shock)) - len(_cancelling(without))
    assert desc.shock_added_cancellations >= 0
    assert desc.realised_cancellations == count_cancel_events(with_shock)


@pytest.mark.criteria("S10-R7.4")
def test_shock_added_cancellations_are_positive_on_average_at_baseline_size():
    c = cell("S10_CX_RHO050")
    added = []
    for seed in range(10):
        inst = build_instance(c, seed)
        desc, _ = stream_descriptors(c, inst, seed)
        added.append(desc.shock_added_cancellations)
    assert all(isinstance(a, int) and a >= 0 for a in added)
    assert sum(added) / len(added) > 0


@pytest.mark.criteria("S10-R7.4")
def test_shock_added_is_not_applicable_outside_the_rho_cell():
    for cid in ("S10_BASE", "S10_CX_NEARKO", "S10_AR_PEAK"):
        c = small_cell(cid)
        desc, _ = stream_descriptors(c, build_instance(c, 2), 2)
        assert desc.shock_added_cancellations == "not_applicable"


@pytest.mark.criteria("S10-R5.3")
@pytest.mark.parametrize("cid", ["S10_PL_UNIFORM", "S10_PL_FIELD"])
def test_placement_cells_share_the_baseline_reference_stream_hash(cid):
    base, over = cell(C.BASELINE_CELL), cell(cid)
    for seed in range(10):
        d0, _ = stream_descriptors(base, build_instance(base, seed), seed)
        d1, _ = stream_descriptors(over, build_instance(over, seed), seed)
        assert d0.reference_event_stream_sha256 == d1.reference_event_stream_sha256, seed
