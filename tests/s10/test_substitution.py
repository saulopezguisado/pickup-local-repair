"""S10 task 4: scoped substitution of the event-stream sampler (R6.16, R6.17, R6.21; Property 8)."""
from __future__ import annotations

import dataclasses
import functools

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation import simulator as sim
from evaluation.s10 import arrivals as A
from evaluation.s10 import constants as C
from evaluation.s10.placement import build_instance
from evaluation.s10.substitution import (
    ORIGINAL_SAMPLER,
    SubstitutionError,
    assert_original_in_place,
    substituted_event_stream,
)
from tests.s10.helpers.fixtures import cell, small_cell

PBT = settings(max_examples=100, deadline=None, derandomize=True)


class _Boom(Exception):
    pass


def _marker_builder(inst, params, seed):  # a distinct function object
    return ORIGINAL_SAMPLER(inst, params, seed)


# Feature: s10-robustness-v5, Property 8: The sampler substitution is scoped and always restored
@pytest.mark.criteria("S10-R6.16", "S10-R6.21")
@PBT
@given(mode=st.sampled_from([A.MODE_PEAK, A.MODE_BURSTY]), raises=st.booleans())
def test_property_8_substitution_is_scoped_and_restored(mode, raises):
    builder = A.builder_for_mode(mode)
    assert sim.sample_event_stream is ORIGINAL_SAMPLER
    try:
        with substituted_event_stream(builder):
            assert sim.sample_event_stream is builder
            if raises:
                raise _Boom()
    except _Boom:
        assert raises
    assert sim.sample_event_stream is ORIGINAL_SAMPLER
    assert_original_in_place()


@pytest.mark.criteria("S10-R6.21")
def test_substitution_refuses_when_original_is_not_in_place():
    sim.sample_event_stream = _marker_builder
    try:
        with pytest.raises(SubstitutionError):
            with substituted_event_stream(_marker_builder):
                pass
        with pytest.raises(SubstitutionError):
            assert_original_in_place()
    finally:
        sim.sample_event_stream = ORIGINAL_SAMPLER
    assert_original_in_place()


@pytest.mark.criteria("S10-R6.16")
def test_run_uses_the_substituted_builder_for_arrival_modes():
    c = small_cell("S10_AR_BURST")
    inst = build_instance(c, 3)
    params = dataclasses.replace(c.sim_params, arrival_rate_per_min=0.05)
    seen = []

    def spy(i, p, s):
        seen.append(s)
        return A.build_stream(i, p, s, mode=A.MODE_BURSTY)

    with substituted_event_stream(spy):
        run = sim.run(inst, params, 3, C.METHOD_B1)
    assert seen == [3]
    assert run.failure is None
    assert sim.sample_event_stream is ORIGINAL_SAMPLER


@pytest.mark.criteria("S10-R6.21")
def test_no_other_cell_applies_the_substitution():
    users = [cid for cid in C.CELL_IDS if A.cell_uses_substitution(cell(cid))]
    assert users == ["S10_AR_PEAK", "S10_AR_BURST"]
    for cid in C.CELL_IDS:
        if cid not in users:
            assert cell(cid).arrival_mode == "constant"
    with pytest.raises(ValueError):
        A.builder_for_mode(A.MODE_CONSTANT)


def _comparable(run):
    log = tuple(dataclasses.replace(r, wall_s=0.0) for r in run.event_log)
    return log, tuple(sorted(run.kickoff_formed.items())), run.final_assignment, run.failure


@pytest.mark.criteria("S10-R6.17")
def test_constant_substitution_leaves_core_method_runs_unchanged_on_10_fixture_seeds():
    # Event log (without wall_s), kickoff status and final assignment are compared here; the
    # Non_Timing_Columns are compared by the worker golden test of task 5.
    c = small_cell()
    params = dataclasses.replace(c.sim_params, arrival_rate_per_min=0.05)
    constant = functools.partial(A.build_stream, mode=A.MODE_CONSTANT)
    for seed in range(10):
        inst = build_instance(c, seed)
        for method in C.CORE_METHOD_SET:
            plain = sim.run(inst, params, seed, method)
            with substituted_event_stream(constant):
                swapped = sim.run(inst, params, seed, method)
            assert _comparable(plain) == _comparable(swapped), (seed, method)
        assert sim.sample_event_stream is ORIGINAL_SAMPLER
