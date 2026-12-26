# Feature: s2-research-engine, Property 28: Simulation determinism, pairing, and static limit
"""Property test: Simulation determinism, pairing, and the static limit.

**Property 28: Simulation determinism, pairing, and static limit.**

For any valid Instance, SimParams, seed, and Method: the pre-sampled event
stream is identical for every Method; two runs give identical event logs and
final assignments; and with p = 0 and λ = 0 the end-of-run Final_Assignment
equals the static ``match`` Final_Assignment.

What each requirement contributes to the assertions:

* **Req 11.13** -- "WHEN Proposed_Dynamic is run twice with the same Instance,
  Config, initial assignment, and event sequence, THE Proposed_Dynamic SHALL
  produce identical Raw_Assignments after every event and identical per-event
  records (determinism property)." The DETERMINISM block runs
  :func:`evaluation.simulator.run` twice on the same ``(inst, params, seed,
  method_id)`` and asserts the two :class:`~evaluation.simulator.SimRun` objects
  carry identical ``event_log`` tuples (so every per-event
  :class:`~engine.EventRecord`, including each one's added/removed pairs and
  recovery fields, is equal) and identical ``final_assignment`` frozensets. The
  per-event-record half is exactly the Req 11.13 guarantee for the Proposed
  handler; the same assertion holds for the baseline handlers it also covers.

* **Req 12.5** -- "WHEN the Simulator is run twice with the same seed, Instance,
  Config, and Method, THE Simulator SHALL produce event logs whose
  serializations are byte-identical once wall-clock runtime fields are
  excluded (determinism property)." The :class:`SimRun` event log carries no
  wall-clock runtime field (every field is derived from the pre-sampled stream
  and the handler), so plain tuple equality of the two logs is the "byte
  identical once runtime fields excluded" check. The DETERMINISM block asserts
  it directly.

* **Req 12.7** -- "THE Simulator SHALL sample the full event stream ... before
  any Method runs, independently of any Method's own use of randomness, and
  SHALL run every Method ... on that identical event stream for a given seed
  (paired design)." The PAIRING block pre-samples the stream once with
  :func:`~evaluation.simulator.sample_event_stream` -- a Method-independent call
  taking only ``(inst, params, seed)`` -- confirms a second identical call
  reproduces it exactly, and then runs several Methods (the B1-B4 baselines) on
  the same ``(inst, params, seed)``. For every Method it asserts the sequence of
  :class:`Event` values the Method actually consumed (``rec.event`` for each
  record in its ``event_log``) equals the pre-sampled stream's events (a prefix
  when a run stops early), proving every Method replays the one identical,
  Method-independent stream.

* **Req 12.6** -- "WHEN p = 0 and λ = 0, THE Simulator SHALL produce a
  Final_Assignment at the end of the run equal to the Final_Assignment the
  Method returns for the static Instance at simulated time 0." The STATIC LIMIT
  block builds SimParams with ``arrival_rate_per_min = 0`` and
  ``cancel_prob = 0``, confirms the pre-sampled stream is empty (no event can
  fire), runs the Simulator, and asserts the run's ``final_assignment`` equals
  the Method's static ``match`` Raw_Assignment (the starting assignment the
  dynamic handler would mutate -- unchanged here because no event fires).

Strategy. Valid Instances come from the Generator (:func:`generate`) over a
small ScenarioParams composite (mirroring the Stage 3/4 property tests), kept at
the low end of every range so each run is fast: a handful of games (so the clock
spans a bounded horizon) and a few dozen players. SimParams are drawn with a
bounded arrival rate, a positive horizon, and a cancellation probability in
[0, 1]; a dedicated zero-rate/zero-probability SimParams drives the static-limit
check. Methods are the B1-B4 baseline handlers (B5 has no streaming handler, and
the Proposed_Dynamic handler is covered by Property 26/27); the determinism and
static-limit guarantees are handler-agnostic, so the baselines exercise them
over many generated instances within the default profile's example budget.

**Validates: Requirements 11.13, 12.5, 12.6, 12.7**

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine import get_method
from evaluation.generator import (
    AVAILABILITY_PRESETS,
    KICKOFF_SLOT_LABELS,
    ScenarioParams,
    generate,
)
from evaluation.simulator import SimParams, run, sample_event_stream

_EPOCH_UTC = "2024-01-01T00:00:00Z"

# Baseline dynamic handlers exercised here. B5 has no streaming handler
# (Req 12.7) and the Proposed_Dynamic handler is covered by Properties 26/27;
# the determinism (Req 11.13, 12.5), pairing (Req 12.7), and static-limit
# (Req 12.6) guarantees are handler-agnostic, so the baselines suffice.
_METHOD_IDS = ("B1", "B2", "B3", "B4")

_FORMAT_TABLE = {
    "5aside": (3, 5),
    "7aside": (5, 7),
}


# --------------------------------------------------------------------------- #
# Generator strategy -- small valid Instances (mirrors stage4 _scenario)
# --------------------------------------------------------------------------- #
@st.composite
def _bbox(draw: st.DrawFn) -> tuple[float, float, float, float]:
    """A small valid bbox: lat in [-90, 90], lon in [-180, 180], min <= max."""
    min_lat = draw(st.floats(min_value=-60.0, max_value=59.0,
                             allow_nan=False, allow_infinity=False))
    min_lon = draw(st.floats(min_value=-120.0, max_value=119.0,
                             allow_nan=False, allow_infinity=False))
    lat_span = draw(st.floats(min_value=0.05, max_value=0.5,
                              allow_nan=False, allow_infinity=False))
    lon_span = draw(st.floats(min_value=0.05, max_value=0.5,
                              allow_nan=False, allow_infinity=False))
    return (min_lat, min_lon, min(90.0, min_lat + lat_span),
            min(180.0, min_lon + lon_span))


@st.composite
def _formats_and_mix(
    draw: st.DrawFn,
) -> tuple[dict[str, tuple[int, int]], dict[str, float]]:
    """A ``formats`` table and a compatible positive-weight ``format_mix``."""
    chosen = draw(
        st.lists(
            st.sampled_from(sorted(_FORMAT_TABLE)),
            min_size=1,
            max_size=len(_FORMAT_TABLE),
            unique=True,
        )
    )
    formats = {k: _FORMAT_TABLE[k] for k in chosen}
    mix = {
        k: draw(st.floats(min_value=0.1, max_value=10.0,
                          allow_nan=False, allow_infinity=False))
        for k in chosen
    }
    return formats, mix


@st.composite
def _scenario(draw: st.DrawFn) -> ScenarioParams:
    """A valid, small ScenarioParams; sizes kept low to bound run time."""
    formats, mix = draw(_formats_and_mix())
    return ScenarioParams(
        name=draw(st.sampled_from(["s_sim_a", "s_sim_b"])),
        n_players=draw(st.integers(min_value=10, max_value=40)),
        n_games=draw(st.integers(min_value=1, max_value=4)),
        bbox=draw(_bbox()),
        location=draw(st.sampled_from(["uniform", "clustered", "mixed"])),
        n_clusters=draw(st.integers(min_value=1, max_value=3)),
        cluster_sd_mi=draw(st.floats(min_value=0.1, max_value=3.0,
                                     allow_nan=False, allow_infinity=False)),
        mixed_uniform_frac=draw(st.floats(min_value=0.0, max_value=1.0,
                                          allow_nan=False, allow_infinity=False)),
        n_fields=draw(st.integers(min_value=1, max_value=3)),
        kickoff_slots=((draw(st.sampled_from(KICKOFF_SLOT_LABELS)), 1.0),),
        durations_min=draw(
            st.lists(st.integers(min_value=30, max_value=90), min_size=1,
                     max_size=2, unique=True).map(tuple)
        ),
        availability=draw(st.sampled_from(sorted(AVAILABILITY_PRESETS))),
        format_mix=mix,
        formats=formats,
        horizon_days=draw(st.integers(min_value=7, max_value=14)),
        epoch_utc=_EPOCH_UTC,
    )


# A SimParams with a bounded arrival rate, positive horizon, and p in [0, 1]
# (the dynamic-run case, exercising determinism + pairing over a full stream).
@st.composite
def _sim_params(draw: st.DrawFn) -> SimParams:
    """A valid SimParams for a dynamic run (λ >= 0, H > 0, p in [0, 1])."""
    return SimParams(
        arrival_rate_per_min=draw(st.floats(min_value=0.0, max_value=0.5,
                                            allow_nan=False, allow_infinity=False)),
        horizon_min=draw(st.floats(min_value=30.0, max_value=180.0,
                                   allow_nan=False, allow_infinity=False)),
        cancel_prob=draw(st.floats(min_value=0.0, max_value=1.0,
                                   allow_nan=False, allow_infinity=False)),
        cancel_time_dist="uniform",
    )


_SEEDS = st.integers(min_value=0, max_value=2**31 - 1)


# --------------------------------------------------------------------------- #
# DETERMINISM + PAIRING (Req 11.13, 12.5, 12.7)
# --------------------------------------------------------------------------- #
# Also validates Req 12.2: the Poisson arrivals and each arriving Player's
# attributes are pre-sampled from a numpy.random.Generator derived only from the
# Replication seed (and the instance/params). The determinism assertions below
# -- byte-identical streams for a fixed (inst, params, seed) across repeated
# calls -- are the observable consequence of that seed-only, Generator-based
# sampling.
@pytest.mark.criteria("11.13", "12.2", "12.5", "12.6", "12.7")
@given(seed=_SEEDS, params=_scenario(), sim_params=_sim_params(),
       method_id=st.sampled_from(_METHOD_IDS))
def test_simulation_determinism_and_pairing(
    seed: int, params: ScenarioParams, sim_params: SimParams, method_id: str
) -> None:
    """Two identical runs match; the stream is identical and Method-independent."""
    inst = generate(seed, params)

    # --- PAIRING (Req 12.7): the stream is pre-sampled, Method-independently, --
    # from (inst, params, seed) only; a second identical call reproduces it. ---
    stream_a = sample_event_stream(inst, sim_params, seed)
    stream_b = sample_event_stream(inst, sim_params, seed)
    assert stream_a.events == stream_b.events, (
        "sample_event_stream is not deterministic for a fixed (inst, params, seed)"
    )

    # --- DETERMINISM (Req 11.13, 12.5): two runs on identical inputs match. ---
    run_1 = run(inst, sim_params, seed, method_id)
    run_2 = run(inst, sim_params, seed, method_id)
    assert run_1.failure is None, f"{method_id} run failed: {run_1.failure}"
    assert run_2.failure is None, f"{method_id} rerun failed: {run_2.failure}"
    # Identical per-event records (every added/removed pair + recovery fields)
    # and identical end-of-run assignment (Req 11.13, 12.5).
    def _no_wall(log):
        # Req 12.5: wall-clock runtime fields are excluded from the comparison.
        return [__import__('dataclasses').replace(r, wall_s=0.0) for r in log]

    assert _no_wall(run_1.event_log) == _no_wall(run_2.event_log), (
        f"{method_id}: event logs differ between two identical runs"
    )
    assert run_1.final_assignment == run_2.final_assignment, (
        f"{method_id}: final assignments differ between two identical runs"
    )
    assert run_1.kickoff_formed == run_2.kickoff_formed
    assert run_1.origin_s == run_2.origin_s

    # --- PAIRING (Req 12.7): the Method replays exactly the pre-sampled stream.
    # The events the Method consumed (one record each) are the stream's events
    # (a prefix if the run stopped early -- but with a non-failing baseline it
    # processes them all).
    consumed = tuple(rec.event for rec in run_1.event_log)
    assert consumed == stream_a.events[: len(consumed)], (
        f"{method_id}: consumed events are not the pre-sampled stream"
    )


@pytest.mark.criteria("12.7")
@given(seed=_SEEDS, params=_scenario(), sim_params=_sim_params())
def test_event_stream_is_identical_across_methods(
    seed: int, params: ScenarioParams, sim_params: SimParams
) -> None:
    """Every Method replays the one identical, pre-sampled stream (Req 12.7).

    The paired design requires the stream to be independent of which Method runs.
    We pre-sample it once, then run all baseline Methods on the same
    ``(inst, params, seed)`` and assert each Method's consumed-event sequence
    equals the pre-sampled stream (a prefix only if a run stopped early).
    """
    inst = generate(seed, params)
    stream = sample_event_stream(inst, sim_params, seed)

    for method_id in _METHOD_IDS:
        result = run(inst, sim_params, seed, method_id)
        assert result.failure is None, (
            f"{method_id} run failed: {result.failure}"
        )
        consumed = tuple(rec.event for rec in result.event_log)
        assert consumed == stream.events[: len(consumed)], (
            f"{method_id}: did not replay the pre-sampled, Method-independent "
            f"stream"
        )


# --------------------------------------------------------------------------- #
# STATIC LIMIT (Req 12.6): λ = 0, p = 0 -> final == static match
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("12.6")
@given(seed=_SEEDS, params=_scenario(),
       horizon_min=st.floats(min_value=30.0, max_value=180.0,
                             allow_nan=False, allow_infinity=False),
       method_id=st.sampled_from(_METHOD_IDS))
def test_static_limit_lambda0_p0(
    seed: int, params: ScenarioParams, horizon_min: float, method_id: str
) -> None:
    """With λ = 0 and p = 0 no event fires, so the final equals the static match."""
    inst = generate(seed, params)
    sim_params = SimParams(
        arrival_rate_per_min=0.0,
        horizon_min=horizon_min,
        cancel_prob=0.0,
    )

    # No arrivals (λ = 0) and no cancellations (p = 0): the pre-sampled stream
    # must be empty, so nothing can change the starting assignment.
    stream = sample_event_stream(inst, sim_params, seed)
    assert stream.events == (), (
        "λ = 0 and p = 0 must yield an empty event stream"
    )

    result = run(inst, sim_params, seed, method_id)
    assert result.failure is None, f"{method_id} run failed: {result.failure}"

    # The static match at simulated time 0 is the starting Raw_Assignment; with
    # no event it is also the end-of-run Final_Assignment (Req 12.6).
    static = get_method(method_id)(inst.players, inst.games, inst.config)
    static_final = frozenset((pid, gid) for pid, gid in static.raw)
    assert result.final_assignment == static_final, (
        f"{method_id}: end-of-run final_assignment != static match "
        f"(extra={result.final_assignment - static_final!r}, "
        f"missing={static_final - result.final_assignment!r})"
    )
