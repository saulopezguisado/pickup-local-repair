# Feature: s2-research-engine, Property 18: Generator metadata round trip
"""Property test for the Generator metadata round trip (Req 7.9, 7.13).

**Property 18: Generator metadata round trip.**

For a Hypothesis strategy over ``(seed, ScenarioParams)`` pairs (deliberately
small/fast, exercising every location distribution, both availability-preset and
explicit ``AvailParams`` branches, multiple formats with per-format L/U, and
weighted kickoff slots) this test asserts, for each generated ``(seed, params)``:

(a) **Req 7.9 — full parameter set in metadata.** ``generate(seed,
    params).metadata`` records the seed, scenario name, and every distribution
    parameter used: the location distribution and its parameters, the bounding
    region, the field count, the kickoff slots and weights, the duration set,
    the availability preset and its parameters, the format mix, and the
    per-format Lⱼ/Uⱼ. The test checks these key fields are present and equal to
    the inputs.

(b) **Req 7.13 — metadata round trip.** ``seed2, params2 =
    params_from_metadata(inst.metadata)`` reconstructs ``(seed, params)`` such
    that ``seed2 == seed`` and ``dumps(generate(seed2, params2))`` is
    byte-identical to ``dumps(inst)``. Regenerating from the stored metadata
    reproduces the exact same Instance.

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``;
``max_examples`` is not overridden. Sizes are kept small so the suite stays fast.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine import dumps
from evaluation.generator import (
    AVAILABILITY_PRESETS,
    KICKOFF_SLOT_LABELS,
    AvailParams,
    ScenarioParams,
    generate,
    params_from_metadata,
)

# A fixed, valid bounding region (a small region well clear of the poles and the
# ±180° seam) and horizon epoch shared by every generated scenario.
_BBOX = (40.0, -75.0, 41.0, -74.0)
_EPOCH = "2024-06-03T00:00:00Z"  # a Monday, so weekday/weekend slots both apply


# --------------------------------------------------------------------------- #
# Component strategies (small / fast; whole parameter space is still exercised)
# --------------------------------------------------------------------------- #
@st.composite
def _availability(draw: st.DrawFn):
    """Either a named preset (str) or an explicit AvailParams.

    Both branches must round-trip through metadata (the preset name is preserved
    when present; an explicit AvailParams is rebuilt from its fields).
    """
    if draw(st.booleans()):
        return draw(st.sampled_from(sorted(AVAILABILITY_PRESETS)))
    lo = draw(st.floats(min_value=5.0, max_value=12.0))
    hi = draw(st.floats(min_value=lo, max_value=22.0))
    return AvailParams(
        mean_min=float(draw(st.integers(min_value=30, max_value=300))),
        spread_min=float(draw(st.integers(min_value=0, max_value=90))),
        start_hour_lo=lo,
        start_hour_hi=hi,
    )


@st.composite
def _kickoff_slots(draw: st.DrawFn):
    """A non-empty weighted set of distinct kickoff slot labels (weights > 0)."""
    labels = draw(
        st.lists(
            st.sampled_from(KICKOFF_SLOT_LABELS),
            min_size=1,
            max_size=len(KICKOFF_SLOT_LABELS),
            unique=True,
        )
    )
    return tuple(
        (lbl, float(draw(st.integers(min_value=1, max_value=5)))) for lbl in labels
    )


@st.composite
def _formats_and_mix(draw: st.DrawFn):
    """A format table (per-format integer L/U, 1<=L<=U) and a weighted mix.

    Uses the recreational-soccer formats so per-format L/U is meaningfully
    recorded in metadata (Req 7.7, 7.9). At least one format is present; the
    mix only references defined formats.
    """
    catalog = {"7aside": (5, 7), "11aside": (8, 11)}
    chosen = draw(
        st.lists(st.sampled_from(sorted(catalog)), min_size=1, max_size=2, unique=True)
    )
    formats = {fmt: catalog[fmt] for fmt in chosen}
    format_mix = {
        fmt: float(draw(st.integers(min_value=1, max_value=4))) for fmt in chosen
    }
    return formats, format_mix


@st.composite
def _seed_and_params(draw: st.DrawFn):
    """Draw a ``(seed, ScenarioParams)`` pair over a small, fast input space."""
    location = draw(st.sampled_from(["uniform", "clustered", "mixed"]))
    formats, format_mix = draw(_formats_and_mix())
    durations = tuple(
        sorted(
            set(
                draw(
                    st.lists(
                        st.integers(min_value=30, max_value=120),
                        min_size=1,
                        max_size=3,
                        unique=True,
                    )
                )
            )
        )
    )
    params = ScenarioParams(
        name=draw(st.sampled_from(["scenario-a", "scenario-b", "dense-urban"])),
        n_players=draw(st.integers(min_value=1, max_value=20)),
        n_games=draw(st.integers(min_value=1, max_value=6)),
        bbox=_BBOX,
        location=location,
        n_clusters=draw(st.integers(min_value=1, max_value=3)),
        cluster_sd_mi=float(draw(st.integers(min_value=1, max_value=10))),
        mixed_uniform_frac=draw(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
        ),
        n_fields=draw(st.integers(min_value=1, max_value=4)),
        kickoff_slots=draw(_kickoff_slots()),
        durations_min=durations,
        availability=draw(_availability()),
        format_mix=format_mix,
        formats=formats,
        horizon_days=draw(st.integers(min_value=1, max_value=14)),
        epoch_utc=_EPOCH,
    )
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    return seed, params


# --------------------------------------------------------------------------- #
# Property 18
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("7.9", "7.13")
@given(seed_and_params=_seed_and_params())
def test_generator_metadata_full_parameter_set(seed_and_params) -> None:
    """(a) Req 7.9: metadata records the full parameter set."""
    seed, params = seed_and_params
    inst = generate(seed, params)
    meta = inst.metadata

    assert meta["seed"] == seed
    scenario = meta["scenario"]

    # Seed, name, and the sizing / distribution parameters.
    assert scenario["name"] == params.name
    assert scenario["n_players"] == params.n_players
    assert scenario["n_games"] == params.n_games
    assert scenario["n_fields"] == params.n_fields
    assert scenario["location"] == params.location
    assert scenario["n_clusters"] == params.n_clusters
    assert scenario["cluster_sd_mi"] == params.cluster_sd_mi
    assert scenario["mixed_uniform_frac"] == params.mixed_uniform_frac
    assert scenario["horizon_days"] == params.horizon_days
    assert scenario["epoch_utc"] == params.epoch_utc

    # Bounding region.
    assert tuple(scenario["bbox"]) == params.bbox

    # Kickoff slots + weights, duration set.
    assert [tuple(pair) for pair in scenario["kickoff_slots"]] == [
        (lbl, w) for lbl, w in params.kickoff_slots
    ]
    assert tuple(scenario["durations_min"]) == params.durations_min

    # Availability preset (name when a preset was used) and its resolved params.
    if isinstance(params.availability, str):
        assert scenario["availability_preset"] == params.availability
        resolved = AVAILABILITY_PRESETS[params.availability]
    else:
        assert scenario["availability_preset"] is None
        resolved = params.availability
    avail_meta = scenario["availability"]
    assert avail_meta["mean_min"] == resolved.mean_min
    assert avail_meta["spread_min"] == resolved.spread_min
    assert avail_meta["start_hour_lo"] == resolved.start_hour_lo
    assert avail_meta["start_hour_hi"] == resolved.start_hour_hi

    # Format mix and per-format L/U.
    assert scenario["format_mix"] == {k: v for k, v in params.format_mix.items()}
    assert scenario["formats"] == {
        k: [lu[0], lu[1]] for k, lu in params.formats.items()
    }


@pytest.mark.criteria("7.9", "7.13")
@given(seed_and_params=_seed_and_params())
def test_generator_metadata_round_trip(seed_and_params) -> None:
    """(b) Req 7.13: regenerating from metadata is byte-identical."""
    seed, params = seed_and_params
    inst = generate(seed, params)

    seed2, params2 = params_from_metadata(inst.metadata)
    assert seed2 == seed

    regenerated = generate(seed2, params2)
    assert dumps(regenerated) == dumps(inst)
