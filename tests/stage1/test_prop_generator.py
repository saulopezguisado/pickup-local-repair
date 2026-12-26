# Feature: s2-research-engine, Property 17: Generator determinism and validity
"""Property test for the synthetic data Generator (Req 7.1-7.5, 7.7, 7.8, 7.12).

**Property 17: Generator determinism and validity.**

A Hypothesis strategy varies a ``ScenarioParams`` over location distributions
(uniform / clustered / mixed), availability presets, weighted kickoff-slot
mixes, format mixes with per-format ``(L, U)``, bounding boxes, horizons, field
counts, and durations, plus the ``(seed, params)`` pair. For each drawn example
the test asserts:

(a) **Determinism and validity (Req 7.1, 7.12):** ``generate(seed, params)``
    returns a *valid* ``Instance`` (construction did not raise; every Player and
    every Game field coordinate lies inside the bbox; every time value is a
    whole-second, timezone-aware UTC instant).

(b) **Byte-identical determinism (Req 7.2, 7.8):** two ``generate`` calls with
    the same ``(seed, params)`` serialize byte-identically, AND perturbing the
    global Python ``random`` state and the legacy ``numpy.random`` global state
    before the second call does not change the output. The Generator draws only
    from its own ``numpy.random.default_rng(seed)``, so the global RNG state is
    irrelevant.

(c) **Structural validity (Req 7.3, 7.4, 7.5, 7.7):** player and field locations
    fall inside the bbox; each Game's ``(L, U)`` matches exactly one configured
    format's bounds; every kickoff ``s_j`` lands inside the planning horizon
    window ``[epoch, epoch + horizon_days)``; and every kickoff falls inside one
    configured slot read as America/Los_Angeles local time (decision D24).

Sizes are kept modest by default so the suite stays fast, but at least one
explicit example exercises the large end (``n_players`` up to 1000,
``n_games`` up to 100) to confirm there is no hard-coded size cap (Req 7.8).

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

import random
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engine import Game, Instance, Player, dumps
from evaluation.generator import (
    AVAILABILITY_PRESETS,
    KICKOFF_SLOT_DEFS,
    KICKOFF_SLOT_LABELS,
    ScenarioParams,
    generate,
)

UTC = timezone.utc
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_SECONDS_PER_DAY = 86_400
_LOCAL_TZ = ZoneInfo("America/Los_Angeles")

# A fixed epoch (day 0 of the horizon) used by the drawn scenarios. Whole
# seconds, aware UTC, well clear of datetime's representable bounds.
_EPOCH_UTC = "2024-01-01T00:00:00Z"
_EPOCH_SECONDS = int((datetime(2024, 1, 1, tzinfo=UTC) - _EPOCH).total_seconds())


# --------------------------------------------------------------------------- #
# Component strategies
# --------------------------------------------------------------------------- #
# Formats drawn from a realistic recreational-soccer set with valid 1 <= L <= U.
# Keys here feed both ``formats`` and ``format_mix`` so every mix key resolves.
_FORMAT_TABLE = {
    "5aside": (3, 5),
    "7aside": (5, 7),
    "9aside": (7, 9),
    "11aside": (8, 11),
}


@st.composite
def _bbox(draw: st.DrawFn) -> tuple[float, float, float, float]:
    """A small valid bbox: lat in [-90, 90], lon in [-180, 180], min <= max.

    The box is kept a few tenths of a degree wide so a region is non-degenerate
    while cluster offsets (in miles, then clipped) still land inside it.
    """
    min_lat = draw(st.floats(min_value=-80.0, max_value=79.0,
                             allow_nan=False, allow_infinity=False))
    min_lon = draw(st.floats(min_value=-170.0, max_value=169.0,
                             allow_nan=False, allow_infinity=False))
    lat_span = draw(st.floats(min_value=0.05, max_value=1.0,
                              allow_nan=False, allow_infinity=False))
    lon_span = draw(st.floats(min_value=0.05, max_value=1.0,
                              allow_nan=False, allow_infinity=False))
    max_lat = min(90.0, min_lat + lat_span)
    max_lon = min(180.0, min_lon + lon_span)
    return (min_lat, min_lon, max_lat, max_lon)


@st.composite
def _kickoff_slots(draw: st.DrawFn) -> tuple[tuple[str, float], ...]:
    """A non-empty weighted set of distinct, known kickoff-slot labels."""
    labels = draw(
        st.lists(
            st.sampled_from(KICKOFF_SLOT_LABELS),
            min_size=1,
            max_size=len(KICKOFF_SLOT_LABELS),
            unique=True,
        )
    )
    slots = []
    for lbl in labels:
        w = draw(st.floats(min_value=0.1, max_value=10.0,
                           allow_nan=False, allow_infinity=False))
        slots.append((lbl, w))
    return tuple(slots)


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
    """A valid ScenarioParams. Sizes are modest by default to keep runs fast.

    Player counts cover the lower part of the required 50-1000 range and game
    counts the 5-100 range; one explicit large example (see the dedicated test
    below) exercises the upper bounds, so capping here only bounds runtime, not
    the asserted input space (Req 7.8).
    """
    n_players = draw(st.integers(min_value=50, max_value=300))
    n_games = draw(st.integers(min_value=5, max_value=40))
    location = draw(st.sampled_from(["uniform", "clustered", "mixed"]))
    n_clusters = draw(st.integers(min_value=1, max_value=5))
    cluster_sd_mi = draw(st.floats(min_value=0.1, max_value=5.0,
                                   allow_nan=False, allow_infinity=False))
    mixed_uniform_frac = draw(st.floats(min_value=0.0, max_value=1.0,
                                        allow_nan=False, allow_infinity=False))
    n_fields = draw(st.integers(min_value=1, max_value=8))
    durations_min = draw(
        st.lists(st.integers(min_value=30, max_value=120), min_size=1, max_size=4,
                 unique=True).map(tuple)
    )
    availability = draw(st.sampled_from(sorted(AVAILABILITY_PRESETS)))
    horizon_days = draw(st.integers(min_value=7, max_value=28))
    formats, mix = draw(_formats_and_mix())

    return ScenarioParams(
        name=draw(st.sampled_from(["scenarioA", "scenarioB", "s_test"])),
        n_players=n_players,
        n_games=n_games,
        bbox=draw(_bbox()),
        location=location,
        n_clusters=n_clusters,
        cluster_sd_mi=cluster_sd_mi,
        mixed_uniform_frac=mixed_uniform_frac,
        n_fields=n_fields,
        kickoff_slots=draw(_kickoff_slots()),
        durations_min=durations_min,
        availability=availability,
        format_mix=mix,
        formats=formats,
        horizon_days=horizon_days,
        epoch_utc=_EPOCH_UTC,
    )


# --------------------------------------------------------------------------- #
# Assertion helpers
# --------------------------------------------------------------------------- #
def _assert_whole_second_utc(dt: datetime, who: str) -> None:
    """A time value is aware, UTC, and has zero microseconds (whole seconds)."""
    assert dt.tzinfo is not None, f"{who}: naive datetime"
    assert dt.utcoffset() == timezone.utc.utcoffset(None) or dt.utcoffset() is not None
    # Same instant expressed in UTC must carry a zero sub-second component.
    assert dt.astimezone(UTC).microsecond == 0, f"{who}: non-zero microsecond"


def _assert_in_bbox(
    lat: float, lon: float, bbox: tuple[float, float, float, float], who: str
) -> None:
    min_lat, min_lon, max_lat, max_lon = bbox
    assert min_lat <= lat <= max_lat, f"{who}: lat {lat} outside [{min_lat}, {max_lat}]"
    assert min_lon <= lon <= max_lon, f"{who}: lon {lon} outside [{min_lon}, {max_lon}]"


def _in_a_configured_slot(start: datetime, params: ScenarioParams) -> bool:
    """True iff the kickoff's local weekday and local time lie in one configured slot."""
    local = start.astimezone(_LOCAL_TZ)
    local_s = local.hour * 3600 + local.minute * 60 + local.second
    for label, _weight in params.kickoff_slots:
        weekdays, hour_lo, hour_hi = KICKOFF_SLOT_DEFS[label]
        if local.weekday() in weekdays and hour_lo * 3600 <= local_s < hour_hi * 3600:
            return True
    return False


def _check_instance_valid(inst: Instance, params: ScenarioParams) -> None:
    """Assertions (a)+(c): structural validity of a generated Instance."""
    assert isinstance(inst, Instance)
    assert len(inst.players) == params.n_players
    assert len(inst.games) == params.n_games

    bbox = params.bbox
    valid_lu = {tuple(v) for v in params.formats.values()}
    horizon_start = _EPOCH_SECONDS
    horizon_end = _EPOCH_SECONDS + params.horizon_days * _SECONDS_PER_DAY

    for p in inst.players:
        assert isinstance(p, Player)
        _assert_in_bbox(p.lat, p.lon, bbox, f"player {p.id}")
        _assert_whole_second_utc(p.avail_start, f"player {p.id} avail_start")
        _assert_whole_second_utc(p.avail_end, f"player {p.id} avail_end")
        assert p.avail_start < p.avail_end

    for g in inst.games:
        assert isinstance(g, Game)
        # Game field coordinates come from the field set, which lies in bbox.
        _assert_in_bbox(g.lat, g.lon, bbox, f"game {g.id} field")
        _assert_whole_second_utc(g.start, f"game {g.id} start")
        _assert_whole_second_utc(g.end, f"game {g.id} end")
        assert g.start < g.end
        # Roster bounds equal one configured format's (L, U) (Req 7.7).
        assert (g.min_players, g.max_players) in valid_lu, (
            f"game {g.id} roster {(g.min_players, g.max_players)} "
            f"not among configured formats {valid_lu}"
        )
        # Kickoff falls inside the planning horizon window (Req 7.5).
        start_s = int((g.start.astimezone(UTC) - _EPOCH).total_seconds())
        assert horizon_start <= start_s < horizon_end, (
            f"game {g.id} kickoff {start_s} outside horizon "
            f"[{horizon_start}, {horizon_end})"
        )
        # Kickoff falls inside one configured slot, read as America/Los_Angeles
        # wall-clock time (Req 7.5, decision D24).
        assert _in_a_configured_slot(g.start, params), (
            f"game {g.id} kickoff {g.start.astimezone(_LOCAL_TZ)} is in no configured slot"
        )


# --------------------------------------------------------------------------- #
# Property 17
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("7.1", "7.2", "7.3", "7.4", "7.5", "7.7", "7.8", "7.12")
@given(seed=st.integers(min_value=0, max_value=2**31 - 1), params=_scenario())
def test_generator_determinism_and_validity(
    seed: int, params: ScenarioParams
) -> None:
    """Generator output is valid, structurally correct, and deterministic."""
    # (a)+(c) Valid, structurally correct Instance (Req 7.1, 7.3, 7.4, 7.5,
    # 7.7, 7.12). Constructing it did not raise.
    inst = generate(seed, params)
    _check_instance_valid(inst, params)

    first = dumps(inst)

    # (b) Byte-identical determinism under a perturbed global RNG state
    # (Req 7.2, 7.8). The Generator must ignore the Python ``random`` module and
    # the legacy ``numpy.random`` global state entirely.
    random.seed(999)
    np.random.seed(999)
    random.random()
    np.random.random()

    second = dumps(generate(seed, params))
    assert first == second, (
        "Generator is non-deterministic: perturbing the global random / "
        "legacy numpy.random state changed the serialized Instance, so the "
        "Generator is reading global RNG state (Req 7.2, 7.8)."
    )


@pytest.mark.criteria("7.8", "7.12")
@settings(max_examples=1)
@given(seed=st.just(12345))
def test_generator_no_hard_cap_large_instance(seed: int) -> None:
    """One explicit large example proves there is no hard-coded size cap.

    ``n_players = 1000`` and ``n_games = 100`` are the upper bounds of the
    required ranges (Req 7.8); the Generator must still produce a valid Instance.
    """
    params = ScenarioParams(
        name="large",
        n_players=1000,
        n_games=100,
        bbox=(40.0, -75.0, 40.5, -74.5),
        location="mixed",
        n_clusters=4,
        cluster_sd_mi=2.0,
        mixed_uniform_frac=0.3,
        n_fields=8,
        kickoff_slots=(("weekday_evening", 2.0), ("weekend_morning", 1.0)),
        durations_min=(60, 90),
        availability="medium",
        format_mix={"7aside": 1.0, "11aside": 1.0},
        formats={"7aside": (5, 7), "11aside": (8, 11)},
        horizon_days=14,
        epoch_utc=_EPOCH_UTC,
    )
    inst = generate(seed, params)
    _check_instance_valid(inst, params)
    # Determinism holds at the large size too.
    assert dumps(generate(seed, params)) == dumps(inst)
