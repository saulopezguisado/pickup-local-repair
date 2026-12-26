# Feature: s2-research-engine, Property 4: Instance JSON round trip and determinism
"""Property test for canonical Instance serialization (Req 2.6, 2.7, 2.9).

**Property 4: Instance JSON round trip and determinism.**

This test builds a Hypothesis strategy that generates *valid* ``Instance``
objects (valid ``Player``/``Game``/``Config``, optional ``metadata``, optionally
``explicit_edges``) and asserts, for each generated instance ``inst``:

(a) **Round trip (Req 2.7):** ``loads(dumps(inst))`` equals the original by the
    equality definition of Req 2.7 — identical Player and Game identifiers *and
    order*, bit-identical floating-point coordinates and Config values,
    identical UTC timestamps, identical ``L``/``U``, identical metadata, and
    identical ``explicit_edges``.

(b) **Determinism (Req 2.9):** ``dumps(inst)`` called twice is byte-identical,
    and ``dumps(loads(dumps(inst))) == dumps(inst)`` (serialization is a stable
    fixed point under a round trip).

The strategy constrains to the valid input space intentionally: coordinates in
range, aware UTC datetimes with **zero microseconds** (whole seconds) and
``start < end``, integer ``L``/``U`` with ``1 <= L <= U``, and valid ``Config``
ranges. ``metadata`` is restricted to JSON round-trippable scalar values
(strings, bools, whole integers) so metadata equality is exact and never flaky
on float formatting; Config and coordinate floats *are* exercised, and survive
the round trip bit-identically via the canonical shortest-``repr`` encoder.

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine.model import Config, Game, Instance, Player
from engine.serialization import dumps, loads

UTC = timezone.utc

# A sane epoch-second range: a few decades either side of the 2020s, kept well
# clear of datetime's representable bounds so start/end arithmetic cannot
# overflow. Whole seconds only (no microseconds), per Req 1.10.
_MIN_EPOCH = 0  # 1970-01-01T00:00:00Z
_MAX_EPOCH = 4_102_444_800  # 2100-01-01T00:00:00Z


# --------------------------------------------------------------------------- #
# Component strategies
# --------------------------------------------------------------------------- #
def _whole_second_utc(sec: int) -> datetime:
    """Build an aware UTC datetime with zero microseconds from an epoch second."""
    return datetime.fromtimestamp(sec, tz=UTC)


@st.composite
def _window(draw: st.DrawFn) -> tuple[datetime, datetime]:
    """A (start, end) pair of whole-second aware UTC datetimes with start < end."""
    start_sec = draw(st.integers(min_value=_MIN_EPOCH, max_value=_MAX_EPOCH - 1))
    # Duration at least 1s so start < end strictly; capped so end stays in range.
    max_dur = _MAX_EPOCH - start_sec
    dur = draw(st.integers(min_value=1, max_value=max_dur))
    return _whole_second_utc(start_sec), _whole_second_utc(start_sec + dur)


# Finite coordinates in range. Hypothesis floats round-trip bit-identically
# through the canonical shortest-repr encoder, so no rounding is needed.
_lat = st.floats(min_value=-90.0, max_value=90.0, allow_nan=False, allow_infinity=False)
_lon = st.floats(
    min_value=-180.0, max_value=180.0, allow_nan=False, allow_infinity=False
)


@st.composite
def _player(draw: st.DrawFn, pid: str) -> Player:
    start, end = draw(_window())
    return Player(
        id=pid, lat=draw(_lat), lon=draw(_lon), avail_start=start, avail_end=end
    )


@st.composite
def _game(draw: st.DrawFn, gid: str) -> Game:
    start, end = draw(_window())
    lo = draw(st.integers(min_value=1, max_value=22))
    hi = draw(st.integers(min_value=lo, max_value=22))
    return Game(
        id=gid,
        lat=draw(_lat),
        lon=draw(_lon),
        start=start,
        end=end,
        min_players=lo,
        max_players=hi,
    )


# JSON-round-trippable metadata values: strings, bools, and whole integers.
# Floats are deliberately excluded here (coordinates/Config already exercise
# float round-tripping) so metadata equality is never flaky on formatting.
_meta_scalar = st.one_of(
    st.text(max_size=12),
    st.booleans(),
    st.integers(min_value=-(10**9), max_value=10**9),
)
_metadata = st.dictionaries(keys=st.text(min_size=1, max_size=10), values=_meta_scalar, max_size=4)


@st.composite
def _config(draw: st.DrawFn) -> Config:
    return Config(
        radius_mi=draw(
            st.floats(
                min_value=1e-3, max_value=1e4, allow_nan=False, allow_infinity=False
            )
        ),
        tau=draw(
            st.floats(
                min_value=1e-6,
                max_value=1.0,
                allow_nan=False,
                allow_infinity=False,
                exclude_min=False,
            )
        ),
        alpha=draw(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
        ),
        beta=draw(
            st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False)
        ),
        gamma=draw(
            st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False)
        ),
        seed=draw(st.integers(min_value=0, max_value=2**31 - 1)),
        cpsat_max_time_s=draw(
            st.floats(min_value=1e-3, max_value=600.0, allow_nan=False, allow_infinity=False)
        ),
        cpsat_max_deterministic_time=draw(
            st.floats(min_value=1e-3, max_value=600.0, allow_nan=False, allow_infinity=False)
        ),
        cpsat_num_workers=draw(st.integers(min_value=1, max_value=8)),
        cpsat_interleave_search=draw(st.booleans()),
        cost_scale=draw(st.integers(min_value=1, max_value=100_000)),
        encoding=draw(st.sampled_from(["two-stage", "weighted"])),
        ablation=draw(
            st.frozensets(
                st.sampled_from(
                    ["no_distance", "no_temporal", "no_min_roster"]
                ),
                max_size=3,
            )
        ),
    )


@st.composite
def _instance(draw: st.DrawFn) -> Instance:
    """Generate a valid Instance with distinct player/game ids and small size."""
    n_players = draw(st.integers(min_value=0, max_value=6))
    n_games = draw(st.integers(min_value=0, max_value=4))

    players = tuple(draw(_player(f"p{i}")) for i in range(n_players))
    games = tuple(draw(_game(f"g{j}")) for j in range(n_games))
    config = draw(_config())
    metadata = draw(_metadata)

    # Optionally supply an explicit edge set drawn from the available ids.
    explicit_edges = None
    if players and games and draw(st.booleans()):
        candidate_pairs = [(p.id, g.id) for p in players for g in games]
        chosen = draw(
            st.lists(
                st.sampled_from(candidate_pairs),
                min_size=0,
                max_size=len(candidate_pairs),
                unique=True,  # no duplicate pairs (Req 4.8)
            )
        )
        explicit_edges = frozenset(chosen)

    return Instance(
        players=players,
        games=games,
        config=config,
        metadata=metadata,
        explicit_edges=explicit_edges,
    )


# --------------------------------------------------------------------------- #
# Equality by the Req 2.7 definition
# --------------------------------------------------------------------------- #
def _assert_player_equal(a: Player, b: Player) -> None:
    assert a.id == b.id
    # Bit-identical float coordinates (NaN excluded by the strategy).
    assert math.copysign(1.0, a.lat) == math.copysign(1.0, b.lat) and a.lat == b.lat
    assert math.copysign(1.0, a.lon) == math.copysign(1.0, b.lon) and a.lon == b.lon
    # Identical UTC timestamps (same instant).
    assert a.avail_start == b.avail_start
    assert a.avail_end == b.avail_end


def _assert_game_equal(a: Game, b: Game) -> None:
    assert a.id == b.id
    assert math.copysign(1.0, a.lat) == math.copysign(1.0, b.lat) and a.lat == b.lat
    assert math.copysign(1.0, a.lon) == math.copysign(1.0, b.lon) and a.lon == b.lon
    assert a.start == b.start
    assert a.end == b.end
    # Identical L/U, same integer type.
    assert a.min_players == b.min_players and type(a.min_players) is type(b.min_players)
    assert a.max_players == b.max_players and type(a.max_players) is type(b.max_players)


def _assert_config_equal(a: Config, b: Config) -> None:
    import dataclasses

    for f in dataclasses.fields(Config):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if isinstance(va, float) or isinstance(vb, float):
            # Bit-identical float Config values.
            assert math.copysign(1.0, va) == math.copysign(1.0, vb)
            assert va == vb
        else:
            assert va == vb and type(va) is type(vb), f.name


def _assert_instance_equal(a: Instance, b: Instance) -> None:
    """Equality per Req 2.7: ids+order, bit-identical floats, times, L/U, meta."""
    # Identical ids AND order.
    assert [p.id for p in a.players] == [p.id for p in b.players]
    assert [g.id for g in a.games] == [g.id for g in b.games]
    for pa, pb in zip(a.players, b.players):
        _assert_player_equal(pa, pb)
    for ga, gb in zip(a.games, b.games):
        _assert_game_equal(ga, gb)
    _assert_config_equal(a.config, b.config)
    # Identical metadata.
    assert a.metadata == b.metadata
    # Identical explicit_edges (frozenset or None).
    assert a.explicit_edges == b.explicit_edges


# --------------------------------------------------------------------------- #
# Property 4
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("2.6", "2.7", "2.9")
@given(inst=_instance())
def test_instance_json_round_trip(inst: Instance) -> None:
    """(a) Req 2.6/2.7: ``loads(dumps(inst))`` equals the original Instance."""
    restored = loads(dumps(inst))
    _assert_instance_equal(inst, restored)


@pytest.mark.criteria("2.9")
@given(inst=_instance())
def test_instance_dumps_deterministic(inst: Instance) -> None:
    """(b) Req 2.9: serialization is byte-stable and a round-trip fixed point."""
    first = dumps(inst)
    second = dumps(inst)
    assert first == second  # byte-identical when called twice
    # Round-tripping and re-serializing reproduces the exact same bytes.
    assert dumps(loads(first)) == first
