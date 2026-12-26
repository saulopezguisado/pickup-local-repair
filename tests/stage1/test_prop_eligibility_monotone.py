# Feature: s2-research-engine, Property 11: Eligibility is monotone in r and tau
"""Property test: the Eligibility_Graph is monotone in r and tau (Req 4.3, 4.4).

**Property 11: Eligibility is monotone in r and tau.**

Both acceptance criteria are *metamorphic*: they fix an Instance and perturb a
single Config knob, then relate the two edge sets.

(a) **Radius monotonicity (Req 4.3):** a Geometry_Based_Edge survives when
    ``d(i, j) <= r``. Widening the radius to ``r' > r`` (everything else held
    fixed) can only *admit* more pairs, never drop one, so the edge set built
    with ``r'`` is a superset of the edge set built with ``r``.

(b) **Temporal monotonicity (Req 4.4):** a Geometry_Based_Edge survives when
    ``T(i, j) >= tau``. Lowering the threshold to ``tau'`` with
    ``0 < tau' < tau`` (everything else held fixed) can only admit more pairs,
    so the edge set built with ``tau'`` is a superset of the edge set built
    with ``tau``.

Both rebuilds reuse the *same* Players and Games; only the Config radius / tau
changes. ``Config`` and ``Instance`` are frozen, so the perturbed instances are
constructed with ``dataclasses.replace`` on the Config and a fresh ``Instance``.

Edge pairs are reconstructed from an ``EligibilityGraph`` ``g`` as the set of
``(player_id, game_id)`` identifier pairs::

    {(g.player_ids[int(pi)], g.game_ids[int(gj)]) for pi, gj in zip(g.pi, g.gj)}

so the superset relation is checked on identifiers, independent of edge-array
ordering.

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine.eligibility import EligibilityGraph, build_graph
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

# Epoch-second range kept well clear of datetime's bounds; whole seconds only
# (Req 1.10). A few decades around the 2020s is plenty for overlap variety.
_MIN_EPOCH = 0  # 1970-01-01T00:00:00Z
_MAX_EPOCH = 4_102_444_800  # 2100-01-01T00:00:00Z


# --------------------------------------------------------------------------- #
# Component strategies: a small, valid base Instance (0-8 players, 0-5 games)
# --------------------------------------------------------------------------- #
def _whole_second_utc(sec: int) -> datetime:
    """Build an aware UTC datetime with zero microseconds from an epoch second."""
    return datetime.fromtimestamp(sec, tz=UTC)


@st.composite
def _window(draw: st.DrawFn) -> tuple[datetime, datetime]:
    """A (start, end) pair of whole-second aware UTC datetimes with start < end."""
    start_sec = draw(st.integers(min_value=_MIN_EPOCH, max_value=_MAX_EPOCH - 1))
    max_dur = _MAX_EPOCH - start_sec
    dur = draw(st.integers(min_value=1, max_value=max_dur))
    return _whole_second_utc(start_sec), _whole_second_utc(start_sec + dur)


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


@st.composite
def _base_config(draw: st.DrawFn) -> Config:
    """A valid base Config. ``radius_mi`` and ``tau`` are left room to perturb.

    ``radius_mi`` stays below the global cap so a strictly larger ``r'`` is
    always representable; ``tau`` stays above the floor so a strictly smaller
    ``tau'`` in ``(0, tau)`` always exists.
    """
    return Config(
        radius_mi=draw(
            st.floats(
                min_value=1e-2, max_value=1e4, allow_nan=False, allow_infinity=False
            )
        ),
        tau=draw(
            st.floats(
                min_value=1e-3, max_value=1.0, allow_nan=False, allow_infinity=False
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
    )


@st.composite
def _base_instance(draw: st.DrawFn) -> Instance:
    """A small valid Instance: 0-8 players, 0-5 games, geometry-based edges."""
    n_players = draw(st.integers(min_value=0, max_value=8))
    n_games = draw(st.integers(min_value=0, max_value=5))
    players = tuple(draw(_player(f"p{i}")) for i in range(n_players))
    games = tuple(draw(_game(f"g{j}")) for j in range(n_games))
    config = draw(_base_config())
    return Instance(players=players, games=games, config=config)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _edge_pairs(g: EligibilityGraph) -> set[tuple[str, str]]:
    """Reconstruct the ``(player_id, game_id)`` identifier pairs of ``g``."""
    return {
        (g.player_ids[int(pi)], g.game_ids[int(gj)])
        for pi, gj in zip(g.pi, g.gj)
    }


def _with_config(inst: Instance, config: Config) -> Instance:
    """Rebuild ``inst`` with a replaced Config, holding P and G fixed."""
    return Instance(
        players=inst.players,
        games=inst.games,
        config=config,
        metadata=inst.metadata,
        explicit_edges=inst.explicit_edges,
    )


# --------------------------------------------------------------------------- #
# Property 11
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("4.3", "4.4")
@given(inst=_base_instance(), r_factor=st.floats(min_value=1.001, max_value=100.0,
                                                 allow_nan=False, allow_infinity=False),
       tau_factor=st.floats(min_value=1e-3, max_value=0.999,
                            allow_nan=False, allow_infinity=False))
def test_eligibility_monotone_in_r_and_tau(
    inst: Instance, r_factor: float, tau_factor: float
) -> None:
    """Widening r and lowering tau each enlarge the edge set to a superset."""
    base_cfg = inst.config

    # Base edge set, built with (r, tau).
    base_edges = _edge_pairs(build_graph(inst))

    # (a) Req 4.3: r' > r (all else fixed) -> superset.
    r_prime = base_cfg.radius_mi * r_factor
    assert r_prime > base_cfg.radius_mi  # strictly larger radius
    cfg_r = dataclasses.replace(base_cfg, radius_mi=r_prime)
    edges_r = _edge_pairs(build_graph(_with_config(inst, cfg_r)))
    assert base_edges <= edges_r, (
        "radius monotonicity (Req 4.3) violated: widening r dropped edges"
    )

    # (b) Req 4.4: 0 < tau' < tau (all else fixed) -> superset.
    tau_prime = base_cfg.tau * tau_factor
    assert 0.0 < tau_prime < base_cfg.tau  # strictly smaller, still positive
    cfg_tau = dataclasses.replace(base_cfg, tau=tau_prime)
    edges_tau = _edge_pairs(build_graph(_with_config(inst, cfg_tau)))
    assert base_edges <= edges_tau, (
        "temporal monotonicity (Req 4.4) violated: lowering tau dropped edges"
    )
