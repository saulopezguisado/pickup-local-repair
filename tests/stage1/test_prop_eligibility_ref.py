# Feature: s2-research-engine, Property 10: Eligibility graph matches the brute-force reference
"""Property test: the vectorized Eligibility_Graph matches the brute force (Req 4.1, 4.2, 4.5).

**Property 10: Eligibility graph matches the brute-force reference.**

For every valid small ``Instance``, the graph produced by the Engine's
vectorized builder (:func:`engine.eligibility.build_graph`) is identical to the
graph produced by the obviously-correct double-Python-loop reference
(:func:`tests.reference.eligibility_ref.build_graph_reference`). "Identical"
means:

(a) **Same edge set** -- the set of ``(player_id, game_id)`` pairs, reconstructed
    from each graph's ``pi``/``gj`` index arrays via its ``player_ids``/
    ``game_ids`` tuples, is equal (Req 4.1, 4.2).

(b) **Same per-edge geometry** -- aligning by ``(player_id, game_id)``, the
    ``d`` (Haversine miles), ``t`` (Temporal_Compatibility), and ``c``
    (Edge_Cost) values agree within a tight tolerance. Both builders call the
    same scalar/NumPy cost functions, so these are expected to be bit-identical;
    a tiny absolute tolerance (1e-9) guards against incidental float-path
    differences without masking a real divergence (Req 4.1, 4.2).

(c) **Same Overlapping_Games pairs** -- ``build_graph(inst).overlap_pairs``
    equals :func:`tests.reference.eligibility_ref.overlapping_pairs_reference`
    over ``inst.games`` (Req 4.5).

**Validates: Requirements 4.1, 4.2, 4.5**

The strategy generates VALID small Instances (0-8 players, 0-5 games) with
varied in-range latitude/longitude, whole-second aware UTC availability windows
and game intervals (zero microseconds, per Req 1.10), distinct player ids and
distinct game ids, and a valid ``Config`` whose ``radius_mi``, ``tau``, and
``alpha`` are varied across ranges that deliberately produce a mix of eligible
and ineligible edges (so the ``(d <= r) & (t >= tau)`` filter is exercised in
both directions rather than always-all or always-none). Overlapping and
non-overlapping game intervals both arise naturally from the random time draws.

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine.eligibility import EligibilityGraph, build_graph
from engine.model import Config, Game, Instance, Player
from tests.reference.eligibility_ref import (
    build_graph_reference,
    overlapping_pairs_reference,
)

UTC = timezone.utc

# Per-edge geometry comparison tolerance. Both builders use the same cost
# functions, so agreement is expected to be exact; 1e-9 absolute guards against
# incidental float-path (scalar vs NumPy) differences without hiding a real bug.
_ABS_TOL = 1e-9

# Whole-second epoch range: a modest few-day span so game intervals and player
# windows frequently overlap (exercising both eligible and ineligible temporal
# relations) while staying far from datetime's representable bounds.
_DAY = 86_400
_MIN_EPOCH = 1_700_000_000  # 2023-11-14T22:13:20Z, a convenient recent instant
_MAX_EPOCH = _MIN_EPOCH + 7 * _DAY


# --------------------------------------------------------------------------- #
# Component strategies
# --------------------------------------------------------------------------- #
def _whole_second_utc(sec: int) -> datetime:
    """Aware UTC datetime with zero microseconds from an epoch second (Req 1.10)."""
    return datetime.fromtimestamp(sec, tz=UTC)


# In-range coordinates. A moderately wide spread so some pairs fall inside and
# some outside the search radius, exercising the distance filter both ways.
_lat = st.floats(min_value=-80.0, max_value=80.0, allow_nan=False, allow_infinity=False)
_lon = st.floats(
    min_value=-170.0, max_value=170.0, allow_nan=False, allow_infinity=False
)


@st.composite
def _window(draw: st.DrawFn) -> tuple[datetime, datetime]:
    """A (start, end) pair of whole-second aware UTC datetimes with start < end.

    Durations are kept to a day or less so that player windows and game
    intervals land in a mix of containment, partial-overlap, disjoint, and
    endpoint-touching relations across draws.
    """
    start_sec = draw(st.integers(min_value=_MIN_EPOCH, max_value=_MAX_EPOCH - 1))
    max_dur = min(_DAY, _MAX_EPOCH - start_sec)
    dur = draw(st.integers(min_value=1, max_value=max_dur))
    return _whole_second_utc(start_sec), _whole_second_utc(start_sec + dur)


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
def _config(draw: st.DrawFn) -> Config:
    """A valid Config with r, tau, alpha spread to yield a mix of edges.

    - ``radius_mi`` ranges from a few miles up to a large value, so some
      player-game distances fall inside r and some outside.
    - ``tau`` spans the full (0, 1] interval, so the temporal filter accepts in
      some instances and rejects in others.
    - ``alpha`` spans [0, 1], exercising both cost extremes (and everything
      between), which affects ``c`` but not edge membership.

    Non-cost Config fields take valid fixed defaults; they do not influence the
    eligibility graph.
    """
    return Config(
        radius_mi=draw(
            st.floats(min_value=1.0, max_value=5000.0, allow_nan=False, allow_infinity=False)
        ),
        tau=draw(
            st.floats(
                min_value=1e-6,
                max_value=1.0,
                allow_nan=False,
                allow_infinity=False,
            )
        ),
        alpha=draw(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
        ),
        beta=0.0,
        gamma=0.0,
        seed=draw(st.integers(min_value=0, max_value=2**31 - 1)),
    )


@st.composite
def _instance(draw: st.DrawFn) -> Instance:
    """Generate a valid geometry-based Instance (distinct ids, no explicit edges)."""
    n_players = draw(st.integers(min_value=0, max_value=8))
    n_games = draw(st.integers(min_value=0, max_value=5))

    players = tuple(draw(_player(f"p{i}")) for i in range(n_players))
    games = tuple(draw(_game(f"g{j}")) for j in range(n_games))
    config = draw(_config())

    return Instance(players=players, games=games, config=config)


# --------------------------------------------------------------------------- #
# Comparison helpers
# --------------------------------------------------------------------------- #
def _edge_map(graph: EligibilityGraph) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Map each ``(player_id, game_id)`` edge to its ``(d, t, c)`` values.

    Reconstructs the id pair from the ``pi``/``gj`` index arrays through the
    graph's own ``player_ids``/``game_ids`` tuples, so the comparison does not
    assume the two builders share an index ordering (they do, but this makes the
    edge-set comparison identity-based rather than order-based).
    """
    out: dict[tuple[str, str], tuple[float, float, float]] = {}
    pi = graph.pi
    gj = graph.gj
    for k in range(pi.shape[0]):
        pid = graph.player_ids[int(pi[k])]
        gid = graph.game_ids[int(gj[k])]
        out[(pid, gid)] = (float(graph.d[k]), float(graph.t[k]), float(graph.c[k]))
    return out


# --------------------------------------------------------------------------- #
# Property 10
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("4.1", "4.2", "4.5")
@given(inst=_instance())
def test_eligibility_matches_reference(inst: Instance) -> None:
    """build_graph matches build_graph_reference on edges, geometry, overlaps."""
    engine_graph = build_graph(inst)
    ref_graph = build_graph_reference(inst)

    engine_edges = _edge_map(engine_graph)
    ref_edges = _edge_map(ref_graph)

    # (a) identical edge set, as (player_id, game_id) pairs (Req 4.1, 4.2).
    assert set(engine_edges) == set(ref_edges), (
        "edge sets differ: "
        f"only in engine={set(engine_edges) - set(ref_edges)}, "
        f"only in reference={set(ref_edges) - set(engine_edges)}"
    )

    # (b) identical per-edge d, t, c aligned by (player_id, game_id) (Req 4.1, 4.2).
    for pair, (de, te, ce) in engine_edges.items():
        dr, tr, cr = ref_edges[pair]
        assert abs(de - dr) <= _ABS_TOL, f"d mismatch at {pair}: {de!r} vs {dr!r}"
        assert abs(te - tr) <= _ABS_TOL, f"t mismatch at {pair}: {te!r} vs {tr!r}"
        assert abs(ce - cr) <= _ABS_TOL, f"c mismatch at {pair}: {ce!r} vs {cr!r}"

    # (c) identical Overlapping_Games pairs (Req 4.5).
    assert engine_graph.overlap_pairs == overlapping_pairs_reference(inst.games)
    # And the reference graph carries the same overlap set.
    assert engine_graph.overlap_pairs == ref_graph.overlap_pairs


@pytest.mark.criteria("4.1", "4.2")
@given(inst=_instance())
def test_eligibility_edge_arrays_sorted(inst: Instance) -> None:
    """Both builders emit edges in (player_id, game_id) order (Req 4.1).

    The reconstructed id-pair sequence is non-decreasing for each graph, which
    is the ordering the reference and engine both promise; equal ordering lets
    the array-aligned comparison in the main property hold position-by-position
    as well as by identity.
    """
    for graph in (build_graph(inst), build_graph_reference(inst)):
        pairs = [
            (graph.player_ids[int(graph.pi[k])], graph.game_ids[int(graph.gj[k])])
            for k in range(graph.pi.shape[0])
        ]
        assert pairs == sorted(pairs), "edges are not sorted by (player_id, game_id)"
        # Index arrays carry the expected dtype (Req 4.1 graph contract).
        assert graph.pi.dtype == np.int32
        assert graph.gj.dtype == np.int32
