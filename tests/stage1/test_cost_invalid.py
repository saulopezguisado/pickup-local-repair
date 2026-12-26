"""Cost-function argument rejection (Req 3.9) and single-source values (Req 3.10).

These example tests exercise two behavioral criteria of Requirement 3 that the
required property tests (Property 8 for 3.9, Property 9 for 3.10) are the
natural home for but which are listed as optional in the task plan; without a
labeled test here the Req 19.7 coverage gate (``test_criteria_coverage.py``)
would report 3.9 and 3.10 as uncovered. They validate real behavior of the
public cost functions and the Eligibility_Graph, with no mocking.

* **Req 3.9** -- :func:`engine.cost.haversine_mi` / :func:`temporal_compat` /
  :func:`edge_cost` raise :class:`engine.ValidationError` naming the offending
  argument on a NaN/infinite value, a latitude outside [-90, 90], a longitude
  outside [-180, 180], an interval whose start is not before its end, ``r <= 0``,
  or ``alpha`` outside [0, 1], and return no value.
* **Req 3.10** -- the per-edge ``d``/``t``/``c`` arrays the Eligibility_Graph
  exposes (the single source of edge values seen by Methods, the Evaluator, and
  the Metrics_Module) are **bit-identical** to the scalar
  :func:`haversine_mi` / :func:`temporal_compat` / :func:`edge_cost` recomputed
  from the same Instance coordinates, times, and Config; and the scalar
  :func:`haversine_mi` equals the 1-element :func:`haversine_mi_np`.
"""

from __future__ import annotations

import math

import pytest

from engine import ValidationError
from engine.cost import (
    edge_cost,
    haversine_mi,
    haversine_mi_np,
    temporal_compat,
)
from engine.eligibility import build_graph
from engine.timeutil import to_engine_time
from evaluation.generator import ScenarioParams, generate


# --------------------------------------------------------------------------- #
# Req 3.9 -- invalid arguments are rejected naming the offending argument
# --------------------------------------------------------------------------- #

_BAD_HAVERSINE = [
    # (lat1, lon1, lat2, lon2, offending_argument)
    (float("nan"), 0.0, 0.0, 0.0, "lat1"),  # NaN
    (0.0, float("inf"), 0.0, 0.0, "lon1"),  # infinite
    (91.0, 0.0, 0.0, 0.0, "lat1"),  # latitude > 90
    (0.0, 0.0, -90.1, 0.0, "lat2"),  # latitude < -90
    (0.0, 181.0, 0.0, 0.0, "lon1"),  # longitude > 180
    (0.0, 0.0, 0.0, -181.0, "lon2"),  # longitude < -180
]


@pytest.mark.criteria("3.9")
@pytest.mark.parametrize("lat1, lon1, lat2, lon2, arg", _BAD_HAVERSINE)
def test_haversine_rejects_invalid_coordinates(
    lat1: float, lon1: float, lat2: float, lon2: float, arg: str
) -> None:
    """A NaN/infinite or out-of-range coordinate raises naming it (Req 3.9)."""
    with pytest.raises(ValidationError) as excinfo:
        haversine_mi(lat1, lon1, lat2, lon2)
    named = {fld for _entity, fld, _msg in excinfo.value.failures}
    assert arg in named, f"haversine must name argument {arg!r}; got {sorted(named)}"


@pytest.mark.criteria("3.9")
def test_temporal_rejects_non_increasing_interval() -> None:
    """A game interval with s not before e raises naming the argument (Req 3.9)."""
    # Player window a < b, but game interval s == e (start not before end).
    with pytest.raises(ValidationError) as excinfo:
        temporal_compat(0, 100, 50, 50)
    named = {fld for _entity, fld, _msg in excinfo.value.failures}
    assert "s" in named, f"temporal_compat must name 's'; got {sorted(named)}"


@pytest.mark.criteria("3.9")
def test_temporal_rejects_nan_argument() -> None:
    """A NaN bound raises naming the argument (Req 3.9)."""
    with pytest.raises(ValidationError) as excinfo:
        temporal_compat(float("nan"), 100, 0, 50)
    named = {fld for _entity, fld, _msg in excinfo.value.failures}
    assert "a" in named, f"temporal_compat must name 'a'; got {sorted(named)}"


_BAD_EDGE_COST = [
    # (d, t, r, alpha, offending_argument)
    (float("inf"), 0.5, 10.0, 0.5, "d"),  # infinite distance
    (1.0, float("nan"), 10.0, 0.5, "t"),  # NaN temporal
    (1.0, 0.5, 0.0, 0.5, "r"),  # r <= 0
    (1.0, 0.5, -5.0, 0.5, "r"),  # r < 0
    (1.0, 0.5, 10.0, 1.5, "alpha"),  # alpha > 1
    (1.0, 0.5, 10.0, -0.1, "alpha"),  # alpha < 0
]


@pytest.mark.criteria("3.9")
@pytest.mark.parametrize("d, t, r, alpha, arg", _BAD_EDGE_COST)
def test_edge_cost_rejects_invalid_arguments(
    d: float, t: float, r: float, alpha: float, arg: str
) -> None:
    """A NaN/infinite value, r <= 0, or alpha outside [0, 1] raises naming it (Req 3.9)."""
    with pytest.raises(ValidationError) as excinfo:
        edge_cost(d, t, r, alpha)
    named = {fld for _entity, fld, _msg in excinfo.value.failures}
    assert arg in named, f"edge_cost must name argument {arg!r}; got {sorted(named)}"


# --------------------------------------------------------------------------- #
# Req 3.10 -- a single source of edge values
# --------------------------------------------------------------------------- #

def _geometry_instance():
    """A small geometry-based Instance (no explicit edges) from the Generator."""
    params = ScenarioParams(
        name="single-source",
        n_players=40,
        n_games=6,
        bbox=(40.6, -74.1, 40.9, -73.8),
        location="mixed",
        n_clusters=2,
        cluster_sd_mi=2.0,
        mixed_uniform_frac=0.3,
        n_fields=3,
        kickoff_slots=(("weekday_evening", 2.0), ("weekend_morning", 1.0)),
        durations_min=(60, 90, 120),
        availability="broad",
        format_mix={"7aside": 1.0},
        formats={"7aside": (5, 7)},
        horizon_days=7,
        epoch_utc="2025-06-02T00:00:00Z",
    )
    return generate(2025, params)


@pytest.mark.criteria("3.10")
def test_graph_edge_values_are_bit_identical_to_scalar_functions() -> None:
    """The graph's d/t/c equal the scalar cost functions bit-for-bit (Req 3.10).

    The Eligibility_Graph arrays are what every Method, the Evaluator, and the
    Metrics_Module read, so if they match the scalar functions exactly, every
    caller sees the same edge values (Req 3.10). ``edge_cost`` is recomputed
    from the graph's own ``d`` and ``t`` to isolate the single-source guarantee.
    """
    inst = _geometry_instance()
    graph = build_graph(inst)
    assert not graph.explicit, "fixture must be geometry-based for the c check"
    assert len(graph.d) > 0, "fixture must have at least one eligible edge"

    players = {p.id: p for p in inst.players}
    games = {g.id: g for g in inst.games}
    r = float(inst.config.radius_mi)
    alpha = float(inst.config.alpha)

    for k in range(len(graph.d)):
        pid = graph.player_ids[int(graph.pi[k])]
        gid = graph.game_ids[int(graph.gj[k])]
        p = players[pid]
        g = games[gid]

        d_scalar = haversine_mi(p.lat, p.lon, g.lat, g.lon)
        a = to_engine_time(p.avail_start, pid, "avail_start")
        b = to_engine_time(p.avail_end, pid, "avail_end")
        s = to_engine_time(g.start, gid, "start")
        e = to_engine_time(g.end, gid, "end")
        t_scalar = temporal_compat(a, b, s, e)
        c_scalar = edge_cost(float(graph.d[k]), float(graph.t[k]), r, alpha)

        assert float(graph.d[k]) == d_scalar, (
            f"edge {pid}->{gid}: graph d {graph.d[k]!r} != scalar {d_scalar!r}"
        )
        assert float(graph.t[k]) == t_scalar, (
            f"edge {pid}->{gid}: graph t {graph.t[k]!r} != scalar {t_scalar!r}"
        )
        assert float(graph.c[k]) == c_scalar, (
            f"edge {pid}->{gid}: graph c {graph.c[k]!r} != scalar {c_scalar!r}"
        )


@pytest.mark.criteria("3.10")
def test_scalar_haversine_equals_one_element_vectorized() -> None:
    """Scalar haversine_mi equals the 1-element haversine_mi_np bit-for-bit (Req 3.10)."""
    for lat1, lon1, lat2, lon2 in (
        (40.0, -74.0, 41.0, -73.0),
        (0.0, 0.0, 0.0, 0.0),
        (-33.9, 18.4, 51.5, -0.1),
    ):
        scalar = haversine_mi(lat1, lon1, lat2, lon2)
        vector = float(haversine_mi_np(lat1, lon1, lat2, lon2))
        assert scalar == vector, (
            f"scalar {scalar!r} != 1-element vectorized {vector!r} "
            f"for ({lat1}, {lon1})->({lat2}, {lon2})"
        )
        assert math.isfinite(scalar)
