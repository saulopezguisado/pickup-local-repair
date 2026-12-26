# Feature: s2-research-engine, Property 14: Evaluator objective matches a reference recomputation
"""Property test: the Evaluator's objectives match an independent recomputation (Req 5.9).

**Property 14: Evaluator objective matches a reference recomputation.**

For any Raw_Assignment of a valid Instance and any optional prior assignment
x⁰, the :func:`engine.evaluator.evaluate` result's objectives equal a
straightforward reference recomputation within 1e-9, independent of any
objective a Method might report:

(a) the lexicographic **Static_Objective** ``(|formed|, Σ (1 − c) x over
    Final)`` -- primary level is the Formed_Game count, secondary level is the
    total assignment quality over the Final_Assignment (Req 5.9);

(b) with a prior x⁰, the lexicographic **Dynamic_Objective** ``(|formed|,
    Σ (1 − c) x − γ · |Final △ x⁰|)`` -- the secondary level subtracts γ times
    the size of the symmetric difference of (player, game) pairs between Final
    and x⁰; the primary level is unchanged (Glossary Dynamic_Objective, Req 5.9);

(c) the **Weighted_Variant** ``Z_β = |formed| + β · Σ (1 − c) x`` is present and
    matches the reference **only** when ``weighted_variant=True``, and is
    ``None`` otherwise (Req 5.9);

(d) a ``reported_obj`` passed to the Evaluator never changes any of these
    values -- the Evaluator's objective is computed solely from the Final
    assignment, so passing a deliberately wrong reported objective leaves the
    static/dynamic/weighted values identical (Req 5.9, independence clause).

**Validates: Requirements 5.9**

The reference recomputation here is independent of the Evaluator's own objective
code path: it reclassifies each Game from distinct-player counts, rebuilds the
Final_Assignment as the deduplicated formed-game pairs, and recomputes
Σ (1 − c), the dynamic penalty, and Z_β directly from an edge-cost map read off
the graph arrays. It does not call :mod:`engine.evaluator`'s objective helpers.
Edge costs are read from the same graph arrays the Evaluator uses, which is the
single source of edge values the property is defined against (not an alternate
cost formula); the independence being tested is the *objective aggregation*, not
the per-edge cost.

Raw_Assignments are built only from Eligible_Edges (plus optional duplicate and
extra-copy entries) so that assignments are feasible or feasible-with-duplicates
and a healthy fraction of Games actually form; this exercises the objective on
non-trivial Final_Assignments rather than the all-empty case. Uses the
registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine.eligibility import EligibilityGraph, build_graph
from engine.evaluator import evaluate
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

# Objectives are plain float aggregations over the same graph arrays, so exact
# agreement is expected; 1e-9 absolute guards against incidental summation-order
# float differences without masking a real divergence (Property 14 tolerance).
_ABS_TOL = 1e-9

# Whole-second epoch range (a few-day span) so player windows and game intervals
# frequently overlap and a mix of eligible edges arises (Req 1.10 whole seconds).
_DAY = 86_400
_MIN_EPOCH = 1_700_000_000  # 2023-11-14T22:13:20Z
_MAX_EPOCH = _MIN_EPOCH + 7 * _DAY

# Coordinates spread so some pairs fall inside and some outside the radius.
_lat = st.floats(min_value=-80.0, max_value=80.0, allow_nan=False, allow_infinity=False)
_lon = st.floats(
    min_value=-170.0, max_value=170.0, allow_nan=False, allow_infinity=False
)


def _whole_second_utc(sec: int) -> datetime:
    """Aware UTC datetime with zero microseconds from an epoch second (Req 1.10)."""
    return datetime.fromtimestamp(sec, tz=UTC)


@st.composite
def _window(draw: st.DrawFn) -> tuple[datetime, datetime]:
    """A (start, end) pair of whole-second aware UTC datetimes with start < end."""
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
    # Small rosters so some games actually form from a handful of eligible
    # players (large L would leave every game not-formed and the secondary
    # objective trivially empty).
    lo = draw(st.integers(min_value=1, max_value=3))
    hi = draw(st.integers(min_value=lo, max_value=5))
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
    """A valid Config; a generous radius and modest tau yield many eligible edges.

    ``beta`` and ``gamma`` are drawn across their valid ranges because the
    Weighted_Variant and Dynamic_Objective read them; the other fields take
    valid values that do not affect the objective recomputation.
    """
    return Config(
        radius_mi=draw(
            st.floats(min_value=200.0, max_value=8000.0, allow_nan=False, allow_infinity=False)
        ),
        tau=draw(
            st.floats(min_value=1e-6, max_value=0.5, allow_nan=False, allow_infinity=False)
        ),
        alpha=draw(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
        ),
        beta=draw(
            st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False)
        ),
        gamma=draw(
            st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False)
        ),
        seed=draw(st.integers(min_value=0, max_value=2**31 - 1)),
    )


@st.composite
def _instance(draw: st.DrawFn) -> Instance:
    """Generate a valid geometry-based Instance (distinct ids, no explicit edges)."""
    n_players = draw(st.integers(min_value=1, max_value=8))
    n_games = draw(st.integers(min_value=1, max_value=4))

    players = tuple(draw(_player(f"p{i}")) for i in range(n_players))
    games = tuple(draw(_game(f"g{j}")) for j in range(n_games))
    config = draw(_config())

    return Instance(players=players, games=games, config=config)


def _eligible_edges(graph: EligibilityGraph) -> list[tuple[str, str]]:
    """All Eligible_Edges as ``(player_id, game_id)`` pairs read from the graph."""
    return [
        (graph.player_ids[int(graph.pi[k])], graph.game_ids[int(graph.gj[k])])
        for k in range(graph.pi.shape[0])
    ]


def _edge_cost_map(graph: EligibilityGraph) -> dict[tuple[str, str], float]:
    """Map each Eligible_Edge ``(player_id, game_id)`` to its Edge_Cost c.

    Read straight from the graph's ``c`` array -- the single source of edge
    values (Req 3.10) -- without recomputing any cost formula.
    """
    out: dict[tuple[str, str], float] = {}
    for k in range(graph.pi.shape[0]):
        pid = graph.player_ids[int(graph.pi[k])]
        gid = graph.game_ids[int(graph.gj[k])]
        out[(pid, gid)] = float(graph.c[k])
    return out


@st.composite
def _assignment(
    draw: st.DrawFn, eligible: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """A Raw_Assignment drawn from the Eligible_Edges, optionally with repeats.

    Builds an ordered list of (player, game) pairs chosen from ``eligible`` so
    every pair is an Eligible_Edge (keeping the assignment feasible apart from
    the duplicates deliberately added). A random subset is selected, then a few
    entries may be duplicated to exercise de-duplication inside the objective
    (duplicates must not inflate the secondary quality term). Returns an empty
    list when there are no eligible edges.
    """
    if not eligible:
        return []
    k = draw(st.integers(min_value=0, max_value=len(eligible)))
    chosen = draw(
        st.lists(
            st.sampled_from(eligible),
            min_size=k,
            max_size=k,
            unique=True,
        )
    )
    # Optionally append a few duplicate copies of already-chosen pairs.
    if chosen:
        extra = draw(
            st.lists(st.sampled_from(chosen), min_size=0, max_size=3)
        )
        chosen = chosen + extra
    return list(chosen)


def _reference_objectives(
    inst: Instance,
    cost_of: dict[tuple[str, str], float],
    raw: list[tuple[str, str]],
    prior: frozenset | None,
    gamma: float,
    beta: float,
) -> dict[str, object]:
    """Independently recompute the objectives from first principles (Req 5.9).

    Mirrors the Glossary definitions without calling the Evaluator's objective
    helpers:

    * classify each Game formed iff L_j <= (distinct players) <= U_j;
    * Final = deduplicated pairs whose Game is formed;
    * static = ``(|formed|, Σ (1 − c) over Final)``;
    * dynamic (given a prior) = ``(|formed|, Σ (1 − c) − γ · |Final △ x⁰|)``;
    * Z_β = ``|formed| + β · Σ (1 − c)``.
    """
    games_by_id = {g.id: g for g in inst.games}

    # Distinct players per game.
    distinct: dict[str, set] = {gid: set() for gid in games_by_id}
    for pid, gid in raw:
        distinct[gid].add(pid)

    formed = {
        gid
        for gid, g in games_by_id.items()
        if g.min_players <= len(distinct[gid]) <= g.max_players
    }

    # Final = unique (player, game) pairs restricted to formed games.
    final = {(pid, gid) for pid, gid in raw if gid in formed}

    secondary_quality = sum(1.0 - cost_of[(pid, gid)] for pid, gid in final)
    n_formed = len(formed)

    static = (n_formed, secondary_quality)
    weighted = float(n_formed) + beta * secondary_quality

    dynamic: tuple | None = None
    if prior is not None:
        sym_diff = final.symmetric_difference(prior)
        dynamic = (n_formed, secondary_quality - gamma * len(sym_diff))

    return {
        "static": static,
        "dynamic": dynamic,
        "weighted": weighted,
        "secondary": secondary_quality,
        "formed": n_formed,
    }


@pytest.mark.criteria("5.9")
@given(data=st.data())
def test_evaluator_objective_matches_reference(data: st.DataObject) -> None:
    """evaluate(...)'s static/dynamic/weighted objectives match a reference recompute."""
    inst = data.draw(_instance(), label="instance")
    graph = build_graph(inst)
    cost_of = _edge_cost_map(graph)
    eligible = _eligible_edges(graph)

    raw = data.draw(_assignment(eligible), label="raw")

    # Optionally build a prior x⁰ from the eligible edges to exercise the
    # Dynamic_Objective; None exercises the static-only path.
    use_prior = data.draw(st.booleans(), label="use_prior")
    prior: frozenset | None = None
    if use_prior and eligible:
        prior_pairs = data.draw(
            st.lists(st.sampled_from(eligible), min_size=0, max_size=len(eligible), unique=True),
            label="prior",
        )
        prior = frozenset(prior_pairs)

    weighted_variant = data.draw(st.booleans(), label="weighted_variant")

    # A deliberately wrong reported objective must not change any Evaluator
    # value (the objective is computed from Final, not from the report).
    reported_obj = data.draw(
        st.one_of(
            st.none(),
            st.tuples(
                st.integers(min_value=-5, max_value=50),
                st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
            ),
        ),
        label="reported_obj",
    )

    result = evaluate(
        inst,
        graph,
        raw,
        prior=prior,
        reported_obj=reported_obj,
        weighted_variant=weighted_variant,
    )

    ref = _reference_objectives(
        inst,
        cost_of,
        raw,
        prior,
        gamma=float(inst.config.gamma),
        beta=float(inst.config.beta),
    )

    # (a) Static_Objective: primary (formed count) exact, secondary within tol.
    assert result.static_obj[0] == ref["static"][0], (
        f"static primary (formed count) mismatch: "
        f"{result.static_obj[0]} vs {ref['static'][0]}"
    )
    assert abs(result.static_obj[1] - ref["static"][1]) <= _ABS_TOL, (
        f"static secondary Σ(1−c) mismatch: "
        f"{result.static_obj[1]!r} vs {ref['static'][1]!r}"
    )

    # (b) Dynamic_Objective present iff a prior was supplied; values match.
    if prior is None:
        assert result.dynamic_obj is None, (
            "dynamic_obj should be None without a prior assignment"
        )
    else:
        assert result.dynamic_obj is not None, (
            "dynamic_obj should be present with a prior assignment"
        )
        assert result.dynamic_obj[0] == ref["dynamic"][0], (
            f"dynamic primary (formed count) mismatch: "
            f"{result.dynamic_obj[0]} vs {ref['dynamic'][0]}"
        )
        assert abs(result.dynamic_obj[1] - ref["dynamic"][1]) <= _ABS_TOL, (
            f"dynamic secondary mismatch: "
            f"{result.dynamic_obj[1]!r} vs {ref['dynamic'][1]!r}"
        )

    # (c) Weighted_Variant present iff requested; value matches, else None.
    if weighted_variant:
        assert result.weighted_obj is not None, (
            "weighted_obj should be present when weighted_variant=True"
        )
        assert abs(result.weighted_obj - ref["weighted"]) <= _ABS_TOL, (
            f"weighted Z_β mismatch: {result.weighted_obj!r} vs {ref['weighted']!r}"
        )
    else:
        assert result.weighted_obj is None, (
            "weighted_obj should be None when weighted_variant is not requested"
        )

    # (d) Independence: the objectives above are computed from Final only, never
    # from reported_obj. Re-evaluate with no reported objective and confirm the
    # static/dynamic/weighted values are identical.
    baseline = evaluate(
        inst,
        graph,
        raw,
        prior=prior,
        reported_obj=None,
        weighted_variant=weighted_variant,
    )
    assert result.static_obj[0] == baseline.static_obj[0]
    assert abs(result.static_obj[1] - baseline.static_obj[1]) <= _ABS_TOL
    assert (result.dynamic_obj is None) == (baseline.dynamic_obj is None)
    if result.dynamic_obj is not None:
        assert result.dynamic_obj[0] == baseline.dynamic_obj[0]
        assert abs(result.dynamic_obj[1] - baseline.dynamic_obj[1]) <= _ABS_TOL
    assert (result.weighted_obj is None) == (baseline.weighted_obj is None)
    if result.weighted_obj is not None:
        assert abs(result.weighted_obj - baseline.weighted_obj) <= _ABS_TOL
