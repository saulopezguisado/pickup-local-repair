# Feature: s2-research-engine, Property 20: Baselines are feasible and deterministic
"""Property test: Baselines B1-B4 are feasible and deterministic (Req 8.5, 8.7, 8.9).

**Property 20: Baselines are feasible and deterministic.**

For any valid Instance and Config, B1, B2, B3, and B4 each produce a
Raw_Assignment that the Evaluator scores with zero Constraint_Violations of every
type (so it is feasible) and in which no Player is assigned to more than one Game
(at most one Game per Player); and a second run with the same Instance and Config
returns a Raw_Assignment identical to the first (determinism).

What each requirement contributes to the assertions:

* **Req 8.5** -- "FOR ALL valid Instances and Configs, WHEN B1, B2, B3, or B4
  produces a Raw_Assignment, THE Evaluator SHALL report zero
  Constraint_Violations of every type (invariant property)." The test runs every
  baseline on a varied, Generator-produced Instance and asserts
  ``result.evaluation.feasible`` is True and all four per-type violation counts
  (``ineligible``, ``over_capacity``, ``overlap``, ``duplicate``) are zero. Zero
  overlap/duplicate violations is exactly the "at most one Game per Player"
  guarantee stated in Property 20, and the test also checks that directly on the
  Raw_Assignment (no Player id appears with two distinct Game ids, and no pair is
  repeated).

* **Req 8.7** -- "WHEN any Baseline is run twice with the same Instance and
  Config (including the seed), THE Baseline SHALL return identical
  Raw_Assignments." The test calls each baseline twice on the *same* players,
  games, and config and asserts the two ``result.raw`` tuples are identical
  (order and all).

* **Req 8.9** -- "IF the Eligibility_Graph of an Instance contains zero
  Eligible_Edges, THEN each of B1, B2, B3, and B4 SHALL return an empty
  Raw_Assignment in which every Player is unassigned, without raising an error."
  A dedicated example builds an Instance whose geometry guarantees zero edges
  (players sit beyond the search radius from every game) and asserts |E| = 0 and
  ``result.raw == ()`` for every baseline, with no exception raised.

Strategy. Valid Instances are produced by reusing the Generator strategy pattern
from the Stage 1 Generator property test (``tests/stage1/test_prop_generator``):
a Hypothesis ``_scenario`` composite varies location distribution, availability
preset, kickoff-slot mix, format mix with per-format (L, U), bounding box,
horizon, field count, and durations, and ``generate(seed, params)`` returns a
validated :class:`engine.Instance`. The baselines are resolved by identifier via
:func:`engine.get_method` ("B1".."B4") and called as
``match(instance.players, instance.games, instance.config)``. Player counts and
game counts are kept at the small end of the required ranges so B3's OR-Tools
min-cost-flow solve stays fast across the generated examples.

**Validates: Requirements 8.5, 8.7, 8.9**

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine import Config, Game, Instance, Player, get_method
from engine.eligibility import build_graph
from evaluation.generator import (
    AVAILABILITY_PRESETS,
    KICKOFF_SLOT_LABELS,
    ScenarioParams,
    generate,
)

UTC = timezone.utc

# The four Baselines under test (Req 8.5, 8.7, 8.9); B5 is the exact solver and
# is covered by its own property, so it is intentionally excluded here.
_BASELINE_IDS = ("B1", "B2", "B3", "B4")

_EPOCH_UTC = "2024-01-01T00:00:00Z"


# --------------------------------------------------------------------------- #
# Generator strategy (mirrors tests/stage1/test_prop_generator._scenario)
# --------------------------------------------------------------------------- #
# A realistic recreational-soccer format table with valid 1 <= L <= U. Keys here
# feed both ``formats`` and ``format_mix`` so every mix key resolves.
_FORMAT_TABLE = {
    "5aside": (3, 5),
    "7aside": (5, 7),
    "9aside": (7, 9),
    "11aside": (8, 11),
}


@st.composite
def _bbox(draw: st.DrawFn) -> tuple[float, float, float, float]:
    """A small valid bbox: lat in [-90, 90], lon in [-180, 180], min <= max."""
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
    """A valid ScenarioParams. Sizes are kept small so B3's flow solve stays fast.

    Player counts cover the low end of the required 50-1000 range and game counts
    the low end of the 5-100 range (Req 7.8); capping here bounds runtime only.
    """
    n_players = draw(st.integers(min_value=50, max_value=120))
    n_games = draw(st.integers(min_value=5, max_value=15))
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
def _assert_no_overlapping_games_per_player(
    raw: tuple[tuple[str, str], ...], games
) -> None:
    """No pair repeats, and no Player holds two Games that overlap in time.

    Overlap rule (decision D1): a Player may hold several Games whose time windows
    do not overlap. Two Games overlap when max(start) < min(end); games that only
    touch at an endpoint do not overlap (spec Req 4.5).
    """
    seen_pairs: set[tuple[str, str]] = set()
    games_by_player: dict[str, list[str]] = {}
    for pid, gid in raw:
        assert (pid, gid) not in seen_pairs, (
            f"Raw_Assignment repeats pair {(pid, gid)!r} (duplicate)"
        )
        seen_pairs.add((pid, gid))
        games_by_player.setdefault(pid, []).append(gid)

    window = {g.id: (g.start, g.end) for g in games}
    for pid, held in games_by_player.items():
        for a in range(len(held)):
            for b in range(a + 1, len(held)):
                sa, ea = window[held[a]]
                sb, eb = window[held[b]]
                assert not (max(sa, sb) < min(ea, eb)), (
                    f"Player {pid!r} holds overlapping Games {held[a]!r} and {held[b]!r}"
                )


def _assert_feasible(result, baseline_id: str) -> None:
    """Every Constraint_Violation count is zero and ``feasible`` is True (Req 8.5)."""
    ev = result.evaluation
    assert ev.violations == {
        "ineligible": 0,
        "over_capacity": 0,
        "overlap": 0,
        "duplicate": 0,
    }, f"{baseline_id} produced violations: {ev.violations}"
    assert ev.feasible is True, f"{baseline_id} result marked infeasible"


# --------------------------------------------------------------------------- #
# Property 20: feasibility + determinism on generated valid Instances
# (Req 8.5, 8.7)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("8.5", "8.7", "8.9")
@given(seed=st.integers(min_value=0, max_value=2**31 - 1), params=_scenario())
def test_baselines_feasible_and_deterministic(
    seed: int, params: ScenarioParams
) -> None:
    """B1-B4 are feasible (Req 8.5) and deterministic (Req 8.7) on valid Instances."""
    inst = generate(seed, params)

    for baseline_id in _BASELINE_IDS:
        match = get_method(baseline_id)

        first = match(inst.players, inst.games, inst.config)
        # Feasibility: zero violations of every type (Req 8.5).
        _assert_feasible(first, baseline_id)
        # No two overlapping Games per Player (overlap rule, decision D1).
        _assert_no_overlapping_games_per_player(first.raw, inst.games)

        # Determinism: a second run with the same Instance and Config (including
        # the seed) returns an identical Raw_Assignment (Req 8.7).
        second = match(inst.players, inst.games, inst.config)
        assert second.raw == first.raw, (
            f"{baseline_id} is non-deterministic: a second run on the same "
            f"Instance and Config returned a different Raw_Assignment"
        )


# --------------------------------------------------------------------------- #
# Property 20: empty Eligibility_Graph -> empty Raw_Assignment (Req 8.9)
# --------------------------------------------------------------------------- #
def _zero_edge_instance() -> Instance:
    """A valid Instance whose Eligibility_Graph has zero Eligible_Edges.

    Every Player sits at (0, 0); every Game sits at (0, 179), roughly half the
    globe away. With a modest search radius the Haversine_Distance of every
    (Player, Game) pair far exceeds ``r``, so no pair clears the distance filter
    and |E| = 0 regardless of time windows. The Instance is otherwise valid, so
    constructing it does not raise.
    """
    base = 1_700_000_000  # 2023-11-14T22:13:20Z, whole seconds, aware UTC
    hour = 3_600
    day = 86_400

    players = tuple(
        Player(
            id=f"p{i}",
            lat=0.0,
            lon=0.0,
            avail_start=datetime.fromtimestamp(base - day, tz=UTC),
            avail_end=datetime.fromtimestamp(base + 3 * day, tz=UTC),
        )
        for i in range(5)
    )
    games = tuple(
        Game(
            id=f"g{j}",
            lat=0.0,
            lon=179.0,
            start=datetime.fromtimestamp(base + j * hour, tz=UTC),
            end=datetime.fromtimestamp(base + (j + 1) * hour, tz=UTC),
            min_players=3,
            max_players=7,
        )
        for j in range(3)
    )
    config = Config(
        radius_mi=10.0,
        tau=0.1,
        alpha=0.5,
        beta=0.0,
        gamma=0.0,
        seed=0,
    )
    return Instance(players=players, games=games, config=config)


@pytest.mark.criteria("8.5", "8.7", "8.9")
def test_baselines_empty_graph_empty_assignment() -> None:
    """A zero-edge Instance yields an empty Raw_Assignment for every baseline (Req 8.9)."""
    inst = _zero_edge_instance()

    # Precondition: the Eligibility_Graph really has zero edges.
    graph = build_graph(inst)
    assert int(graph.pi.size) == 0, "fixture Instance unexpectedly has Eligible_Edges"

    for baseline_id in _BASELINE_IDS:
        match = get_method(baseline_id)
        # No exception is raised (Req 8.9).
        result = match(inst.players, inst.games, inst.config)

        assert result.n_edges == 0, f"{baseline_id}: expected |E| = 0"
        # Empty Raw_Assignment: every Player is unassigned (Req 8.9).
        assert result.raw == (), (
            f"{baseline_id}: expected empty Raw_Assignment on a zero-edge "
            f"Instance, got {result.raw!r}"
        )
        # An empty assignment is trivially feasible (Req 8.5).
        _assert_feasible(result, baseline_id)
