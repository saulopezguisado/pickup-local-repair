# Feature: s2-research-engine, Property 23: Proposed_Static is feasible and never releases players
"""Property test: Proposed_Static is feasible and never releases players.

**Property 23: Proposed_Static is feasible and never releases players.**

For any valid Instance and Config, with no flag or exactly one of the static
ablation flags, Proposed_Static's Raw_Assignment has zero Constraint_Violations;
with minimum-roster enforcement on, every Game with nⱼ ≥ 1 satisfies
Lⱼ ≤ nⱼ ≤ Uⱼ and the Final_Assignment equals the Raw_Assignment (the Evaluator
releases zero Players).

What each requirement contributes to the assertions:

* **Req 10.2** -- "WHEN Proposed_Static or any of its Ablation_Variants returns a
  Raw_Assignment, THE Evaluator SHALL report a count of zero for every
  Constraint_Violation type." The test resolves the full Proposed Method *and*
  the three static-ablation ids (``no_distance``, ``no_temporal``,
  ``no_min_roster``) via :func:`engine.get_method`, runs each on a varied,
  Generator-produced Instance, and asserts ``result.evaluation.feasible`` is True
  with all four per-type violation counts (``ineligible``, ``over_capacity``,
  ``overlap``, ``duplicate``) equal to zero. Zero ``overlap`` and ``duplicate``
  counts are exactly the "no Player holds two Overlapping_Games (nor the same
  Game twice)" clause of Property 23, which the test also checks directly on the
  Raw_Assignment using the Eligibility_Graph's Overlapping_Games pairs.

* **Req 10.7** -- "WHILE minimum-roster enforcement is enabled, THE
  Proposed_Static SHALL output a Raw_Assignment in which every Game with nⱼ ≥ 1
  satisfies Lⱼ ≤ nⱼ ≤ Uⱼ, so that the Evaluator releases zero Players for this
  Method." For the full Proposed Method and the ``no_distance`` / ``no_temporal``
  variants (min-roster is on for all three), the test asserts every Game that has
  at least one Player in the Raw_Assignment satisfies Lⱼ ≤ nⱼ ≤ Uⱼ. Under
  ``no_min_roster`` the roster target is 1, so the Lⱼ bound is intentionally not
  asserted; the per-type violation counts (incl. ``over_capacity``) are still
  zero for it.

* **Req 10.8** -- "IF no Game can reach Lⱼ (including the cases |E| = 0, |P| = 0,
  or |G| = 0), THEN THE Proposed_Static SHALL return without raising an error a
  result with an empty Final_Assignment, zero Formed_Games, unfilled positions
  equal to Uⱼ for every Game, and every Player with at least one Eligible_Edge
  listed as a Waitlisted_Player." A dedicated zero-edge example asserts exactly
  this for every static-capable Proposed id, and the "never releases players"
  guarantee is checked everywhere as Final_Assignment == Raw_Assignment whenever
  min-roster enforcement is on: a Player placed on a surviving roster by the
  heuristic is never dropped by the Evaluator, because the design builds rosters
  overlap-aware and releases a whole Game only when it cannot reach Lⱼ (so no
  partial-release of individual Players ever occurs).

Strategy. Valid Instances are produced by reusing the Generator strategy pattern
from the Stage 1 / Stage 3 property tests (``_scenario``): a Hypothesis composite
varies location distribution, availability preset, kickoff-slot mix, format mix
with per-format (L, U), bounding box, horizon, field count, and durations, and
``generate(seed, params)`` returns a validated :class:`engine.Instance`.
Proposed_Static and its static ablations are resolved by identifier via
:func:`engine.get_method` and called as
``match(instance.players, instance.games, instance.config)``. Sizes are kept at
the small end of the required ranges to bound runtime; the heuristic is
polynomial so no solver profile is needed.

**Validates: Requirements 10.2, 10.7, 10.8**

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

from collections import Counter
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

# The full Proposed Method and the three static-ablation ids (Req 10.2, 10.6).
# The dynamic-ablation ids (no_recovery, no_churn_penalty) resolve to
# proposed_dynamic and are out of scope for this static-feasibility property.
_PROPOSED_STATIC_IDS = (
    "Proposed",
    "Proposed-no_distance",
    "Proposed-no_temporal",
    "Proposed-no_min_roster",
)

# The subset for which minimum-roster enforcement is ON (so Req 10.7 applies:
# every Game with nⱼ ≥ 1 must satisfy Lⱼ ≤ nⱼ ≤ Uⱼ). The no_min_roster variant
# deliberately lowers the target to 1 and skips step 5, so Lⱼ is not asserted
# for it.
_MIN_ROSTER_ON_IDS = (
    "Proposed",
    "Proposed-no_distance",
    "Proposed-no_temporal",
)

_EPOCH_UTC = "2024-01-01T00:00:00Z"

_ZERO_VIOLATIONS = {
    "ineligible": 0,
    "over_capacity": 0,
    "overlap": 0,
    "duplicate": 0,
}


# --------------------------------------------------------------------------- #
# Generator strategy (mirrors tests/stage3/test_prop_baselines._scenario)
# --------------------------------------------------------------------------- #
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
    """A valid ScenarioParams. Sizes are kept small to bound runtime.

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
def _assert_feasible(result, method_id: str) -> None:
    """Every Constraint_Violation count is zero and ``feasible`` is True (Req 10.2)."""
    ev = result.evaluation
    assert ev.violations == _ZERO_VIOLATIONS, (
        f"{method_id} produced violations: {ev.violations}"
    )
    assert ev.feasible is True, f"{method_id} result marked infeasible"


def _assert_no_overlapping_games_per_player(
    raw: tuple[tuple[str, str], ...], inst: Instance
) -> None:
    """No Player holds two Overlapping_Games, nor the same Game twice (Req 10.7).

    Checked directly on the Raw_Assignment against the Eligibility_Graph's
    Overlapping_Games pairs -- this is exactly what forces the Evaluator's
    ``overlap`` and ``duplicate`` counts to zero. ``overlap_pairs`` holds each
    unordered Game-id pair once; we expand it into a symmetric lookup.
    """
    graph = build_graph(inst)
    overlap_of: dict[str, set[str]] = {}
    for pair in graph.overlap_pairs:
        a, b = tuple(pair)
        overlap_of.setdefault(a, set()).add(b)
        overlap_of.setdefault(b, set()).add(a)

    games_of_player: dict[str, list[str]] = {}
    for pid, gid in raw:
        held = games_of_player.setdefault(pid, [])
        # The same Game twice would be a type-(d) duplicate violation.
        assert gid not in held, (
            f"Player {pid!r} assigned to Game {gid!r} more than once (duplicate)"
        )
        # A Game overlapping one already held would be a type-(c) overlap.
        for other in held:
            assert other not in overlap_of.get(gid, ()), (
                f"Player {pid!r} holds Overlapping_Games {other!r} and {gid!r}"
            )
        held.append(gid)


def _roster_sizes(raw: tuple[tuple[str, str], ...]) -> Counter:
    """nⱼ per Game id from a Raw_Assignment."""
    return Counter(gid for _pid, gid in raw)


def _assert_bounds_and_no_release(result, inst: Instance, method_id: str) -> None:
    """Every Game with nⱼ ≥ 1 satisfies Lⱼ ≤ nⱼ ≤ Uⱼ and no Player is released.

    This is the min-roster-on half of Property 23 (Req 10.7): with enforcement on
    the heuristic never emits a partially filled, non-viable Game, so the
    Evaluator keeps every assigned Player -- Final_Assignment equals the
    Raw_Assignment and zero Players are released.
    """
    lower = {g.id: int(g.min_players) for g in inst.games}
    upper = {g.id: int(g.max_players) for g in inst.games}
    sizes = _roster_sizes(result.raw)

    for gid, n in sizes.items():
        assert n >= 1
        assert lower[gid] <= n <= upper[gid], (
            f"{method_id}: Game {gid!r} has nⱼ = {n}, outside "
            f"[{lower[gid]}, {upper[gid]}]"
        )

    # Never releases Players: the Final_Assignment equals the Raw_Assignment, so
    # every Player the heuristic placed survives into the Final (Req 10.7, 10.8).
    final = result.evaluation.final
    raw_set = frozenset(result.raw)
    assert final == raw_set, (
        f"{method_id}: Final_Assignment differs from Raw_Assignment -- "
        f"the Evaluator released Players (released={raw_set - final!r}, "
        f"added={final - raw_set!r})"
    )


# --------------------------------------------------------------------------- #
# Property 23: feasibility + no-release on generated valid Instances
# (Req 10.2, 10.7)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("10.2", "10.7", "10.8")
@given(seed=st.integers(min_value=0, max_value=2**31 - 1), params=_scenario())
def test_proposed_static_feasible_and_never_releases(
    seed: int, params: ScenarioParams
) -> None:
    """Proposed_Static and its static ablations are feasible and release no Players."""
    inst = generate(seed, params)

    for method_id in _PROPOSED_STATIC_IDS:
        match = get_method(method_id)
        result = match(inst.players, inst.games, inst.config)

        # Req 10.2: zero violations of every type for Proposed and each ablation.
        _assert_feasible(result, method_id)
        # Overlap/duplicate half of feasibility, checked directly (Req 10.7).
        _assert_no_overlapping_games_per_player(result.raw, inst)

        if method_id in _MIN_ROSTER_ON_IDS:
            # Req 10.7: with enforcement on, every non-empty Game is viable and
            # the Evaluator releases zero Players (Final == Raw).
            _assert_bounds_and_no_release(result, inst, method_id)
        else:
            # no_min_roster: Lⱼ is intentionally relaxed to a target of 1, but no
            # Game may exceed Uⱼ (that is still a type-(b) over_capacity
            # violation, already asserted zero above).
            upper = {g.id: int(g.max_players) for g in inst.games}
            for gid, n in _roster_sizes(result.raw).items():
                assert n <= upper[gid], (
                    f"{method_id}: Game {gid!r} over capacity (nⱼ = {n} > "
                    f"Uⱼ = {upper[gid]})"
                )


# --------------------------------------------------------------------------- #
# Property 23 / Req 10.8: empty Eligibility_Graph -> empty Final, all waitlisted
# --------------------------------------------------------------------------- #
def _zero_edge_instance() -> Instance:
    """A valid Instance whose Eligibility_Graph has zero Eligible_Edges.

    Every Player sits at (0, 0); every Game sits at (0, 179), roughly half the
    globe away, so the Haversine_Distance of every (Player, Game) pair far
    exceeds the search radius and |E| = 0 regardless of time windows. The
    Instance is otherwise valid, so constructing it does not raise.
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
        for i in range(6)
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


@pytest.mark.criteria("10.2", "10.7", "10.8")
def test_proposed_static_zero_edge_empty_final_all_waitlisted() -> None:
    """A zero-edge Instance yields an empty Final with zero Formed_Games (Req 10.8).

    No Player has an Eligible_Edge, so with |E| = 0 the Waitlisted_Player set is
    empty too (only Players with at least one Eligible_Edge are waitlisted,
    Req 10.8). Every static-capable Proposed id returns without raising, with an
    empty Final_Assignment, zero Formed_Games, and unfilled = Uⱼ per Game.
    """
    inst = _zero_edge_instance()

    # Precondition: the Eligibility_Graph really has zero edges.
    graph = build_graph(inst)
    assert int(graph.pi.size) == 0, "fixture Instance unexpectedly has Eligible_Edges"

    upper = {g.id: int(g.max_players) for g in inst.games}

    for method_id in _PROPOSED_STATIC_IDS:
        match = get_method(method_id)
        # No exception is raised (Req 10.8).
        result = match(inst.players, inst.games, inst.config)
        ev = result.evaluation

        assert result.n_edges == 0, f"{method_id}: expected |E| = 0"
        # Feasible by vacuity; and empty Raw -> empty Final (Req 10.2, 10.8).
        _assert_feasible(result, method_id)
        assert result.raw == (), (
            f"{method_id}: expected empty Raw_Assignment, got {result.raw!r}"
        )
        assert ev.final == frozenset(), f"{method_id}: expected empty Final"
        assert ev.formed == frozenset(), f"{method_id}: expected zero Formed_Games"
        # Unfilled = Uⱼ for every Game (Req 10.8).
        assert dict(ev.unfilled) == upper, (
            f"{method_id}: unfilled != Uⱼ per Game: {dict(ev.unfilled)!r}"
        )
        # No Player has an Eligible_Edge, so none is waitlisted (Req 10.8).
        assert ev.waitlisted == frozenset(), (
            f"{method_id}: expected empty waitlist on a zero-edge Instance"
        )
