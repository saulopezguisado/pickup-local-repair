# Feature: s2-research-engine, Property 26: Dynamic events are local and feasible
"""Property test: Proposed_Dynamic events are local and feasible.

**Property 26: Dynamic events are local and feasible.**

For any feasible starting assignment x⁰ produced by Proposed_Static and any
single cancellation or arrival event handled by the Proposed_Dynamic handler
(:class:`engine.methods.proposed_dynamic.ProposedDynamicHandler`), the post-event
Raw_Assignment satisfies two guarantees:

* **FEASIBILITY (Req 11.7).** The Evaluator reports zero Constraint_Violations
  for the result: every surviving pair is an Eligible_Edge, no Game exceeds its
  capacity Uⱼ, no Player holds two Overlapping_Games (nor the same Game twice),
  and -- because every donor move obeys the ``n_k − 1 ≥ L_k`` condition -- every
  Game that donated a Player stays at or above its own Lₖ.

* **LOCALITY (Req 11.1, 11.2, 11.3, 11.4, 11.5, 11.12).** Only the Games that
  Algorithm 2 is allowed to touch may differ from x⁰:
  - a **rejected** cancellation (unknown Player, or a Player holding no Game with
    kickoff later than the event) changes nothing -- the assignment equals x⁰ and
    churn = reassignments = 0 (Req 11.12);
  - a cancellation that leaves the affected Game at ``n_j ≥ L_j`` changes nothing
    beyond removing the cancelling Player, and records churn = reassignments = 0
    (Req 11.2);
  - a cancellation that drops the affected Game below Lⱼ may differ from x⁰ only
    on the affected Game ``j`` and the donor Games that lost a Player to it
    (Req 11.1, 11.3, 11.4);
  - an arrival may differ from x⁰ only on in-scope Games and donor Games (D6) -- those with kickoff
    later than the event that share an Eligible_Edge with the arriving entity
    (plus any pending Game, empty for a single event starting from a clean
    static assignment) (Req 11.5).

What each requirement contributes to the assertions:

* **Req 11.1** -- a cancellation takes x⁰ as the prior assignment and removes the
  cancelling Player from the future Game it identifies. The test asserts the
  cancelling Player holds no future Game after the event and that it is the
  reported ``affected_game``.
* **Req 11.2** -- when the affected Game stays viable, the test asserts
  ``removed`` is exactly the cancelling Player's future pairs, ``added`` is empty,
  every other pair equals x⁰, and ``churn == reassignments == 0``.
* **Req 11.3 / 11.4** -- when the affected Game drops below Lⱼ, the only Games that
  may change are ``j`` and the donor Games; the test derives the changed-Game set
  from the symmetric difference with x⁰ and asserts it is a subset of
  ``{affected} ∪ donors``, where donors are read from the record's ``removed``
  pairs. Donor viability (``n_k ≥ L_k``) falls out of the zero-violation check
  plus a direct per-donor roster-size assertion.
* **Req 11.5** -- for an arrival the changed-Game set is a subset of the arrival
  scope (edge-sharing future Games), which the test recomputes from the graph.
* **Req 11.7** -- the post-event assignment, scored by the Evaluator, has
  ``feasible is True`` and all four violation counts zero.
* **Req 11.12** -- a cancellation naming an unknown or future-game-less Player is
  rejected (``accepted is False`` with a reason) and leaves x⁰ untouched.

Strategy. A valid Instance is produced by the Generator (the same composite used
by the Stage 3/4 property tests), Proposed_Static supplies x⁰, and a Hypothesis
draw selects the event kind and -- for cancellations -- which assigned Player
cancels (plus occasionally an unknown Player id, to exercise the rejection path).
The event time is placed one second before the earliest kickoff so every Game is
still in the future (``s_j > t``) and therefore a legal cancellation / arrival
target. Sizes are kept at the low end of the required ranges to bound runtime;
Algorithm 2 is polynomial, so no solver profile is needed.

**Validates: Requirements 11.1, 11.2, 11.3, 11.4, 11.5, 11.7, 11.12**

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

from collections import Counter

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from engine import Config, Instance, get_method  # noqa: F401 (Config/Instance for typing)
from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.events import Event
from engine.methods.dynamic_base import DynamicState
from engine.methods.proposed_dynamic import make_proposed_handler
from engine.timeutil import to_engine_time
from evaluation.generator import (
    AVAILABILITY_PRESETS,
    KICKOFF_SLOT_LABELS,
    ScenarioParams,
    generate,
)

_EPOCH_UTC = "2024-01-01T00:00:00Z"

_ZERO_VIOLATIONS = {
    "ineligible": 0,
    "over_capacity": 0,
    "overlap": 0,
    "duplicate": 0,
}


# --------------------------------------------------------------------------- #
# Generator strategy (mirrors tests/stage4/test_prop_proposed_feasible._scenario)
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

    A broader availability preset and a modest radius keep the Eligibility_Graph
    dense enough that Proposed_Static forms at least one Game on most draws, so
    the cancellation / donor paths of Algorithm 2 are actually exercised.
    """
    n_players = draw(st.integers(min_value=50, max_value=110))
    n_games = draw(st.integers(min_value=5, max_value=12))
    location = draw(st.sampled_from(["uniform", "clustered", "mixed"]))
    n_clusters = draw(st.integers(min_value=1, max_value=5))
    cluster_sd_mi = draw(st.floats(min_value=0.1, max_value=5.0,
                                   allow_nan=False, allow_infinity=False))
    mixed_uniform_frac = draw(st.floats(min_value=0.0, max_value=1.0,
                                        allow_nan=False, allow_infinity=False))
    n_fields = draw(st.integers(min_value=1, max_value=6))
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
# Helpers
# --------------------------------------------------------------------------- #
def _roster_sizes(assignment: set[tuple[str, str]]) -> Counter:
    """nⱼ per Game id (distinct is guaranteed: ``assignment`` is a set)."""
    return Counter(gid for _pid, gid in assignment)


def _changed_games(
    before: set[tuple[str, str]], after: set[tuple[str, str]]
) -> set[str]:
    """Game ids whose roster (as a set of player ids) differs between the two."""
    before_by_game: dict[str, set[str]] = {}
    after_by_game: dict[str, set[str]] = {}
    for pid, gid in before:
        before_by_game.setdefault(gid, set()).add(pid)
    for pid, gid in after:
        after_by_game.setdefault(gid, set()).add(pid)
    changed: set[str] = set()
    for gid in set(before_by_game) | set(after_by_game):
        if before_by_game.get(gid, set()) != after_by_game.get(gid, set()):
            changed.add(gid)
    return changed


def _lower(inst: Instance) -> dict[str, int]:
    return {g.id: int(g.min_players) for g in inst.games}


def _earliest_kickoff_s(inst: Instance) -> int:
    """The smallest Game kickoff in Engine_Time."""
    return min(to_engine_time(g.start, g.id, "start") for g in inst.games)


def _arrival_scope(graph, inst: Instance, event: Event, t: int) -> set[str]:
    """Recompute the arrival scope: future Games sharing an edge with the entity.

    Mirrors Algorithm 2's scope for a single event starting from a clean static
    assignment (the pending set D is empty, so it adds nothing).
    """
    kickoff = {g.id: to_engine_time(g.start, g.id, "start") for g in inst.games}
    scope: set[str] = set()
    # Scan the graph edges for the arriving entity.
    if event.kind == "arrive_player":
        for e in range(int(graph.pi.size)):
            pid = graph.player_ids[int(graph.pi[e])]
            if pid == event.entity_id:
                scope.add(graph.game_ids[int(graph.gj[e])])
    elif event.kind == "arrive_game":
        scope.add(event.entity_id)
    return {gid for gid in scope if kickoff.get(gid, t) > t}


def _assert_feasible(inst: Instance, graph, assignment: set[tuple[str, str]]) -> None:
    """The Evaluator reports zero Constraint_Violations for ``assignment`` (Req 11.7)."""
    ev = evaluate(inst, graph, sorted(assignment))
    assert ev.violations == _ZERO_VIOLATIONS, (
        f"post-event assignment has violations: {ev.violations}"
    )
    assert ev.feasible is True, "post-event assignment marked infeasible"


# --------------------------------------------------------------------------- #
# Property 26 (Req 11.1, 11.2, 11.3, 11.4, 11.5, 11.7, 11.12)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("11.1", "11.2", "11.3", "11.4", "11.5", "11.7", "11.12")
@given(
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    params=_scenario(),
    choice=st.integers(min_value=0, max_value=10_000),
    kind=st.sampled_from(["cancel", "cancel_unknown", "arrive_player", "arrive_game"]),
)
def test_dynamic_events_are_local_and_feasible(
    seed: int, params: ScenarioParams, choice: int, kind: str
) -> None:
    """A single Proposed_Dynamic event is local to its scope and leaves no violations."""
    inst = generate(seed, params)
    graph = build_graph(inst)

    # x⁰: the Proposed_Static Raw_Assignment, a feasible starting point.
    match = get_method("Proposed")
    static = match(inst.players, inst.games, inst.config)
    x0 = {tuple(pair) for pair in static.raw}

    # Precondition: the starting assignment is itself feasible (Property 23). If
    # a draw yields an empty static assignment there is nothing dynamic to do for
    # most kinds, but the arrival/rejection paths are still meaningful, so we only
    # require x⁰ to be feasible here.
    _assert_feasible(inst, graph, x0)

    # Event time: one second before the earliest kickoff, so every Game is still
    # a legal future target (s_j > t) for a cancellation or arrival (Req 11.1).
    t = _earliest_kickoff_s(inst) - 1

    assigned_players = sorted({pid for pid, _gid in x0})
    player_ids = list(graph.player_ids)
    game_ids = list(graph.game_ids)

    # Build the event for the drawn kind. Cancellations target an assigned Player
    # (which, since t is before all kickoffs, always holds a future Game -> a
    # legal cancellation). "cancel_unknown" targets an id not in the Instance, to
    # drive the rejection path (Req 11.12).
    if kind == "cancel":
        assume(assigned_players)
        pid = assigned_players[choice % len(assigned_players)]
        event = Event(time_s=t, kind="cancel", entity_id=pid)
    elif kind == "cancel_unknown":
        unknown_id = "__not_a_player__"
        assume(unknown_id not in set(player_ids))
        event = Event(time_s=t, kind="cancel", entity_id=unknown_id)
    elif kind == "arrive_player":
        assume(player_ids)
        pid = player_ids[choice % len(player_ids)]
        event = Event(time_s=t, kind="arrive_player", entity_id=pid)
    else:  # arrive_game
        assume(game_ids)
        gid = game_ids[choice % len(game_ids)]
        event = Event(time_s=t, kind="arrive_game", entity_id=gid)

    # Fresh handler and state seeded with x⁰ (Req 11.1). gamma from the Config,
    # no ablation flags set.
    handler = make_proposed_handler(inst.config)
    state = DynamicState(instance=inst, graph=graph, assignment=set(x0))

    record = handler.handle(state, event)
    after = set(state.assignment)

    # ---- FEASIBILITY: zero Constraint_Violations (Req 11.7). --------------- #
    _assert_feasible(inst, graph, after)

    changed = _changed_games(x0, after)
    lower = _lower(inst)

    # ---- LOCALITY, by event kind. ----------------------------------------- #
    if kind == "cancel_unknown":
        # Rejected: nothing changes, no churn (Req 11.12).
        assert record.accepted is False
        assert record.reason is not None
        assert after == x0, "a rejected cancellation changed the assignment"
        assert record.added == frozenset() and record.removed == frozenset()
        assert record.churn == 0 and record.reassignments == 0
        return

    if kind == "cancel":
        # A legal cancellation of an assigned Player (Req 11.1).
        assert record.accepted is True
        affected = record.affected_game
        assert affected is not None

        # The cancelling Player holds no future Game afterwards (Req 11.1); since
        # t precedes every kickoff, that means the Player is fully removed.
        assert pid not in {p for p, _g in after}, (
            "cancelling player still assigned after the event"
        )
        # affected_game is one of the Games the Player held in x⁰.
        assert (pid, affected) in x0

        n_affected = _roster_sizes(after)[affected]
        if n_affected >= lower[affected]:
            # Still viable: only the cancelling Player's pairs were removed, no
            # one was added, every other pair equals x⁰, churn/reassign = 0
            # (Req 11.2).
            removed_pairs = {(p, g) for (p, g) in x0 if p == pid}
            assert record.added == frozenset()
            assert set(record.removed) == removed_pairs
            assert after == x0 - removed_pairs, (
                "a viable cancellation changed a pair other than the "
                "cancelling player's"
            )
            assert record.churn == 0 and record.reassignments == 0
        else:
            # Below Lⱼ: only the affected Game and donor Games may differ from x⁰
            # (Req 11.3, 11.4). Donors are the Games that lost a (non-cancelling)
            # Player, i.e. the ``removed`` pairs that are not the cancelling
            # Player's.
            donors = {g for (p, g) in record.removed if p != pid}
            # v3 (Req 11.1, D6): every future Game the cancelling Player held is
            # affected, not only the first one; donors are the Games that lost a
            # non-cancelling Player.
            kickoff_by_game = {
                g.id: to_engine_time(g.start, g.id, "start") for g in inst.games
            }
            affected_future = {
                g for (p, g) in x0 if p == pid and kickoff_by_game[g] > t
            }
            assert affected in affected_future
            allowed = affected_future | donors
            assert changed <= allowed, (
                f"cancellation changed games outside affected+donors: "
                f"changed={changed}, allowed={allowed}"
            )
            # Donor viability: each donor Game stays at or above its own Lₖ
            # (Req 11.3). (Also implied by the zero-violation check, asserted
            # directly for clarity.)
            sizes = _roster_sizes(after)
            for dg in donors:
                assert sizes[dg] >= lower[dg], (
                    f"donor game {dg!r} dropped below L_k after donating"
                )
        return

    # Arrivals (Req 11.5, D6): only in-scope future Games, and donor Games, may differ from x⁰,
    # plus donor Games. A donor is a future Game (kickoff later than t) that lost
    # a Player to this arrival and still has at least its lower bound Lₖ.
    assert record.accepted is True
    scope = _arrival_scope(graph, inst, event, t)
    kickoff_by_game = {
        g.id: to_engine_time(g.start, g.id, "start") for g in inst.games
    }
    donors = {g for (_p, g) in record.removed if kickoff_by_game[g] > t}
    allowed = scope | donors
    assert changed <= allowed, (
        f"arrival changed games outside scope and donors: changed={changed}, "
        f"scope={scope}, donors={donors}"
    )
    sizes = _roster_sizes(after)
    for dg in donors:
        assert sizes[dg] >= lower[dg], (
            f"donor game {dg!r} dropped below L_k after donating"
        )
