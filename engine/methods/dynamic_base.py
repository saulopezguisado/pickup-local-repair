"""Dynamic event handlers: the handler protocol and the baseline handlers (Req 8.10).

A dynamic experiment is a stream of :class:`~engine.events.Event` values applied
in simulated time; each handled event yields one
:class:`~engine.events.EventRecord` (see :mod:`engine.events`). This module
provides:

- :class:`DynamicState` -- the mutable per-Replication state a handler reads and
  updates: the current Raw_Assignment, the Instance and its Eligibility_Graph,
  and the set of Players made ineligible by an earlier cancellation. All
  per-Game roster sizes n_j are derived from the assignment on demand, so the
  assignment set is the single source of truth.
- :class:`DynamicHandler` -- the ``handle(state, event) -> EventRecord`` protocol
  shared by the baseline handlers here and the Proposed_Dynamic handler (task
  19.1, design "Proposed_Dynamic").
- :func:`make_baseline_handler` -- builds the baseline handler for a given rule
  (``"B1"``, ``"B2"``, ``"B3"``, or ``"B4"``). The baselines implement Req 8.10:
  a cancellation removes **only** the cancelling Player with no replacement
  search, and an arrival places the arriving Player into **every** open eligible
  Game that does not overlap a Game the Player holds (decision D1), where an open
  eligible Game has an Eligible_Edge to the Player, kickoff s_j > t, and
  n_j < U_j. The order in which the arriving Player walks the open eligible Games
  is:

  * B1 -- smallest Haversine_Distance d;
  * B2 -- earliest kickoff s_j;
  * B3 and B4 -- when at least one open eligible Game has n_j >= 1, only those
    Games are joined; the order is the lowest Edge_Cost c.

  All ties are broken by ascending Game identifier, and the Player is left
  unassigned when no open eligible Game exists (Req 8.10).

Edge values (d, c) are read from the :class:`~engine.eligibility.EligibilityGraph`
arrays, never recomputed here, keeping the engine's single-source-of-truth rule
(Req 3.10). Only the standard library, NumPy, and engine internals are imported
(Req 1.2).
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Optional, Protocol

from engine.eligibility import EligibilityGraph
from engine.events import Event, EventRecord
from engine.model import Instance
from engine.timeutil import to_engine_time

__all__ = [
    "DynamicState",
    "DynamicHandler",
    "BaselineHandler",
    "make_baseline_handler",
    "BASELINE_RULES",
]

# The baseline rules that have a dynamic handler (Req 8.10). B5 (the exact
# solver) is not a streaming baseline and is handled separately.
BASELINE_RULES: tuple[str, ...] = ("B1", "B2", "B3", "B4")


# ---------------------------------------------------------------------------
# Dynamic state
# ---------------------------------------------------------------------------
@dataclass
class DynamicState:
    """Mutable state threaded through dynamic event handling for one run.

    Fields:

    - ``instance`` -- the Instance being simulated (provides L_j, U_j, kickoff).
    - ``graph`` -- its :class:`~engine.eligibility.EligibilityGraph`; the source
      of every per-edge d and c value (Req 3.10).
    - ``assignment`` -- the current Raw_Assignment as a mutable set of
      ``(player_id, game_id)`` pairs; this is the single source of truth, and
      every roster size n_j is counted from it on demand.
    - ``ineligible`` -- Players removed by an earlier cancellation; the Simulator
      marks a cancelling Player ineligible so no later arrival re-adds them (Req
      12.7). Handlers skip ineligible Players when searching for candidates.
    - ``arrival_s`` -- Engine_Time arrival per Player id (v3 A28, Req 11.3, 11.14).
      The Simulator fills it for every Player: 0 for an initial Player and
      ``arrival_s`` for an arriving Player. A Player missing from the map counts as
      present from the start (see :meth:`arrival_of`).

    Derived lookups (``_kickoff_s``, ``_cap``, ``_game_index``) are built once in
    :meth:`__post_init__` from the Instance and graph so handlers run without
    rescanning the Instance.
    """

    instance: Instance
    graph: EligibilityGraph
    assignment: set = field(default_factory=set)
    ineligible: set = field(default_factory=set)
    arrival_s: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Engine_Time kickoff and capacity U_j per Game id, resolved once.
        self._kickoff_s: dict[str, int] = {}
        self._cap: dict[str, int] = {}
        for g in self.instance.games:
            self._kickoff_s[g.id] = to_engine_time(g.start, g.id, "start")
            self._cap[g.id] = int(g.max_players)
        # Game id -> sorted index into the graph's game space (for edge lookup).
        self._game_index: dict[str, int] = {
            gid: idx for idx, gid in enumerate(self.graph.game_ids)
        }
        # Normalize the incoming assignment to a mutable set of plain tuples.
        self.assignment = {(pid, gid) for pid, gid in self.assignment}

    # -- roster queries --------------------------------------------------
    def roster_size(self, gid: str) -> int:
        """Return the current roster size n_j for Game ``gid`` (counted from the
        assignment)."""
        return sum(1 for (_pid, g) in self.assignment if g == gid)

    def games_of_player(self, pid: str) -> list[str]:
        """Return the Game ids currently assigned to Player ``pid`` (sorted)."""
        return sorted(g for (p, g) in self.assignment if p == pid)

    def kickoff_s(self, gid: str) -> int:
        """Return the Engine_Time kickoff s_j of Game ``gid``."""
        return self._kickoff_s[gid]

    def capacity(self, gid: str) -> int:
        """Return the capacity U_j of Game ``gid``."""
        return self._cap[gid]

    def arrival_of(self, pid: str) -> int:
        """Return the Engine_Time at which Player ``pid`` arrives (v3 A28).

        A Player missing from ``arrival_s`` returns 0, so a state built by hand
        without arrival times treats every Player as present from the start.
        """
        return self.arrival_s.get(pid, 0)


# ---------------------------------------------------------------------------
# Handler protocol
# ---------------------------------------------------------------------------
class DynamicHandler(Protocol):
    """The event-handler contract (design "Proposed_Dynamic").

    A handler consumes a :class:`~engine.events.Event` against the current
    :class:`DynamicState`, mutates the state's assignment in place, and returns
    the :class:`~engine.events.EventRecord` describing what it did. The same
    protocol is implemented by the baseline handlers (:class:`BaselineHandler`)
    and by the Proposed_Dynamic handler.
    """

    def handle(self, state: DynamicState, event: Event) -> EventRecord:
        ...


# ---------------------------------------------------------------------------
# Baseline handler
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BaselineHandler:
    """A dynamic handler implementing one baseline's streaming rule (Req 8.10).

    ``rule`` is one of :data:`BASELINE_RULES`. A cancellation removes only the
    cancelling Player (no replacement search); an arrival (``arrive_player``)
    places the arriving Player into every open eligible Game that does not overlap
    a Game the Player holds, in the per-rule order described in the module
    docstring. ``arrive_game`` is a no-op
    for the baselines (no sitting Players are re-matched to a newly arrived
    Game): the baselines never run a replacement search, so a new Game only ever
    receives Players through their own later ``arrive_player`` events.
    """

    rule: str

    def __post_init__(self) -> None:
        if self.rule not in BASELINE_RULES:
            raise ValueError(
                f"unknown baseline rule {self.rule!r}; "
                f"valid rules are: {', '.join(BASELINE_RULES)}"
            )

    # -- public entry point ---------------------------------------------
    def handle(self, state: DynamicState, event: Event) -> EventRecord:
        """Dispatch ``event`` to the cancellation or arrival routine (Req 8.10)."""
        if event.kind == "cancel":
            return self._handle_cancel(state, event)
        if event.kind == "arrive_player":
            return self._handle_arrive_player(state, event)
        # arrive_game: baselines do not re-match existing Players, so this is a
        # no-op that leaves the assignment unchanged.
        return self._noop_record(event)

    # -- cancellation ----------------------------------------------------
    def _handle_cancel(self, state: DynamicState, event: Event) -> EventRecord:
        """Remove only the cancelling Player, with no replacement search (Req 8.10).

        The cancelling Player may hold several (non-overlapping) Games. Every
        ``(player, game)`` pair whose Game has not yet kicked off is removed; a
        Game that has kicked off is frozen (Req 12.8) and keeps the Player. No
        other Player is moved, and the cancelling Player's exit is not counted
        as churn (D3). The Player is marked ineligible so no later arrival
        re-adds them. The affected Game reported is the one whose
        kickoff is still ahead (the lowest Game id among them) when one exists, for
        the recovery bookkeeping of the Metrics_Module (Req 6.5); the baselines
        never recover it.
        """
        pid = event.entity_id
        held = state.games_of_player(pid)
        # v3: only Games whose kickoff is after the event are changed. A Game that
        # has kicked off is frozen (Req 12.8), so it is never removed from.
        future = sorted(g for g in held if state.kickoff_s(g) > event.time_s)
        if pid not in state.graph.player_ids or not future:
            state.ineligible.add(pid)
            reason = (
                "unknown player"
                if pid not in state.graph.player_ids
                else "player holds no future game"
            )
            return EventRecord(
                event=event,
                accepted=False,
                reason=reason,
                added=frozenset(),
                removed=frozenset(),
                affected_game=None,
                n_before=None,
                n_after=None,
                n_end=None,
                churn=0,
                reassignments=0,
                recovered_at_s=None,
            )

        # Every future Game is reported for the loss bookkeeping (Req 6.5, 11.1).
        n_before_by_game = {g: state.roster_size(g) for g in future}
        removed = {(pid, g) for g in future}
        state.assignment -= removed
        state.ineligible.add(pid)

        per_game = []
        for g in future:
            n_after = state.roster_size(g)
            per_game.append((g, n_before_by_game[g], n_after, n_after, None))
        first = per_game[0]
        return EventRecord(
            event=event,
            accepted=True,
            reason=None,
            added=frozenset(),
            removed=frozenset(removed),
            affected_game=first[0],
            n_before=first[1],
            n_after=first[2],
            n_end=first[3],  # no recovery: end state equals the post-removal state
            churn=0,  # only the cancelling player leaves (excluded from churn)
            reassignments=0,
            recovered_at_s=None,
            per_game=tuple(per_game),
        )

    # -- arrival ---------------------------------------------------------
    def _handle_arrive_player(self, state: DynamicState, event: Event) -> EventRecord:
        """Place the arriving Player into every open eligible Game that does not overlap
        a Game the Player holds (Req 8.10, decision D1).

        An open eligible Game has an Eligible_Edge to the Player, kickoff
        s_j > t, and n_j < U_j. Games are visited in the per-rule order (B1
        smallest d; B2 earliest s_j; B3/B4 restrict to n_j >= 1 when any exist,
        then lowest c), ties by ascending Game id. The Player is left unassigned
        when no open eligible Game exists.
        """
        pid = event.entity_id
        t = event.time_s

        if pid in state.ineligible or pid not in state.graph.player_ids:
            return self._noop_record(event)

        candidates = self._open_eligible_games(state, pid, t)
        if not candidates:
            return self._noop_record(event)

        # Overlap rule (decision D1): join every open eligible Game, in this
        # baseline's rule order, that does not overlap a Game the Player holds.
        overlap_pairs = state.graph.overlap_pairs
        joined: list[str] = []
        for gid in self._rank_games(state, candidates):
            held = list(state.games_of_player(pid)) + joined
            if any(frozenset((gid, h)) in overlap_pairs for h in held):
                continue
            state.assignment.add((pid, gid))
            joined.append(gid)
        if not joined:
            return self._noop_record(event)
        return EventRecord(
            event=event,
            accepted=True,
            reason=None,
            added=frozenset((pid, g) for g in joined),
            removed=frozenset(),
            affected_game=joined[0],
            n_before=None,
            n_after=None,
            n_end=None,
            churn=0,
            reassignments=0,
            recovered_at_s=None,
        )

    # -- helpers ---------------------------------------------------------
    def _open_eligible_games(
        self, state: DynamicState, pid: str, t: int
    ) -> list[tuple[str, float, float, int]]:
        """Return the open eligible Games for Player ``pid`` at time ``t``.

        Each entry is ``(game_id, d, c, n_j)`` read from the graph arrays, for
        Games that have an Eligible_Edge to ``pid``, kickoff s_j > t, and
        n_j < U_j (Req 8.10). The player's edge block in the graph is sorted by
        game id, so the result is naturally in ascending-id order.
        """
        graph = state.graph
        i = _index_of_sorted(graph.player_ids, pid)
        if i is None:
            return []
        block = graph.edges_of_player(i)
        out: list[tuple[str, float, float, int]] = []
        for e in range(block.start, block.stop):
            gid = graph.game_ids[int(graph.gj[e])]
            if state.kickoff_s(gid) <= t:
                continue
            n_j = state.roster_size(gid)
            if n_j >= state.capacity(gid):
                continue
            out.append((gid, float(graph.d[e]), float(graph.c[e]), n_j))
        return out

    def _rank_games(
        self, state: DynamicState, candidates: list[tuple[str, float, float, int]]
    ) -> list[str]:
        """Return ``candidates`` Game ids in this baseline's preference order.

        Keys: B1 by d, B2 by kickoff, B3/B4 by c after the started-Game
        restriction, ties by ascending Game id. Used by the
        overlap rule, which joins several Games in this order.
        """
        if self.rule == "B1":
            ordered = sorted(candidates, key=lambda e: (e[1], e[0]))
        elif self.rule == "B2":
            ordered = sorted(candidates, key=lambda e: (state.kickoff_s(e[0]), e[0]))
        else:
            started = [e for e in candidates if e[3] >= 1]
            pool = started if started else candidates
            ordered = sorted(pool, key=lambda e: (e[2], e[0]))
        return [e[0] for e in ordered]

    def _noop_record(self, event: Event) -> EventRecord:
        """Return the EventRecord for an accepted arrival that changed nothing.

        An arrival that finds no open eligible Game (or names an ineligible or
        unknown Player) leaves the assignment identical; the Player is simply
        left unassigned (Req 8.10). This is a normal outcome, so ``accepted`` is
        ``True`` with empty added/removed sets.
        """
        return EventRecord(
            event=event,
            accepted=True,
            reason=None,
            added=frozenset(),
            removed=frozenset(),
            affected_game=None,
            n_before=None,
            n_after=None,
            n_end=None,
            churn=0,
            reassignments=0,
            recovered_at_s=None,
        )


def make_baseline_handler(rule: str) -> BaselineHandler:
    """Return the :class:`BaselineHandler` for baseline ``rule`` (Req 8.10).

    ``rule`` must be one of :data:`BASELINE_RULES` (``"B1"``, ``"B2"``, ``"B3"``,
    ``"B4"``); any other value raises ``ValueError`` naming the rule and listing
    the valid rules.
    """
    return BaselineHandler(rule=rule)


# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------
def _index_of_sorted(ids: tuple[str, ...], value: str) -> Optional[int]:
    """Return the index of ``value`` in the sorted id tuple ``ids`` or ``None``.

    ``ids`` (the graph's ``player_ids``) is sorted ascending, so a binary search
    locates the id; a missing id returns ``None``.
    """
    import numpy as np

    pos = int(np.searchsorted(np.asarray(ids, dtype=object), value, side="left"))
    if pos < len(ids) and ids[pos] == value:
        return pos
    return None


def _is_eligible_pair(graph: EligibilityGraph, pid: str, gid: str) -> bool:
    """Return True when ``(pid, gid)`` is an Eligible_Edge of ``graph`` (Req 4.1, 4.7).

    Binary-searches the sorted id tuples, then scans the player's contiguous edge
    block. This avoids the per-call NumPy conversion of the id tuples that
    :meth:`EligibilityGraph.lookup` performs, because the invariant check runs after
    every handler call.
    """
    i = bisect_left(graph.player_ids, pid)
    j = bisect_left(graph.game_ids, gid)
    if i == len(graph.player_ids) or graph.player_ids[i] != pid:
        return False
    if j == len(graph.game_ids) or graph.game_ids[j] != gid:
        return False
    block = graph.edges_of_player(i)
    return any(int(graph.gj[e]) == j for e in range(block.start, block.stop))


def check_dynamic_invariants(state: "DynamicState", t: int, added, removed=None) -> None:
    """Executable invariants of Requirement 11.14, checked after each handler call.

    Raises ``ValueError`` naming the first violated invariant:

    - no Player holds two Overlapping_Games;
    - every Game has n_j <= U_j;
    - no Game newly assigned by the event (``added``) has kickoff at or before the
      event time ``t``;
    - every pair added by the event has a Player who has arrived by ``t`` (v3 A28,
      amended Req 11.14);
    - every assigned pair is an Eligible_Edge of ``state.graph``;
    - every pair removed by the event (``removed``, minus any pair that the same
      event also added) is absent from ``state.assignment``.

    ``removed`` defaults to ``None``, which skips the removed-pair check. Callers
    that have the event's removed pairs (for example ``EventRecord.removed``) should
    pass them.
    """
    held: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    for pid, gid in state.assignment:
        held.setdefault(pid, []).append(gid)
        counts[gid] = counts.get(gid, 0) + 1

    for gid, n in counts.items():
        if n > state.capacity(gid):
            raise ValueError(
                f"invariant 11.14: game {gid} has {n} players > U={state.capacity(gid)} at t={t}"
            )

    for _pid, gid in added:
        if state.kickoff_s(gid) <= t:
            raise ValueError(
                f"invariant 11.14: player added to game {gid} whose kickoff is at or before t={t}"
            )

    for pid, gid in added:
        arrival = state.arrival_of(pid)
        if arrival > t:
            raise ValueError(
                f"invariant 11.14: player {pid} added to game {gid} before the player "
                f"arrives (arrival {arrival} > t={t})"
            )

    overlap = {frozenset(pair) for pair in state.graph.overlap_pairs}
    for pid, gids in held.items():
        for i, a in enumerate(gids):
            for b in gids[i + 1 :]:
                if frozenset((a, b)) in overlap:
                    raise ValueError(
                        f"invariant 11.14: player {pid} holds overlapping games {a} and {b} at t={t}"
                    )

    for pid, gid in sorted(state.assignment):
        if not _is_eligible_pair(state.graph, pid, gid):
            raise ValueError(
                f"invariant 11.14: player {pid} assigned to game {gid} "
                f"without an Eligible_Edge at t={t}"
            )

    if removed is not None:
        added_pairs = set(added)
        for pid, gid in sorted(set(removed) - added_pairs):
            if (pid, gid) in state.assignment:
                raise ValueError(
                    f"invariant 11.14: player {pid} removed from game {gid} "
                    f"but still assigned at t={t}"
                )
