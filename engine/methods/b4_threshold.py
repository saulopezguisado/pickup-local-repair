"""Baseline B4: Threshold greedy (Req 8.4, 8.5, 8.7, 8.9).

B4 is a two-phase greedy heuristic that, unlike B1/B2, uses the minimum-roster
bound Lⱼ: Phase 1 drives Games toward viability (nⱼ ≥ Lⱼ), then Phase 2 tops up
already-viable Games toward Uⱼ by cheapest Edge_Cost. Each Player joins at most
one Game and no Game ever exceeds Uⱼ, so B4 is violation-free by construction
(Req 8.5); its only input of randomness is the deterministic edge order, so a
second run returns the identical Raw_Assignment (Req 8.7).

The static B4 ``core`` follows the design "Baselines" note::

    core(instance, graph) -> (raw, reported_obj, solver_info)

and is wrapped by :func:`engine.methods.base.make_match`, which the registry
resolves as ``engine.methods.b4_threshold:match`` for id ``"B4"`` (Req 1.6). The
wrapper short-circuits the ``|E| = 0`` / empty-Instance cases to an empty
Raw_Assignment before ``core`` runs, so every Player is left unassigned without
error (Req 8.9); ``core`` additionally returns an empty assignment if it is ever
handed a graph with no edges.

All edge values (``c``, and the ids behind ``pi``/``gj``) are read from the
single :class:`~engine.eligibility.EligibilityGraph`, never recomputed, so the
Edge_Cost tie-breaks match every other Method (Req 4.1).

Phase 1 (reach Lⱼ). Repeatedly pick the Game with the smallest positive gap
``Lⱼ − nⱼ`` that still has an unassigned eligible Player (ties by ascending
Game id), and assign it that Game's cheapest unassigned eligible Player by
``(c, player_id)``. Ends when no positive-gap Game has an unassigned eligible
Player.

Phase 2 (fill toward Uⱼ). A heap over ``(c, player_id, game_id)`` of every
remaining unassigned-Player edge; pop the cheapest, and assign it iff its Player
is still unassigned and its Game currently has ``Lⱼ ≤ nⱼ < Uⱼ``. Stale heap
entries are discarded on revalidation. Ends when the heap empties.

Games left with ``nⱼ < Lⱼ`` are passed through unchanged; the Evaluator
classifies them as Not_Formed_Games (Req 8.4).

Only the standard library (``heapq``) and engine internals are used (Req 1.2);
NumPy enters only through the graph arrays.
"""

from __future__ import annotations

import heapq
from typing import Any, Mapping, Optional

from engine.eligibility import EligibilityGraph
from engine.methods.base import make_match
from engine.model import Instance

__all__ = ["match"]


def _core(
    inst: Instance, graph: EligibilityGraph
) -> tuple[list[tuple[str, str]], Any, Optional[Mapping[str, Any]]]:
    """Run the two-phase B4 Threshold greedy over ``graph`` (Req 8.4).

    Returns the Raw_Assignment as a list of ``(player_id, game_id)`` pairs. B4
    reports no objective of its own, so ``reported_obj`` is ``None``; the
    ``solver_info`` mapping records how many assignments each phase made.
    """
    player_ids = graph.player_ids
    game_ids = graph.game_ids

    # No edges -> nothing can be assigned; every Player unassigned (Req 8.9).
    if graph.pi.size == 0 or len(game_ids) == 0 or len(player_ids) == 0:
        return [], None, {"phase1_assigned": 0, "phase2_assigned": 0}

    # Roster bounds Lⱼ, Uⱼ per Game, aligned to the graph's sorted game index.
    game_by_id = {g.id: g for g in inst.games}
    lower = [int(game_by_id[gid].min_players) for gid in game_ids]
    upper = [int(game_by_id[gid].max_players) for gid in game_ids]

    # Edge arrays, materialized to plain Python so comparisons use the native
    # id/float ordering and never touch NumPy ordering surprises.
    pi = graph.pi.tolist()
    gj = graph.gj.tolist()
    cost = graph.c.tolist()
    n_edges = len(pi)

    # Edges incident to each Game, as (c, player_id, game_id, player_index).
    # Each list is sorted by (c, player_id) so Phase 1's cheapest-player pick is
    # a scan from the front past already-assigned Players (ties by player id).
    edges_by_game: dict[int, list[tuple[float, str, str, int]]] = {
        j: [] for j in range(len(game_ids))
    }
    for e in range(n_edges):
        i = pi[e]
        j = gj[e]
        edges_by_game[j].append((cost[e], player_ids[i], game_ids[j], i))
    for j in edges_by_game:
        edges_by_game[j].sort(key=lambda rec: (rec[0], rec[1]))

    # Overlap rule (decision D1): a Player may join Game j unless the Player already
    # holds j or a Game that overlaps j.
    overlap_pairs = graph.overlap_pairs
    held_by: dict[int, set[str]] = {}  # player index -> ids of Games held
    n: list[int] = [0] * len(game_ids)  # current roster count nⱼ per Game
    assignment: list[tuple[str, str]] = []

    def _can_join(player_index: int, j: int) -> bool:
        gid = game_ids[j]
        held = held_by.get(player_index, set())
        if gid in held:
            return False
        return not any(frozenset((gid, h)) in overlap_pairs for h in held)

    def _assign(player_index: int, j: int) -> None:
        held_by.setdefault(player_index, set()).add(game_ids[j])
        n[j] += 1
        assignment.append((player_ids[player_index], game_ids[j]))

    # --- Phase 1: drive Games to Lⱼ by smallest positive gap, cheapest player.
    phase1_assigned = 0
    while True:
        # Candidate Game: smallest positive gap (Lⱼ − nⱼ > 0) that still has an
        # unassigned eligible Player; ties by ascending Game id. game_ids is
        # sorted ascending, so iterating j in index order breaks ties by id.
        best_j: Optional[int] = None
        best_gap: Optional[int] = None
        best_player: Optional[int] = None
        for j in range(len(game_ids)):
            gap = lower[j] - n[j]
            if gap <= 0:
                continue
            if best_gap is not None and gap >= best_gap:
                # Cannot beat the current best gap (strict-smaller wins; equal
                # gaps keep the earlier, smaller-id Game).
                continue
            # Cheapest unassigned eligible Player for this Game by (c, id).
            cand_player: Optional[int] = None
            for _c, _pid, _gid, idx in edges_by_game[j]:
                if _can_join(idx, j):
                    cand_player = idx
                    break
            if cand_player is None:
                continue
            best_j = j
            best_gap = gap
            best_player = cand_player
        if best_j is None:
            break
        _assign(best_player, best_j)  # type: ignore[arg-type]
        phase1_assigned += 1

    # --- Phase 2: heap over (c, player_id, game_id) into Games with L ≤ n < U.
    heap: list[tuple[float, str, str, int, int]] = []
    for e in range(n_edges):
        i = pi[e]
        j = gj[e]
        heapq.heappush(heap, (cost[e], player_ids[i], game_ids[j], i, j))

    phase2_assigned = 0
    while heap:
        _c, _pid, _gid, i, j = heapq.heappop(heap)
        # Revalidate against current state: Player still unassigned and the Game
        # is viable-but-not-full (Lⱼ ≤ nⱼ < Uⱼ). Stale entries are skipped.
        if not _can_join(i, j):
            continue
        if not (lower[j] <= n[j] < upper[j]):
            continue
        _assign(i, j)
        phase2_assigned += 1

    solver_info = {
        "phase1_assigned": phase1_assigned,
        "phase2_assigned": phase2_assigned,
    }
    return assignment, None, solver_info


_core.method_id = "B4"  # type: ignore[attr-defined]

# The public Method callable, assembled by the common wrapper (Req 1.1, 1.4).
match = make_match(_core)
