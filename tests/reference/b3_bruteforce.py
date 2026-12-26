# Feature: s2-research-engine, Property 21: B3 equals brute force
"""Brute-force reference for Baseline B3 (Req 8.3, 8.6).

Test-only. This module is an independent cross-check for the B3 min-cost-flow
solve in :mod:`engine.methods.b3_flow`. B3 solves, over the Eligibility_Graph,
the assignment that **first maximizes the number of assigned Players** and
**then minimizes the total integer-scaled Edge_Cost** among assignments of that
size, subject to:

- each Player holds **at most one** Game (one unit of flow leaves each Player),
- each Game ``j`` holds **at most** ``Uⱼ`` Players (capacity ``max_players``),
- there is **no** minimum-roster (``Lⱼ``) constraint in the network.

:func:`b3_brute_force_objective` reproduces this optimum the obvious way: it
enumerates every assignment that respects the two constraints above and returns
the lexicographic optimum ``(max assigned, then min total integer cost)`` as a
plain ``(assigned_count, total_integer_cost)`` pair. "Integer cost" uses the
**same** scale and rounding B3 uses: for an Eligible_Edge carrying graph cost
``c``, its integer cost is ``round(c * S)`` computed as ``numpy.rint(c * S)``
(round-half-to-even), with ``S = config.cost_scale``. The per-edge integer costs
are read directly from the supplied Eligibility_Graph (``graph.c``), so the two
sides compare the identical numbers rather than recomputing ``c`` independently
(Req 8.6).

The enumeration is intentionally naive. It is bounded to the small instances
Property 21 generates (1-8 Players, 1-3 Games): a Player's choices are "one of
its Eligible_Games, or unassigned", so the raw choice space is at most
``(|G| + 1) ** |P|`` and is pruned heavily by capacity, which keeps the search
trivial at these sizes.

**This module MUST NEVER be imported by** ``engine/`` **-- it is a test helper.**
It MAY read the engine's public :class:`~engine.eligibility.EligibilityGraph`
because it is a test helper, not engine code; it does **not** call any Method.
"""

from __future__ import annotations

from itertools import product
from typing import Optional

import numpy as np

from engine.eligibility import EligibilityGraph

__all__ = ["b3_integer_costs", "b3_brute_force_objective"]


def b3_integer_costs(graph: EligibilityGraph, scale: int) -> np.ndarray:
    """Return the per-edge integer costs ``round(c * S)`` B3 uses (Req 8.3).

    Mirrors ``engine.methods.b3_flow`` exactly: ``numpy.rint(graph.c * scale)``
    (round-half-to-even) cast to ``int64``. Reading ``graph.c`` from the same
    graph B3 is given guarantees the brute force scores the identical numbers
    (Req 8.6).
    """
    return np.rint(graph.c * int(scale)).astype(np.int64)


def b3_brute_force_objective(
    graph: EligibilityGraph,
    capacities: dict[str, int],
    scale: int,
) -> tuple[int, int]:
    """Return the B3 optimum ``(assigned_count, total_integer_cost)`` (Req 8.6).

    Enumerates every assignment of Players to Games that respects "at most one
    Game per Player" and the per-Game capacity ``Uⱼ`` (``capacities[game_id]``),
    scoring each with the integer costs :func:`b3_integer_costs` reads from
    ``graph``. Returns the lexicographic optimum: the **maximum** number of
    assigned Players, and among assignments achieving that count, the
    **minimum** total integer cost. An empty edge set (or no Players/Games)
    yields ``(0, 0)`` -- the empty assignment.

    ``capacities`` maps every Game id to its ``Uⱼ``. ``scale`` is
    ``config.cost_scale`` (the same ``S`` B3 reads).
    """
    player_ids = graph.player_ids
    game_ids = graph.game_ids
    n_players = len(player_ids)

    if n_players == 0 or len(game_ids) == 0 or graph.pi.size == 0:
        # No Players, no Games, or no Eligible_Edges -> only the empty
        # assignment is possible (Req 8.9 territory): zero assigned, zero cost.
        return (0, 0)

    int_costs = b3_integer_costs(graph, scale)

    # For each Player (by sorted index), collect its options as a list of
    # (game_index_or_None, integer_cost). ``None`` is the "stay unassigned"
    # option, which contributes nothing to the count or the cost.
    options: list[list[tuple[Optional[int], int]]] = []
    pi = graph.pi
    gj = graph.gj
    for i in range(n_players):
        block = graph.edges_of_player(i)  # contiguous slice into the edge arrays
        choices: list[tuple[Optional[int], int]] = [(None, 0)]
        for k in range(block.start, block.stop):
            choices.append((int(gj[k]), int(int_costs[k])))
        options.append(choices)

    # Per-game capacity in sorted-game-index order.
    cap = [int(capacities[gid]) for gid in game_ids]
    n_games = len(game_ids)

    best_assigned = 0
    best_cost = 0  # cost of the empty assignment

    # Enumerate every combination of per-Player choices. The empty assignment
    # (all Players choosing ``None``) is included and seeds the optimum above.
    for combo in product(*options):
        used = [0] * n_games
        assigned = 0
        cost = 0
        feasible = True
        for game_idx, edge_cost in combo:
            if game_idx is None:
                continue
            used[game_idx] += 1
            if used[game_idx] > cap[game_idx]:
                feasible = False
                break
            assigned += 1
            cost += edge_cost
        if not feasible:
            continue
        # Lexicographic optimum: maximize assigned, then minimize total cost.
        if assigned > best_assigned or (assigned == best_assigned and cost < best_cost):
            best_assigned = assigned
            best_cost = cost

    return (best_assigned, best_cost)
