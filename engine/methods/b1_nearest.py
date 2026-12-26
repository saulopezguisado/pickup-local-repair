"""Baseline B1 — Nearest game (Req 8.1, 8.7, 8.9).

B1 processes each Player exactly once, in the order of a random permutation
drawn from a ``numpy.random.Generator`` created from the Config seed. Each Player
joins the open eligible Game with the smallest Haversine_Distance (ties broken by
ascending Game identifier); a Player with no open eligible Game is left
unassigned. B1 never reads Lⱼ: it looks only at the Eligible_Edges and the
running Roster_Size relative to Uⱼ (Req 8.1). Running B1 twice with the same
Instance and Config (including the seed) yields the identical Raw_Assignment,
because the permutation is a pure function of the seed and the per-player choice
is a deterministic ``(d, game_id)`` minimum (Req 8.7).

``core`` follows the common contract ``core(instance, graph) ->
(raw, reported_obj, solver_info)`` and is wrapped by
:func:`engine.methods.base.make_match`; the registry resolves ``"B1"`` to the
``match`` callable built here. Edge distances ``d`` are read from the
Eligibility_Graph, the single source of edge values (Req 3.10). An Instance whose
graph has zero Eligible_Edges yields an empty Raw_Assignment with no error
(Req 8.9); the common wrapper also short-circuits empty Players/Games, so the
guard here is defensive.

Only the standard library, NumPy, and engine internals are used (Req 1.2).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from engine.methods.base import make_match
from engine.model import Instance

__all__ = ["core", "match"]


def core(
    inst: Instance, graph: Any
) -> tuple[list[tuple[str, str]], Optional[float], Optional[Mapping[str, Any]]]:
    """B1 Nearest-game core (Req 8.1).

    Returns ``(raw, reported_obj, solver_info)`` where ``raw`` is the list of
    ``(player_id, game_id)`` pairs. B1 reports no objective of its own, so
    ``reported_obj`` is ``None``; ``solver_info`` records the Config seed used to
    draw the processing permutation.
    """
    player_ids = graph.player_ids
    game_ids = graph.game_ids
    n_players = len(player_ids)

    seed = inst.config.seed
    solver_info: dict[str, Any] = {"method": "B1", "seed": seed}

    # Zero edges -> every Player unassigned (Req 8.9). Still draw nothing; the
    # permutation would be well defined but no assignment can be made.
    if graph.pi.size == 0 or n_players == 0 or len(game_ids) == 0:
        return [], None, solver_info

    # Running roster size per Game index into the sorted ``game_ids`` space.
    roster = np.zeros(len(game_ids), dtype=np.int64)
    # Capacity Uⱼ per Game index. graph.game_ids is sorted; map each to its Game.
    game_by_id = {g.id: g for g in inst.games}
    capacity = np.fromiter(
        (game_by_id[gid].max_players for gid in game_ids),
        dtype=np.int64,
        count=len(game_ids),
    )

    # Processing order: a seeded permutation of the Player index space (Req 8.1).
    perm = np.random.default_rng(seed).permutation(n_players)

    raw: list[tuple[str, str]] = []
    for i in perm:
        i = int(i)
        block = graph.edges_of_player(i)  # contiguous slice of this Player's edges
        if block.start == block.stop:
            continue  # no Eligible_Edge: Player left unassigned

        # Overlap rule (decision D1): a Player may hold several Games as long as
        # no two of them overlap in time. Walk the Player's eligible Games nearest
        # first (ties by Game id) and join each open Game that does not overlap a
        # Game this Player already holds.
        pid = player_ids[i]
        held: list[str] = []
        overlap_pairs = graph.overlap_pairs
        candidates = sorted(
            (float(graph.d[e]), game_ids[int(graph.gj[e])], int(graph.gj[e]))
            for e in range(block.start, block.stop)
        )
        for _d, gid, j in candidates:
            if roster[j] >= capacity[j]:
                continue  # Game already at Uⱼ (closed)
            if any(frozenset((gid, h)) in overlap_pairs for h in held):
                continue  # would overlap a Game this Player already holds
            roster[j] += 1
            held.append(gid)
            raw.append((pid, gid))

    return raw, None, solver_info


match = make_match(core)
