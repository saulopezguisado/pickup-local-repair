"""Baseline B3 with a repair step (V3.11): greedy B3 followed by moves that form unformed Games.

B3 (``engine.methods.b3_flow``) is unchanged and remains the named greedy variant. This module
starts from B3's Raw_Assignment and repairs it. A Game below its minimum roster L_j is filled
by moving Players into it, so that it becomes formed, whenever the moves are feasible.

A Player p may move into a Game g when all of the following hold:

- p is eligible for g (an Eligible_Edge exists);
- p does not already hold g;
- p's Games other than the one p leaves do not overlap g (the overlap rule, D1);
- p comes from one of these sources:
  1. no Game (a free Player);
  2. an unformed Game h (below its minimum), so moving p out does not change which Games are formed;
  3. a formed Game h with roster above its minimum (a surplus Player), so h stays formed.

The fill of g is tentative. Its moves are kept only if g reaches L_g. Each kept fill raises the
number of formed Games by one, and a formed Game never becomes unformed, so the primary objective
(the number of formed Games) never falls. Candidates are tried from the cheapest Edge_Cost, ties by
Player id. Unformed Games are processed by smallest remaining deficit, then Game id. The method is
deterministic.

This is a heuristic. It has no swap move and no optimality guarantee. The exact comparison is B5.
"""

from __future__ import annotations

from typing import Any, Optional

from engine.eligibility import EligibilityGraph
from engine.methods.b3_flow import core as greedy_core
from engine.methods.base import make_match
from engine.model import Instance


def core(
    instance: Instance, graph: EligibilityGraph
) -> tuple[list[tuple[str, str]], Optional[float], Optional[dict[str, Any]]]:
    raw, _, greedy_info = greedy_core(instance, graph)
    solver_info: dict[str, Any] = {
        "method": "B3-repair",
        "rule": "greedy_then_fill_unformed_games",
        "greedy_rule": (greedy_info or {}).get("rule"),
    }
    if graph.pi.size == 0:
        solver_info.update({"commits": 0, "moves": 0})
        return [], None, solver_info

    player_ids = graph.player_ids
    game_ids = graph.game_ids
    game_by_id = {g.id: g for g in instance.games}
    lo = {gid: int(game_by_id[gid].min_players) for gid in game_ids}
    hi = {gid: int(game_by_id[gid].max_players) for gid in game_ids}
    overlap = graph.overlap_pairs

    eligible: dict[str, list[tuple[float, str]]] = {gid: [] for gid in game_ids}
    for e in range(int(graph.pi.size)):
        pid = player_ids[int(graph.pi[e])]
        gid = game_ids[int(graph.gj[e])]
        eligible[gid].append((float(graph.c[e]), pid))
    for gid in game_ids:
        eligible[gid].sort()

    held: dict[str, set[str]] = {pid: set() for pid in player_ids}
    roster: dict[str, int] = {gid: 0 for gid in game_ids}
    for pid, gid in raw:
        held[pid].add(gid)
        roster[gid] += 1

    def unformed(gid: str) -> bool:
        return roster[gid] < lo[gid]

    def overlaps_any(gid: str, others: set[str]) -> bool:
        return any(frozenset((gid, h)) in overlap for h in others)

    commits = 0
    moves_kept = 0
    progress = True
    while progress:
        progress = False
        order = sorted(
            (gid for gid in game_ids if unformed(gid)),
            key=lambda g: (lo[g] - roster[g], g),
        )
        for gid in order:
            if not unformed(gid):
                continue
            tentative: list[tuple[str, Optional[str], str]] = []  # (player, source, target)
            for _cost, pid in eligible[gid]:
                if roster[gid] >= lo[gid] or roster[gid] >= hi[gid]:
                    break
                if gid in held[pid]:
                    continue
                others = held[pid]
                chosen: Optional[str] = None
                if not others:
                    chosen = None  # free Player
                else:
                    # Prefer sources that do not cost a formed Game its minimum roster.
                    candidates = sorted(others, key=lambda h: (not unformed(h), h))
                    for h in candidates:
                        if not (unformed(h) or roster[h] - 1 >= lo[h]):
                            continue
                        if overlaps_any(gid, others - {h}):
                            continue
                        chosen = h
                        break
                    else:
                        continue
                if chosen is not None:
                    held[pid].discard(chosen)
                    roster[chosen] -= 1
                held[pid].add(gid)
                roster[gid] += 1
                tentative.append((pid, chosen, gid))
            if roster[gid] >= lo[gid]:
                commits += 1
                moves_kept += len(tentative)
                progress = True
            else:
                for pid, source, target in reversed(tentative):
                    held[pid].discard(target)
                    roster[target] -= 1
                    if source is not None:
                        held[pid].add(source)
                        roster[source] += 1

    out = [(pid, gid) for pid in player_ids for gid in sorted(held[pid])]
    solver_info.update({"commits": commits, "moves": moves_kept})
    return out, None, solver_info


core.method_id = "B3-repair"  # type: ignore[attr-defined]

# The registry resolves ``engine.methods.b3_repair:match``.
match = make_match(core)
