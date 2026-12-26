"""Baseline B2 — FCFS (first-come, first-served) (Req 8.2, 8.7, 8.9).

B2 processes each Player exactly once, in ascending order of the Player's
position in the Instance's player sequence (the arrival order), with ties broken
by ascending Player identifier. Each Player joins the first open eligible Game
ordered by ascending kickoff ``sⱼ`` and then by ascending Game identifier; a
Player with no open eligible Game is left unassigned. B2 never reads Lⱼ
(Req 8.2). Because the Instance's player order is fixed and the per-player choice
is a deterministic ``(start, game_id)`` minimum, two runs on the same Instance
and Config return the identical Raw_Assignment (Req 8.7).

``core`` follows the common contract ``core(instance, graph) ->
(raw, reported_obj, solver_info)`` and is wrapped by
:func:`engine.methods.base.make_match`; the registry resolves ``"B2"`` to the
``match`` callable built here. Kickoff times are the Engine_Time of each Game's
``start`` (whole seconds since the epoch, Req 1.9), read via
:func:`engine.timeutil.to_engine_time` so B2 compares the same instants the rest
of the Engine uses. An Instance whose graph has zero Eligible_Edges yields an
empty Raw_Assignment with no error (Req 8.9).

Only the standard library, NumPy, and engine internals are used (Req 1.2).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from engine.methods.base import make_match
from engine.model import Instance
from engine.timeutil import to_engine_time

__all__ = ["core", "match"]


def core(
    inst: Instance, graph: Any
) -> tuple[list[tuple[str, str]], Optional[float], Optional[Mapping[str, Any]]]:
    """B2 FCFS core (Req 8.2).

    Returns ``(raw, reported_obj, solver_info)``. B2 reports no objective of its
    own, so ``reported_obj`` is ``None``.
    """
    player_ids = graph.player_ids  # sorted-ascending player index space
    game_ids = graph.game_ids  # sorted-ascending game index space
    solver_info: dict[str, Any] = {"method": "B2"}

    # Zero edges -> every Player unassigned (Req 8.9).
    if graph.pi.size == 0 or len(player_ids) == 0 or len(game_ids) == 0:
        return [], None, solver_info

    # Map a Player id to its index in the sorted graph space.
    p_index = {pid: k for k, pid in enumerate(player_ids)}

    # Kickoff Engine_Time per Game index, for the (start, game_id) ordering.
    game_by_id = {g.id: g for g in inst.games}
    starts = np.fromiter(
        (
            to_engine_time(game_by_id[gid].start, gid, "start")
            for gid in game_ids
        ),
        dtype=np.int64,
        count=len(game_ids),
    )
    capacity = np.fromiter(
        (game_by_id[gid].max_players for gid in game_ids),
        dtype=np.int64,
        count=len(game_ids),
    )
    roster = np.zeros(len(game_ids), dtype=np.int64)

    # Processing order: Instance (arrival) order, ties by ascending Player id.
    # Instance positions are unique, so this is Instance order; the id tie-break
    # is included to honor Req 8.2 literally and stay deterministic.
    order = sorted(
        range(len(inst.players)),
        key=lambda pos: (pos, inst.players[pos].id),
    )

    raw: list[tuple[str, str]] = []
    for pos in order:
        pid = inst.players[pos].id
        i = p_index.get(pid)
        if i is None:
            continue  # Player has no entry in the index space (defensive)
        block = graph.edges_of_player(i)
        if block.start == block.stop:
            continue  # no Eligible_Edge: Player left unassigned

        # Overlap rule (decision D1): walk the Player's eligible Games in kickoff
        # order (ties by Game id) and join each open Game that does not overlap a
        # Game this Player already holds.
        held: list[str] = []
        overlap_pairs = graph.overlap_pairs
        candidates = sorted(
            (int(starts[int(graph.gj[e])]), game_ids[int(graph.gj[e])], int(graph.gj[e]))
            for e in range(block.start, block.stop)
        )
        for _start, gid, j in candidates:
            if roster[j] >= capacity[j]:
                continue  # Game already at Uⱼ (closed)
            if any(frozenset((gid, h)) in overlap_pairs for h in held):
                continue  # would overlap a Game this Player already holds
            roster[j] += 1
            held.append(gid)
            raw.append((pid, gid))

    return raw, None, solver_info


match = make_match(core)
