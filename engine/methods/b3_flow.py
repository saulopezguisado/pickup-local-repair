"""Baseline B3: greedy matching by Edge_Cost under the overlap rule (Req 8.3, 8.6, 8.8, 8.9).

``match`` is greedy B3 (method id ``B3``, decision D1). It visits every
Eligible_Edge from the cheapest to the most expensive and takes a pair when the
Game is below Uⱼ and the Player holds no overlapping Game. It has no minimum
roster and makes no optimality claim.

``match_one_game_flow`` is the reference one-game min-cost flow, method id
``B3_one_game_flow``. It solves the assignment "maximize assigned Players, then
minimize total Edge_Cost, with at most one Game per Player and capacity Uⱼ per
Game" exactly as a min-cost flow problem. Because each Player holds at most one
Game and there is no Lⱼ (minimum-roster) requirement in the network, the problem
is a pure transportation / min-cost-flow problem solvable exactly in polynomial
time (design.md "B3 network"; the Lⱼ-constrained problem is NP-hard and handled
by B5). It is used only in tests and is not in any experiment table (Req 20.4).

Network (design.md "B3 network (Req 8.3)")::

    source --(cap 1, cost 0)--> player i
    player i --(cap 1, cost round(c_ij * S))--> game j     for each Eligible_Edge
    game j --(cap U_j, cost 0)--> sink

Node layout (contiguous int ids): ``0`` is the source, ``1 .. |P|`` are the
players (sorted-id order), ``|P|+1 .. |P|+|G|`` are the games (sorted-id order),
and ``|P|+|G|+1`` is the sink. Supplies: source ``= |P|``, sink ``= -|P|``; every
other node is balanced (default 0). ``solve_max_flow_with_min_cost`` maximizes
flow first and then minimizes cost, which is exactly "max assigned Players, then
min total integer-scaled cost" ([OR-Tools min cost flow](https://developers.google.com/optimization/flow/mincostflow)).

Costs and capacities are integers only: the per-edge cost is ``round(c * S)``
with ``S = config.cost_scale`` (the same scale B5 uses, recorded in the Manifest
via ``solver_info``). An eligible edge's ``c`` is read directly from the
Eligibility_Graph (``graph.c``), so the integer-scaled cost here matches the
brute-force reference used by Property 21 (Req 8.6).

A solve whose status is anything other than ``OPTIMAL`` raises
:class:`engine.model.SolverError` naming B3_one_game_flow and the returned status, and no
Raw_Assignment is returned for that run (Req 8.8). An Instance with zero
Eligible_Edges yields an empty Raw_Assignment without error; the common wrapper
short-circuits empty Players/Games before ``core`` runs, and a graph with
``|E| = 0`` produces no player->game arcs so max flow is zero and every Player is
unassigned (Req 8.9).

Only the standard library, NumPy, and OR-Tools are used here (Req 1.2).
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

import numpy as np
from ortools.graph.python import min_cost_flow

from engine.eligibility import EligibilityGraph
from engine.methods.base import make_match
from engine.model import Instance, SolverError

__all__ = ["match", "core"]


def _status_name(status: Any) -> str:
    """Return a readable name for an OR-Tools ``SimpleMinCostFlow`` status.

    The solver returns a ``Status`` enum member whose ``.name`` (e.g.
    ``"INFEASIBLE"``) is the clearest label for the error message; fall back to
    the integer/``str`` form if a future version drops ``.name``.
    """
    name = getattr(status, "name", None)
    if isinstance(name, str):
        return name
    try:
        return str(int(status))
    except (TypeError, ValueError):
        return str(status)


def core_one_game_flow(
    instance: Instance, graph: EligibilityGraph
) -> tuple[Iterable[tuple[str, str]], Any, Optional[Mapping[str, Any]]]:
    """Run the B3 min-cost-flow solve and return ``(raw, reported_obj, info)``.

    ``raw`` lists the ``(player_id, game_id)`` pairs whose player->game arc
    carries one unit of flow. ``reported_obj`` is ``None`` (B3 reports no own
    objective; the Evaluator scores the assignment, Req 5.13). ``info`` records
    the scale ``S``, the solver status, the optimal integer cost, and the number
    of assigned Players.
    """
    n_players = len(graph.player_ids)
    n_games = len(graph.game_ids)
    scale = int(instance.config.cost_scale)

    # Node ids: 0 = source, players 1..|P|, games |P|+1..|P|+|G|, sink last.
    source = 0
    player_base = 1
    game_base = player_base + n_players
    sink = game_base + n_games

    # --- Arc arrays (vectorized). ---
    # 1) source -> each player, cap 1, cost 0.
    src_tail = np.full(n_players, source, dtype=np.int64)
    src_head = np.arange(player_base, player_base + n_players, dtype=np.int64)
    src_cap = np.ones(n_players, dtype=np.int64)
    src_cost = np.zeros(n_players, dtype=np.int64)

    # 2) player -> game per Eligible_Edge, cap 1, cost round(c * S). graph.pi /
    #    graph.gj are indices into the sorted player/game id spaces, matching the
    #    node layout above.
    n_edges = int(graph.pi.size)
    pg_tail = (graph.pi.astype(np.int64) + player_base)
    pg_head = (graph.gj.astype(np.int64) + game_base)
    pg_cap = np.ones(n_edges, dtype=np.int64)
    # round-half-to-even via numpy.rint, then cast to integer cost (Req 8.3).
    pg_cost = np.rint(graph.c * scale).astype(np.int64)

    # 3) game -> sink, cap U_j, cost 0. U_j comes from the Games in sorted-id
    #    order so it lines up with the game node ids.
    u_by_id = {g.id: int(g.max_players) for g in instance.games}
    game_u = np.fromiter(
        (u_by_id[gid] for gid in graph.game_ids), dtype=np.int64, count=n_games
    )
    gsink_tail = np.arange(game_base, game_base + n_games, dtype=np.int64)
    gsink_head = np.full(n_games, sink, dtype=np.int64)
    gsink_cost = np.zeros(n_games, dtype=np.int64)

    tails = np.concatenate([src_tail, pg_tail, gsink_tail])
    heads = np.concatenate([src_head, pg_head, gsink_head])
    caps = np.concatenate([src_cap, pg_cap, game_u])
    costs = np.concatenate([src_cost, pg_cost, gsink_cost])

    smcf = min_cost_flow.SimpleMinCostFlow()
    arc_ids = smcf.add_arcs_with_capacity_and_unit_cost(tails, heads, caps, costs)

    # Supplies: push up to |P| units from source to sink; intermediate nodes are
    # balanced. max-flow-then-min-cost caps actual flow at the feasible maximum.
    smcf.set_nodes_supplies(
        np.array([source, sink], dtype=np.int64),
        np.array([n_players, -n_players], dtype=np.int64),
    )

    status = smcf.solve_max_flow_with_min_cost()
    if status != smcf.OPTIMAL:
        # Req 8.8: non-OPTIMAL status -> error naming B3_one_game_flow and the
        # status; no Raw_Assignment is returned for this run.
        raise SolverError(
            "B3_one_game_flow min-cost flow returned non-OPTIMAL status: "
            f"{_status_name(status)}"
        )

    # Player->game arcs with flow 1 form the Raw_Assignment. These are the middle
    # block of arc ids (after the |P| source arcs, before the |G| sink arcs).
    raw: list[tuple[str, str]] = []
    if n_edges:
        pg_arc_ids = arc_ids[n_players : n_players + n_edges]
        flows = smcf.flows(pg_arc_ids)
        chosen = np.nonzero(flows == 1)[0]
        pi = graph.pi
        gj = graph.gj
        player_ids = graph.player_ids
        game_ids = graph.game_ids
        for k in chosen:
            raw.append((player_ids[int(pi[k])], game_ids[int(gj[k])]))

    solver_info: dict[str, Any] = {
        "method": "B3",
        "status": _status_name(status),
        "scale": scale,
        "optimal_cost": int(smcf.optimal_cost()),
        "assigned": len(raw),
    }
    return raw, None, solver_info


# Label the core so make_match's result reports the B3 method id.
core_one_game_flow.method_id = "B3_one_game_flow"  # type: ignore[attr-defined]


def core(
    instance: Instance, graph: EligibilityGraph
) -> tuple[list[tuple[str, str]], Optional[float], Optional[Mapping[str, Any]]]:
    """B3 distance + time under the overlap rule (decision D1), greedy by Edge_Cost.

    Visits every Eligible_Edge from cheapest to most expensive (ties by Player id,
    then Game id). A pair is added when the Game has room and the Player neither
    holds that Game nor a Game that overlaps it. There is no minimum roster. This
    is a heuristic under the overlap rule; the min-cost flow above is exact only
    for the one-game rule.
    """
    player_ids = graph.player_ids
    game_ids = graph.game_ids
    solver_info: dict[str, Any] = {"method": "B3", "rule": "overlap_greedy_by_cost"}
    if graph.pi.size == 0:
        return [], None, solver_info

    game_by_id = {g.id: g for g in instance.games}
    capacity = {gid: int(game_by_id[gid].max_players) for gid in game_ids}
    roster: dict[str, int] = {gid: 0 for gid in game_ids}
    held: dict[str, set[str]] = {}
    overlap_pairs = graph.overlap_pairs

    edges = range(int(graph.pi.size))
    order = sorted(
        edges,
        key=lambda e: (
            float(graph.c[e]),
            player_ids[int(graph.pi[e])],
            game_ids[int(graph.gj[e])],
        ),
    )
    raw: list[tuple[str, str]] = []
    for e in order:
        pid = player_ids[int(graph.pi[e])]
        gid = game_ids[int(graph.gj[e])]
        if roster[gid] >= capacity[gid]:
            continue
        mine = held.setdefault(pid, set())
        if gid in mine or any(frozenset((gid, h)) in overlap_pairs for h in mine):
            continue
        mine.add(gid)
        roster[gid] += 1
        raw.append((pid, gid))
    return raw, None, solver_info


core.method_id = "B3"  # type: ignore[attr-defined]

# The registry resolves ``engine.methods.b3_flow:match``.
match = make_match(core)


# One-game min-cost flow kept as a reference for the one-game rule (decision D1
# chose the overlap rule for the main comparisons). Not part of the main tables.
match_one_game_flow = make_match(core_one_game_flow)
