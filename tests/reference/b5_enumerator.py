# Feature: s2-research-engine, Property 22: B5 equals exhaustive enumeration
"""Exhaustive-enumeration reference for the Exact_Solver B5 (Req 9.6, 9.7).

Test-only. This module is an independent cross-check for the B5 CP-SAT solve in
:mod:`engine.methods.b5_exact`. B5 maximizes the lexicographic Static_Objective
over the Eligibility_Graph: **first** the Formed_Game count ``Σ y`` and **then**
the secondary quality ``Σ (1 − cᵢⱼ) xᵢⱼ`` over the Final_Assignment, subject to
the exact formulation of Requirement 9.1:

- one binary ``x[i,j]`` per Eligible_Edge ``(i, j) ∈ E`` and one ``y[j]`` per
  Game, with no ``x`` outside ``E`` (a pair forms only on an Eligible_Edge);
- linking ``x[i,j] ≤ y[j]``;
- capacity ``Σ_i x[i,j] ≤ U_j · y[j]``;
- minimum roster ``Σ_i x[i,j] ≥ L_j · y[j]`` — so a Game is formed only when its
  distinct-player count ``n_j`` lies in ``[L_j, U_j]``;
- overlap ``x[i,j] + x[i,k] ≤ 1`` for every Player ``i`` and every pair of
  Overlapping_Games ``{j, k}`` — no Player sits in two Overlapping_Games.

Note the formulation has **no** "at most one Game per Player" constraint: a
Player may hold several Games as long as no two of them overlap (the overlap
constraint is the only coupling between Games through a shared Player).

:func:`enumerate_optimum` reproduces B5's optimum the obvious, exhaustive way.
Each Game independently either (a) stays **not formed** — contributing nothing —
or (b) is **formed** with one specific subset of its Eligible Players whose size
is in ``[L_j, U_j]``. The reference enumerates the Cartesian product of every
Game's choices, discards any combination in which some Player sits in two
Overlapping_Games, and keeps the lexicographic maximum ``(formed_count,
Σ (1 − c))``. The empty assignment (every Game not formed) is always included, so
an instance where no Game can reach ``L_j`` yields ``(0, 0.0)``.

"Secondary quality" uses the **same** per-edge ``1 − c`` the Evaluator sums over
the Final_Assignment (Req 5.9): the Edge_Cost ``c`` is read directly from the
supplied Eligibility_Graph (``graph.c``) so both sides compare the identical
floating-point numbers rather than recomputing ``c`` (Req 9.7). The returned
``Σ (1 − c)`` is an **unscaled** float — the real-valued secondary level the
Evaluator reports — not the integer-scaled ``Σ q·x`` the solver optimizes.

The enumeration is intentionally naive. It is bounded to the Small_Instances
Property 22 generates (≤ 12 Players, ≤ 4 Games): per Game the number of formed
rosters is at most ``Σ_{k=L}^{U} C(|elig_j|, k) ≤ 2**|elig_j| ≤ 2**12``, and
there are at most 4 Games, so the product search stays tractable (the property
keeps capacities small, which prunes it much further).

**This module MUST NEVER be imported by** ``engine/`` **— it is a test helper.**
It MAY read the engine's public :class:`~engine.eligibility.EligibilityGraph`
because it is a test helper, not engine code; it does **not** call any Method.
"""

from __future__ import annotations

from itertools import combinations, product
from typing import Optional

from engine.eligibility import EligibilityGraph
from engine.model import Instance

__all__ = ["enumerate_optimum"]

# A per-Game choice: ``None`` means "not formed"; otherwise a tuple of the
# chosen edge indices (into the graph's edge arrays) forming that Game's roster.
_Choice = Optional[tuple[int, ...]]


def enumerate_optimum(
    inst: Instance, graph: EligibilityGraph
) -> tuple[int, float]:
    """Return B5's lexicographic optimum ``(formed_count, secondary_quality)``.

    Exhaustively enumerates every feasible assignment of the exact formulation
    (Req 9.1) on a Small_Instance and returns the lexicographic maximum under the
    Static_Objective order (primary: Formed_Game count; secondary:
    ``Σ (1 − c)`` over the Final_Assignment, Req 9.2, 5.9). The empty assignment
    ``(0, 0.0)`` is always a candidate, so the result is well defined even when
    no Game can be formed (``|E| = 0``, ``|P| = 0``, or ``|G| = 0``).

    ``secondary_quality`` is the real-valued (unscaled) ``Σ (1 − c)``, with each
    edge's ``c`` read from ``graph.c`` so it matches the Evaluator's own sum to
    the bit.
    """
    game_ids = graph.game_ids
    n_games = len(game_ids)

    # No Games (or no edges / no Players) -> only the empty assignment exists.
    if n_games == 0 or len(graph.player_ids) == 0 or graph.pi.size == 0:
        return (0, 0.0)

    # Per-Game roster bounds L_j, U_j in sorted-game-index order.
    game_by_id = {g.id: g for g in inst.games}
    L = [int(game_by_id[gid].min_players) for gid in game_ids]
    U = [int(game_by_id[gid].max_players) for gid in game_ids]

    # Group Eligible_Edge indices by game (sorted game index). Each entry maps
    # the game index to the list of (edge_index, player_index) for its edges.
    pi = graph.pi
    gj = graph.gj
    edges_by_game: list[list[tuple[int, int]]] = [[] for _ in range(n_games)]
    for e in range(int(pi.size)):
        edges_by_game[int(gj[e])].append((e, int(pi[e])))

    # Overlapping_Games as pairs of sorted game indices (Req 4.5): a Player may
    # not appear in both games of such a pair.
    game_index = {gid: j for j, gid in enumerate(game_ids)}
    overlap_idx_pairs: list[tuple[int, int]] = []
    for pair in graph.overlap_pairs:
        a, b = tuple(pair)
        overlap_idx_pairs.append((game_index[a], game_index[b]))

    # Per-edge (1 - c): the unscaled secondary contribution of selecting edge e,
    # read straight from the graph so it equals the Evaluator's number (Req 9.7).
    quality = [1.0 - float(graph.c[e]) for e in range(int(pi.size))]

    # Build each Game's choice list: "not formed" (None), plus one entry per
    # subset of its Eligible Players whose size is in [L_j, U_j]. A Game with
    # fewer eligible Players than L_j can only stay not formed.
    choices_per_game: list[list[_Choice]] = []
    for j in range(n_games):
        edges = edges_by_game[j]
        options: list[_Choice] = [None]  # not formed
        lo = L[j]
        hi = min(U[j], len(edges))
        for size in range(lo, hi + 1):
            for combo in combinations(edges, size):
                # combo is a tuple of (edge_index, player_index); a Game's roster
                # has one edge per distinct Player, so its players are distinct
                # by construction (each Player index appears at most once in the
                # edges incident to a single Game).
                options.append(tuple(edge for edge, _player in combo))
        choices_per_game.append(options)

    best_formed = 0
    best_quality = 0.0  # the empty assignment: zero games formed, zero quality

    # Enumerate every combination of per-Game choices.
    for combo in product(*choices_per_game):
        # Players used per game (for overlap checking) and running totals.
        players_in_game: list[set[int]] = []
        formed = 0
        total_quality = 0.0
        for j, choice in enumerate(combo):
            if choice is None:
                players_in_game.append(set())
                continue
            formed += 1
            players = set()
            for e in choice:
                players.add(int(pi[e]))
                total_quality += quality[e]
            players_in_game.append(players)

        # Overlap feasibility: for every Overlapping_Games pair, no Player may be
        # in both formed rosters (Req 9.1 overlap constraint).
        feasible = True
        for ja, jb in overlap_idx_pairs:
            if players_in_game[ja] & players_in_game[jb]:
                feasible = False
                break
        if not feasible:
            continue

        # Lexicographic maximum: maximize formed count, then total quality.
        if formed > best_formed or (
            formed == best_formed and total_quality > best_quality
        ):
            best_formed = formed
            best_quality = total_quality

    return (best_formed, best_quality)
