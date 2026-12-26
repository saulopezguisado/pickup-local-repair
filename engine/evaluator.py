"""The Evaluator: the single scorer for every Method (Req 5).

Every Method returns a Raw_Assignment; the Evaluator is the sole component that
decides feasibility, applies the game-formation rule, and computes the
objectives, so comparisons across Methods are fair and the L/U rule is applied
consistently (P3, P6).

Public surface (design.md, "Evaluator"):

- :class:`EvaluationResult` -- a frozen dataclass carrying the Final_Assignment,
  the formed / not-formed / over-capacity game sets, the Waitlisted_Players, the
  per-Game unfilled counts, the four Constraint_Violation counts, the feasible
  flag, the lexicographic Static_Objective, the optional Weighted_Variant and
  Dynamic objectives, Churn and reassignments, and the objective-mismatch
  indicator.
- :func:`evaluate` -- scores one Raw_Assignment against an Instance and its
  Eligibility_Graph.

Order of operations (design.md, "Evaluator"):

1. Unknown Player/Game id in the Raw_Assignment -> ``ValidationError`` (Req 5.11).
2. Four Constraint_Violation counts (Req 5.1):
   (a) pairs that are not Eligible_Edges;
   (b) Games with distinct-player count n_j > U_j;
   (c) per Player, each overlapping pair of Games held (Req 5.1c);
   (d) extra copies of a (Player, Game) pair (Req 5.1d).
3. n_j = distinct Players; classify formed / not-formed / over-capacity (Req 5.2).
4. Final_Assignment = deduplicated pairs of Formed_Games only; pairs of
   Not_Formed_Games and over-capacity Games are excluded (Req 5.3).
5. Waitlisted_Players = Players with >= 1 Eligible_Edge and no pair in Final
   (Req 5.4), including Players released by step 4.
6. Static_Objective = (|formed|, Sum (1 - c) over Final) (Req 5.9); the
   Weighted_Variant Z_beta is computed only when requested, else ``None``; with
   a prior assignment x0 the Dynamic_Objective (|formed|, Sum (1 - c) - gamma *
   |z|) and Churn / reassignments are computed per the Glossary (Req 5.9).
7. A ``reported_obj`` that differs from the Evaluator's value by > 1e-6 on
   either level sets ``objective_mismatch`` (Req 5.13); only the Evaluator's
   value is ever used downstream.

Edge costs c_ij are read from the ``EligibilityGraph`` arrays via
``graph.lookup`` so the Evaluator never recomputes them -- the graph is the
single source of edge values (Req 3.10, design "Single source of edge values").

Only the standard library and engine internals are used here (Req 1.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from engine.eligibility import EligibilityGraph
from engine.model import Instance, ValidationError

__all__ = ["Assignment", "EvaluationResult", "evaluate"]

# A set of (player_id, game_id) pairs. The Final_Assignment is a frozenset; the
# Raw_Assignment arrives as an ordered sequence so duplicates stay observable
# (Req 5.1d).
Assignment = frozenset


# Absolute tolerance for the Method-vs-Evaluator objective comparison (Req 5.13).
_MISMATCH_TOL = 1e-6


@dataclass(frozen=True)
class EvaluationResult:
    """The Evaluator's scoring of one Raw_Assignment (Req 5).

    Fields (design.md, "Results"):

    - ``final`` -- the Final_Assignment as a ``frozenset`` of ``(player_id,
      game_id)`` pairs (Req 5.3).
    - ``formed`` / ``not_formed`` / ``over_capacity`` -- the Game id sets with
      L_j <= n_j <= U_j, n_j < L_j, and n_j > U_j respectively (Req 5.2).
    - ``waitlisted`` -- the Waitlisted_Player id set (Req 5.4).
    - ``unfilled`` -- U_j - n_j per Game on the Final_Assignment, so a
      Not_Formed_Game or over-capacity Game reports U_j (Req 1.1).
    - ``violations`` -- the four non-negative counts keyed ``ineligible``,
      ``over_capacity``, ``overlap``, ``duplicate`` (Req 5.1).
    - ``feasible`` -- ``True`` iff every violation count is zero (Req 5.12).
    - ``static_obj`` -- the lexicographic Static_Objective ``(|formed|,
      Sum (1 - c) x over Final)`` (Req 5.9).
    - ``dynamic_obj`` -- the lexicographic Dynamic_Objective ``(|formed|,
      Sum (1 - c) x - gamma * |z|)`` when a prior assignment was supplied, else
      ``None`` (Req 5.9).
    - ``weighted_obj`` -- the Weighted_Variant Z_beta when requested, else
      ``None`` (Req 5.9).
    - ``churn`` / ``reassignments`` -- the per-event Churn and reassignment
      counts when a prior assignment was supplied, else ``None`` (Req 5.9,
      Glossary).
    - ``objective_mismatch`` -- ``(method_value, evaluator_value)`` when a
      reported objective disagreed by more than 1e-6 on either level, else
      ``None`` (Req 5.13).
    """

    final: Assignment
    formed: frozenset
    not_formed: frozenset
    over_capacity: frozenset
    waitlisted: frozenset
    unfilled: Mapping[str, int]
    violations: Mapping[str, int]
    feasible: bool
    static_obj: tuple
    dynamic_obj: Optional[tuple]
    weighted_obj: Optional[float]
    churn: Optional[int]
    reassignments: Optional[int]
    objective_mismatch: Optional[tuple]


def _distinct_players_per_game(
    raw: Sequence[tuple], game_ids: set
) -> dict[str, set]:
    """Return a map game_id -> set of distinct Player ids assigned to it.

    Only pairs whose Game id is known are included; unknown ids are caught
    earlier (Req 5.11), so every pair here references a real Game.
    """
    per_game: dict[str, set] = {gid: set() for gid in game_ids}
    for pid, gid in raw:
        per_game[gid].add(pid)
    return per_game


def _count_duplicates(raw: Sequence[tuple]) -> int:
    """Count extra copies of each (Player, Game) pair (Req 5.1d).

    A pair appearing ``k`` times contributes ``k - 1`` duplicate violations.
    """
    counts: dict[tuple, int] = {}
    for pair in raw:
        counts[pair] = counts.get(pair, 0) + 1
    return sum(k - 1 for k in counts.values())


def _count_overlap_violations(
    raw: Sequence[tuple], overlap_pairs: frozenset
) -> int:
    """Count, per Player, each pair of Overlapping_Games the Player holds.

    A Player assigned to two Games whose ids form an Overlapping_Games pair
    contributes one violation per such conflicting Game pair (Req 5.1c). Games a
    Player holds are deduplicated first so a duplicate (Player, Game) pair does
    not inflate the overlap count (it is a type (d) violation instead).
    """
    games_by_player: dict[str, set] = {}
    for pid, gid in raw:
        games_by_player.setdefault(pid, set()).add(gid)

    total = 0
    for held in games_by_player.values():
        if len(held) < 2:
            continue
        held_list = sorted(held)
        for a_i in range(len(held_list)):
            for b_i in range(a_i + 1, len(held_list)):
                if frozenset((held_list[a_i], held_list[b_i])) in overlap_pairs:
                    total += 1
    return total


def _edge_cost(graph: EligibilityGraph, pid: str, gid: str) -> float:
    """Return the Edge_Cost c_ij for an Eligible_Edge, read from the graph.

    The pair is an Eligible_Edge (every pair in the Final_Assignment is), so
    ``lookup`` returns a valid index and ``c`` is read straight from the graph
    arrays -- the single source of edge values (Req 3.10).
    """
    idx = graph.lookup(pid, gid)
    # Final pairs are always eligible, so idx is never None here.
    return float(graph.c[idx])


def _secondary_quality(graph: EligibilityGraph, final: Assignment) -> float:
    """Sum of (1 - c_ij) over the Final_Assignment (Req 5.9, secondary level).

    Summed in sorted pair order, so the last bits do not depend on the process
    hash seed (decision D37, Req 16.5).
    """
    return sum(1.0 - _edge_cost(graph, pid, gid) for pid, gid in sorted(final))


def evaluate(
    inst: Instance,
    graph: EligibilityGraph,
    raw: Sequence[tuple],
    prior: Optional[Assignment] = None,
    reported_obj: Any = None,
    weighted_variant: bool = False,
    cancelling_player: Optional[str] = None,
) -> EvaluationResult:
    """Score a Raw_Assignment against an Instance and its Eligibility_Graph.

    Follows the design order of operations (Req 5.1-5.4, 5.9, 5.11-5.13):

    1. An unknown Player or Game id in ``raw`` raises :class:`ValidationError`
       naming it, before any scoring (Req 5.11).
    2. The four Constraint_Violation counts are computed (Req 5.1).
    3. Each Game is classified formed / not-formed / over-capacity by its
       distinct-player count against L_j and U_j (Req 5.2).
    4. The Final_Assignment keeps only deduplicated pairs of Formed_Games
       (Req 5.3).
    5. Waitlisted_Players are the Players with an Eligible_Edge and no pair in
       Final (Req 5.4).
    6. The lexicographic Static_Objective is computed from Final; the
       Weighted_Variant Z_beta is computed only when ``weighted_variant`` is
       True; with ``prior`` the Dynamic_Objective, Churn, and reassignments are
       computed (Req 5.9).
    7. A ``reported_obj`` disagreeing by > 1e-6 on either objective level sets
       ``objective_mismatch`` (Req 5.13).

    ``prior`` is the prior assignment x0 for dynamic re-optimization;
    ``cancelling_player``, when given, is excluded from Churn and reassignments
    per the Glossary. ``reported_obj`` is the Method's own objective value, used
    only for the mismatch check -- never for metrics (Req 5.13).
    """
    if not isinstance(inst, Instance):
        raise ValidationError(
            [("Instance", "inst", f"expected an Instance, got {type(inst).__name__}")]
        )

    player_ids = {p.id for p in inst.players}
    game_ids = {g.id for g in inst.games}
    games_by_id = {g.id: g for g in inst.games}

    # Normalize the raw assignment to a list of (player_id, game_id) tuples so
    # ordering and duplicates are preserved for the duplicate count (Req 5.1d).
    raw_pairs: list[tuple] = [tuple(pair) for pair in raw]

    # --- Step 1: unknown ids -> ValidationError (Req 5.11). ---
    failures: list[tuple[str, str, str]] = []
    for pair in raw_pairs:
        if len(pair) != 2:
            failures.append(
                ("raw_assignment", str(pair), "assignment entry must be a (player_id, game_id) pair")
            )
            continue
        pid, gid = pair
        if pid not in player_ids:
            failures.append(
                ("raw_assignment", f"({pid}, {gid})", f"unknown Player id {pid!r}")
            )
        if gid not in game_ids:
            failures.append(
                ("raw_assignment", f"({pid}, {gid})", f"unknown Game id {gid!r}")
            )
    if failures:
        raise ValidationError(failures)

    # --- Step 2: Constraint_Violation counts (Req 5.1). ---
    # (a) pairs that are not Eligible_Edges. Counts every occurrence, including
    # repeated copies of an ineligible pair.
    ineligible = sum(
        1 for pid, gid in raw_pairs if graph.lookup(pid, gid) is None
    )
    # (d) extra copies of a (Player, Game) pair.
    duplicate = _count_duplicates(raw_pairs)
    # (c) per Player, each overlapping pair of Games held.
    overlap = _count_overlap_violations(raw_pairs, graph.overlap_pairs)

    # Distinct players per game drive classification and the (b) count.
    per_game = _distinct_players_per_game(raw_pairs, game_ids)

    # --- Step 3: classify each Game (Req 5.2). ---
    formed: set = set()
    not_formed: set = set()
    over_capacity: set = set()
    for gid, g in games_by_id.items():
        n_j = len(per_game[gid])
        if n_j > g.max_players:
            over_capacity.add(gid)
        elif n_j < g.min_players:
            not_formed.add(gid)
        else:
            formed.add(gid)

    # (b) Games with n_j > U_j.
    over_capacity_count = len(over_capacity)

    violations = {
        "ineligible": ineligible,
        "over_capacity": over_capacity_count,
        "overlap": overlap,
        "duplicate": duplicate,
    }
    feasible = all(v == 0 for v in violations.values())

    # --- Step 4: Final_Assignment = deduplicated pairs of Formed_Games (Req 5.3). ---
    final_set: set = set()
    for pid, gid in raw_pairs:
        if gid in formed:
            final_set.add((pid, gid))
    final: Assignment = frozenset(final_set)

    # --- Per-Game unfilled on the Final_Assignment (Req 1.1). ---
    # n_j on Final is the distinct players assigned to the game in Final; for
    # not-formed and over-capacity games no pair survives, so n_j = 0 and
    # unfilled = U_j.
    final_n: dict[str, int] = {gid: 0 for gid in game_ids}
    for _pid, gid in final:
        final_n[gid] += 1
    unfilled = {
        gid: games_by_id[gid].max_players - final_n[gid] for gid in game_ids
    }

    # --- Step 5: Waitlisted_Players (Req 5.4). ---
    # A Player with at least one Eligible_Edge and no pair in Final, including
    # players released from not-formed / over-capacity games.
    assigned_in_final = {pid for pid, _gid in final}
    # A Player has an Eligible_Edge iff their index appears among the graph's
    # edge endpoints (graph.pi), mapped back to the sorted id space.
    players_with_edge = {graph.player_ids[int(i)] for i in graph.pi}
    waitlisted = frozenset(
        pid for pid in players_with_edge if pid not in assigned_in_final
    )

    # --- Step 6a: lexicographic Static_Objective (Req 5.9). ---
    secondary = _secondary_quality(graph, final)
    static_obj = (len(formed), secondary)

    # --- Step 6b: Weighted_Variant Z_beta, only when requested (Req 5.9). ---
    weighted_obj: Optional[float] = None
    if weighted_variant:
        beta = float(inst.config.beta)
        weighted_obj = float(len(formed)) + beta * secondary

    # --- Step 6c: Dynamic_Objective, Churn, reassignments with a prior (Req 5.9). ---
    dynamic_obj: Optional[tuple] = None
    churn: Optional[int] = None
    reassignments: Optional[int] = None
    if prior is not None:
        prior_set: Assignment = frozenset(tuple(pair) for pair in prior)
        gamma = float(inst.config.gamma)
        # z counts changed (player, game) pairs between Final and the prior
        # assignment x0 (symmetric difference) (Glossary, Dynamic_Objective).
        changed_pairs = final.symmetric_difference(prior_set)
        n_z = len(changed_pairs)
        dynamic_obj = (len(formed), secondary - gamma * n_z)

        # Churn counts Players (excluding the cancelling Player) whose game
        # assignment differs between x0 and Final; reassignments is the subset
        # that are moves or additions only (Glossary, Churn).
        prior_games_by_player: dict[str, set] = {}
        for pid, gid in prior_set:
            prior_games_by_player.setdefault(pid, set()).add(gid)
        final_games_by_player: dict[str, set] = {}
        for pid, gid in final:
            final_games_by_player.setdefault(pid, set()).add(gid)

        affected_players = set(prior_games_by_player) | set(final_games_by_player)
        if cancelling_player is not None:
            affected_players.discard(cancelling_player)

        churn = 0
        reassignments = 0
        for pid in affected_players:
            before = prior_games_by_player.get(pid, set())
            after = final_games_by_player.get(pid, set())
            if before == after:
                continue
            churn += 1
            # A move (games before and after, differing) or an addition (none
            # before, some after) counts as a reassignment; a pure removal
            # (some before, none after) does not (Glossary).
            if after and after != before:
                reassignments += 1

    # --- Step 7: objective-mismatch indicator (Req 5.13). ---
    objective_mismatch: Optional[tuple] = None
    if reported_obj is not None:
        evaluator_value = dynamic_obj if prior is not None else static_obj
        if _objectives_disagree(reported_obj, evaluator_value):
            objective_mismatch = (reported_obj, evaluator_value)

    return EvaluationResult(
        final=final,
        formed=frozenset(formed),
        not_formed=frozenset(not_formed),
        over_capacity=frozenset(over_capacity),
        waitlisted=waitlisted,
        unfilled=unfilled,
        violations=violations,
        feasible=feasible,
        static_obj=static_obj,
        dynamic_obj=dynamic_obj,
        weighted_obj=weighted_obj,
        churn=churn,
        reassignments=reassignments,
        objective_mismatch=objective_mismatch,
    )


def _objectives_disagree(reported: Any, evaluator_value: tuple) -> bool:
    """True iff ``reported`` differs from the Evaluator value by > 1e-6.

    The lexicographic objective has two levels: the primary Formed_Game count
    (an exact integer) and the secondary quality term (a float). A disagreement
    on *either* level flags a mismatch (Req 5.13). ``reported`` may be a
    two-level ``(primary, secondary)`` pair; a scalar reported value is compared
    against the secondary level only.
    """
    try:
        rep_primary, rep_secondary = reported
    except (TypeError, ValueError):
        # Scalar reported objective: compare against the secondary level.
        return abs(float(reported) - float(evaluator_value[1])) > _MISMATCH_TOL

    eval_primary, eval_secondary = evaluator_value
    if abs(float(rep_primary) - float(eval_primary)) > _MISMATCH_TOL:
        return True
    if abs(float(rep_secondary) - float(eval_secondary)) > _MISMATCH_TOL:
        return True
    return False
