"""Proposed_Static -- Algorithm 1, Static Match Formation (Req 10).

The research contribution's static heuristic: a scalable, deterministic matcher
that enforces minimum-roster viability (nⱼ ≥ Lⱼ) before filling toward Uⱼ, so it
targets the lexicographic Static_Objective (first maximize Formed_Games, then
assignment quality) without an exact solve (Req 10.1).

The eight steps of Algorithm 1 are implemented as **separately callable
module-level functions** named exactly as the design and ``engine/ALGORITHM_1.md``
require (Req 10.1, 10.5):

    build_eligibility_graph  compute_edge_costs  rank_candidates
    construct_rosters        verify_min_rosters  form_and_fill
    resolve_time_conflicts   finalize

:func:`_core` calls each exactly once, in that order, per ``match`` (Req 10.1);
task 17.3 spies on that order and task 17.2 verifies every step name maps to a
function. The functions thread a single mutable :class:`_State` so each stays
independently testable while sharing the graph, costs, ranking, and roster.

Ablation (Req 10.6, 10.9). The flag is read from ``config.ablation`` and may be
at most one of ``{"no_distance", "no_temporal", "no_min_roster"}`` (the
dynamic-ablation ids ``no_recovery`` / ``no_churn_penalty`` are not static flags
and are ignored here -- the dynamic variants reuse the full static phase):

- ``no_distance``   -> rank with Edge_Cost at α′ = 0 (temporal only);
- ``no_temporal``   -> rank with Edge_Cost at α′ = 1 (distance only);
- ``no_min_roster`` -> target 1 instead of Lⱼ and skip step 5.

More than one static flag raises :class:`~engine.model.ValidationError` naming
the conflicting flags and returns no assignment (Req 10.9). In every variant the
Eligible_Edge filter of step 1 still applies, and the Evaluator always scores
against the true Lⱼ, Uⱼ, Haversine_Distance, Temporal_Compatibility, and Config
α (Req 10.6) -- the ablated α′ affects ranking order only.

Determinism (Req 10.4). Every ranking tie between equal Edge_Costs breaks by
ascending Player identifier then ascending Game identifier, and games are
ordered by ascending ``(slack, game_id)``, so two runs on the same Instance and
Config return identical assignments and objectives.

Feasibility (Req 10.2, 10.7, 10.8). Rosters are built overlap-aware in steps 4
and 6, so step 7 is a guard that is a checked no-op on correct runs; releasing a
whole game keeps every non-empty game at Lⱼ ≤ nⱼ ≤ Uⱼ, so the Evaluator reports
zero Constraint_Violations and releases zero Players. An unformable Instance
(including |E| = 0, |P| = 0, or |G| = 0) returns an empty Final_Assignment with
every eligible Player on the waitlist, without raising (Req 10.8).

All edge values (``d``, ``t``, the ids behind ``pi`` / ``gj``) are read from the
single :class:`~engine.eligibility.EligibilityGraph`; the ablated costs are
recomputed from that graph's ``d`` and ``t`` so no geometry is recomputed here
(Req 4.1, single source). Explicit_Edges keep ``c = 0`` under every α′ (Req 4.7).

Only the standard library, NumPy, and engine internals are used (Req 1.2); the
``core`` is wrapped by :func:`engine.methods.base.make_match` and resolved by the
registry as ``engine.methods.proposed_static:match`` for ``"Proposed"`` and the
three static-ablation ids (Req 1.6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from engine.eligibility import EligibilityGraph
from engine.methods.base import make_match
from engine.model import Config, Instance, ValidationError

__all__ = [
    "match",
    "build_eligibility_graph",
    "compute_edge_costs",
    "rank_candidates",
    "construct_rosters",
    "verify_min_rosters",
    "form_and_fill",
    "resolve_time_conflicts",
    "finalize",
]

# The three mutually exclusive static ablation flags (Req 10.6, 10.9). The
# dynamic-ablation flags (no_recovery, no_churn_penalty) are deliberately absent:
# the dynamic variants reuse the full static phase with no static flag set.
_STATIC_FLAGS: frozenset[str] = frozenset(
    {"no_distance", "no_temporal", "no_min_roster"}
)


# ---------------------------------------------------------------------------
# Shared state threaded through the eight steps
# ---------------------------------------------------------------------------
@dataclass
class _State:
    """Mutable state threaded through Algorithm 1's eight step functions.

    Each step reads and/or populates fields of this object; keeping one state
    object lets every step be a separately callable function (Req 10.1) while
    sharing the graph, ablated costs, candidate ranking, and the in-progress
    rosters.
    """

    inst: Instance
    # The static ablation flag for this run (one of ``_STATIC_FLAGS`` or None).
    flag: Optional[str]

    # Step 1: the Eligibility_Graph (single source of d, T, c, and ids).
    graph: Optional[EligibilityGraph] = None

    # Lⱼ, Uⱼ, and the ranking target (Lⱼ, or 1 under no_min_roster) per game id.
    lower: dict[str, int] = field(default_factory=dict)
    upper: dict[str, int] = field(default_factory=dict)
    target: dict[str, int] = field(default_factory=dict)

    # Overlap adjacency: game id -> set of game ids that overlap it (Req 4.5).
    overlap_of: dict[str, set[str]] = field(default_factory=dict)

    # Step 2: ablated Edge_Cost per edge index (α′), aligned to graph edge order.
    cost: list[float] = field(default_factory=list)

    # Step 3: candidate edges as (c, player_id, game_id) sorted ascending, and
    # the per-game candidate lists in that same rank order.
    ranked: list[tuple[float, str, str]] = field(default_factory=list)
    cands_by_game: dict[str, list[tuple[float, str]]] = field(default_factory=dict)

    # Rosters under construction: game id -> ordered list of player ids, and the
    # reverse map player id -> set of game ids currently held.
    roster: dict[str, list[str]] = field(default_factory=dict)
    games_of_player: dict[str, set[str]] = field(default_factory=dict)

    # Set of game ids released because they could not reach Lⱼ (step 5).
    released: set[str] = field(default_factory=set)

    # Step 8 output: Raw_Assignment pairs and unfilled positions per game id.
    raw: list[tuple[str, str]] = field(default_factory=list)
    unfilled: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _static_flag(config: Config) -> Optional[str]:
    """Return the single static ablation flag, or None; raise if more than one.

    Reads ``config.ablation`` (a frozenset of strings), keeps only the static
    flags, and enforces mutual exclusivity (Req 10.6, 10.9). The dynamic-ablation
    flags are ignored here so the dynamic variants can reuse this static phase.
    """
    present = sorted(f for f in config.ablation if f in _STATIC_FLAGS)
    if len(present) > 1:
        flags = ", ".join(present)
        raise ValidationError(
            [
                (
                    "Config",
                    "ablation",
                    f"at most one static ablation flag may be set; got: {flags}",
                )
            ]
        )
    return present[0] if present else None


def _alpha_prime(config: Config, flag: Optional[str]) -> float:
    """Return the ranking α′ for the ablation flag (Req 10.6).

    ``no_distance`` -> 0 (temporal only), ``no_temporal`` -> 1 (distance only),
    otherwise the Config α. ``no_min_roster`` does not change α′.
    """
    if flag == "no_distance":
        return 0.0
    if flag == "no_temporal":
        return 1.0
    return float(config.alpha)


def _overlaps(state: _State, game_a: str, game_b: str) -> bool:
    """True iff games ``game_a`` and ``game_b`` are Overlapping_Games."""
    return game_b in state.overlap_of.get(game_a, ())


def _player_conflicts(state: _State, player_id: str, game_id: str) -> bool:
    """True iff ``player_id`` already holds ``game_id`` or a game overlapping it.

    Encodes the overlap-aware admission rule shared by steps 4 and 6: a Player
    may hold several non-overlapping games but never two Overlapping_Games and
    never the same game twice (Req 5.1c, 5.1d, 10.7).
    """
    held = state.games_of_player.get(player_id)
    if not held:
        return False
    if game_id in held:
        return True
    return any(_overlaps(state, game_id, k) for k in held)


def _add_to_roster(state: _State, player_id: str, game_id: str) -> None:
    """Place ``player_id`` on ``game_id``'s roster and update the reverse map."""
    state.roster.setdefault(game_id, []).append(player_id)
    state.games_of_player.setdefault(player_id, set()).add(game_id)


def _fill_games(state: _State) -> None:
    """Fill rosters toward the per-game ``target`` from ranked candidates.

    Shared by step 4 (initial construction) and step 6(a) (retry for released
    games). Games are processed in ascending ``(slack, game_id)`` where
    ``slack_j = |eligible_j| − target_j`` (hardest-to-form first, Req 10.1 step
    4); within a game, candidates are taken in rank order, skipping any Player
    that would conflict, until the roster reaches ``target_j`` (Req 10.1).
    Partial rosters are kept; step 5 releases the ones that fall short.

    Only games listed in ``active`` (those not already released and not already
    at their target) are considered, so a second call retries exactly the games
    that step 5 released without disturbing the ones that already formed.
    """
    graph = state.graph
    assert graph is not None
    game_ids = graph.game_ids

    def slack(gid: str) -> int:
        return len(state.cands_by_game.get(gid, ())) - state.target.get(gid, 0)

    ordered = sorted(game_ids, key=lambda gid: (slack(gid), gid))
    for gid in ordered:
        if gid in state.released:
            continue
        target = state.target.get(gid, 0)
        roster = state.roster.setdefault(gid, [])
        if len(roster) >= target:
            continue
        for _c, pid in state.cands_by_game.get(gid, ()):
            if len(roster) >= target:
                break
            if _player_conflicts(state, pid, gid):
                continue
            _add_to_roster(state, pid, gid)


# ---------------------------------------------------------------------------
# Algorithm 1 -- the eight separately callable steps (Req 10.1, 10.5)
# ---------------------------------------------------------------------------
def build_eligibility_graph(state: _State, graph: EligibilityGraph) -> _State:
    """Step 1: adopt the Eligibility_Graph; the filters are always on (Req 10.1).

    The graph is built once by the common wrapper (``base.make_match``) with the
    ``(d ≤ r) & (T ≥ τ)`` filters applied even under ablation (Req 10.6); this
    step records it on the state and derives the per-game roster bounds, the
    ranking targets (Lⱼ, or 1 under ``no_min_roster``), the overlap adjacency,
    and the empty rosters the later steps fill.
    """
    state.graph = graph
    use_min_roster = state.flag != "no_min_roster"

    for g in state.inst.games:
        state.lower[g.id] = int(g.min_players)
        state.upper[g.id] = int(g.max_players)
        state.target[g.id] = int(g.min_players) if use_min_roster else 1
        state.roster[g.id] = []
        state.overlap_of[g.id] = set()

    # Expand the unordered overlap pairs into a symmetric adjacency map (Req 4.5).
    for pair in graph.overlap_pairs:
        a, b = tuple(pair)
        state.overlap_of.setdefault(a, set()).add(b)
        state.overlap_of.setdefault(b, set()).add(a)

    return state


def compute_edge_costs(state: _State, graph: EligibilityGraph) -> _State:
    """Step 2: compute Edge_Cost per Eligible_Edge at the ablated α′ (Req 10.1).

    Distance ``d`` and Temporal_Compatibility ``T`` are read from the graph (the
    single source, Req 4.1); the ablated cost is ``α′·d/r + (1−α′)·(1−T)`` with
    α′ from the flag (Req 10.6). Explicit_Edges keep ``c = 0`` under every α′
    (Req 4.7). The true Config-α costs on the graph are untouched, so the
    Evaluator still scores with Config α (Req 10.6).
    """
    r = float(state.inst.config.radius_mi)
    alpha = _alpha_prime(state.inst.config, state.flag)
    d = graph.d
    t = graph.t
    n = int(graph.pi.size)

    if graph.explicit:
        # Explicit_Edges have Edge_Cost 0 regardless of α′ (Req 4.7).
        state.cost = [0.0] * n
    else:
        state.cost = [
            alpha * (float(d[k]) / r) + (1.0 - alpha) * (1.0 - float(t[k]))
            for k in range(n)
        ]
    return state


def rank_candidates(state: _State, graph: EligibilityGraph) -> _State:
    """Step 3: rank candidate assignments by ascending Edge_Cost (Req 10.1, 10.4).

    Every Eligible_Edge becomes a ``(c, player_id, game_id)`` candidate; the full
    list and each per-game candidate list are sorted ascending by ``(c,
    player_id, game_id)``, so every tie between equal costs breaks by ascending
    Player id then Game id (Req 10.4). The per-game lists feed the overlap-aware
    roster construction of steps 4 and 6.
    """
    pi = graph.pi.tolist()
    gj = graph.gj.tolist()
    player_ids = graph.player_ids
    game_ids = graph.game_ids
    cost = state.cost

    ranked: list[tuple[float, str, str]] = []
    cands_by_game: dict[str, list[tuple[float, str]]] = {gid: [] for gid in game_ids}
    for k in range(len(pi)):
        pid = player_ids[pi[k]]
        gid = game_ids[gj[k]]
        c = cost[k]
        ranked.append((c, pid, gid))
        cands_by_game[gid].append((c, pid))

    ranked.sort(key=lambda rec: (rec[0], rec[1], rec[2]))
    for gid in cands_by_game:
        # (c, player_id); game id is fixed per list, so this is the step-3 order.
        cands_by_game[gid].sort(key=lambda rec: (rec[0], rec[1]))

    state.ranked = ranked
    state.cands_by_game = cands_by_game
    return state


def construct_rosters(state: _State, graph: EligibilityGraph) -> _State:
    """Step 4: build rosters, hardest-to-form game first, overlap-aware (Req 10.1).

    Games are ordered by ascending ``(slack_j, game_id)`` with ``slack_j =
    |eligible_j| − target_j``; each game pulls players from its ranked candidate
    list, skipping any player that already holds the game or a game overlapping
    it, until the roster reaches ``target_j`` (Lⱼ, or 1 under ``no_min_roster``).
    Rosters that fall short are kept for step 5 to release.
    """
    _fill_games(state)
    return state


def verify_min_rosters(state: _State, graph: EligibilityGraph) -> _State:
    """Step 5: release every game that did not reach Lⱼ (Req 10.1).

    Skipped in effect under ``no_min_roster`` (target was 1, so any game with at
    least one player is viable, Req 10.6): a game is released only when its
    roster size is below ``target_j``. Releasing clears the roster and frees its
    players for step 6's retry/fill.
    """
    if state.flag == "no_min_roster":
        # No minimum-roster enforcement: a game with nⱼ ≥ 1 is already viable
        # (target was 1), so nothing is released here (Req 10.6).
        return state

    for gid, roster in state.roster.items():
        if len(roster) < state.target.get(gid, 0):
            for pid in roster:
                held = state.games_of_player.get(pid)
                if held is not None:
                    held.discard(gid)
            state.roster[gid] = []
            state.released.add(gid)
    return state


def form_and_fill(state: _State, graph: EligibilityGraph) -> _State:
    """Step 6: retry released games, then fill formed games toward Uⱼ (Req 10.1).

    (a) Retry formation for games released in step 5 using players now free, with
    the same overlap-aware rule as step 4; a retried game is kept only if it
    reaches its target. (b) Walk the global ranked candidate list and add
    ``(player, game)`` iff the game is formed (roster at or above ``target_j``),
    has room (``nⱼ < Uⱼ``), and the player holds neither the game nor a game
    overlapping it -- filling by ascending Edge_Cost (highest 1 − cᵢⱼ first) so
    the heuristic targets the secondary objective level without dropping any
    Formed_Game (Req 10.1 step 6).
    """
    # (a) Retry released games. They were cleared and re-added to the candidate
    # ordering is unchanged, so re-running the fill picks them up (others are
    # already at target and are skipped). Keep a retried game only if it reaches
    # its target; otherwise release it again so step 7/8 leave it empty.
    retry_games = set(state.released)
    if retry_games:
        state.released = set()  # allow _fill_games to consider them
        # Any game already at/above target stays; only the retry games are below.
        _fill_games(state)
        for gid in retry_games:
            if len(state.roster.get(gid, [])) < state.target.get(gid, 0):
                # Still unformable: release again and free its players.
                for pid in state.roster.get(gid, []):
                    held = state.games_of_player.get(pid)
                    if held is not None:
                        held.discard(gid)
                state.roster[gid] = []
                state.released.add(gid)

    # (b) Fill formed games toward Uⱼ by ascending Edge_Cost (Req 10.1 step 6).
    for _c, pid, gid in state.ranked:
        roster = state.roster.get(gid, [])
        if len(roster) < state.target.get(gid, 0):
            continue  # game not formed -> never filled
        if len(roster) >= state.upper.get(gid, 0):
            continue  # already at Uⱼ
        if _player_conflicts(state, pid, gid):
            continue
        _add_to_roster(state, pid, gid)

    return state


def resolve_time_conflicts(state: _State, graph: EligibilityGraph) -> _State:
    """Step 7: guard against a player holding two Overlapping_Games (Req 10.1).

    Rosters are built overlap-aware in steps 4 and 6, so on a correct run this is
    a checked no-op. Defensively, if any player holds two overlapping games, keep
    the game with lower ablated cost (ties by game id) and drop the player from
    the other; if dropping takes a game below Lⱼ, release that game whole so
    every non-empty game still satisfies Lⱼ ≤ nⱼ ≤ Uⱼ (Req 10.7).
    """
    graph = state.graph
    assert graph is not None

    # Ablated cost of the (player, game) edge, for lower-cost tie-breaking.
    def edge_cost_of(pid: str, gid: str) -> float:
        for c, cand_pid in state.cands_by_game.get(gid, ()):
            if cand_pid == pid:
                return c
        return float("inf")

    changed = True
    while changed:
        changed = False
        for pid, held in list(state.games_of_player.items()):
            held_list = sorted(held)
            for a_i in range(len(held_list)):
                for b_i in range(a_i + 1, len(held_list)):
                    ga, gb = held_list[a_i], held_list[b_i]
                    if ga not in held or gb not in held:
                        continue
                    if not _overlaps(state, ga, gb):
                        continue
                    # Keep lower cost, drop the other (ties by game id ascending).
                    ca = edge_cost_of(pid, ga)
                    cb = edge_cost_of(pid, gb)
                    if (ca, ga) <= (cb, gb):
                        drop = gb
                    else:
                        drop = ga
                    roster = state.roster.get(drop, [])
                    if pid in roster:
                        roster.remove(pid)
                    held.discard(drop)
                    changed = True
                    # If the game fell below Lⱼ, release it whole (Req 10.7).
                    if len(roster) < state.target.get(drop, 0):
                        for other in list(roster):
                            o_held = state.games_of_player.get(other)
                            if o_held is not None:
                                o_held.discard(drop)
                        state.roster[drop] = []
                        state.released.add(drop)
    return state


def finalize(state: _State, graph: EligibilityGraph) -> _State:
    """Step 8: emit the Raw_Assignment and unfilled positions per game (Req 10.1).

    The Raw_Assignment is every ``(player_id, game_id)`` on a surviving roster,
    ordered by ``(game_id, player_id)`` for a deterministic result (Req 10.4).
    Unfilled positions are ``Uⱼ − nⱼ`` for every game, so a released or empty game
    reports ``Uⱼ`` (Req 10.1 step 8, 10.8). Rosters are at or below Uⱼ by
    construction, so unfilled is never negative.
    """
    raw: list[tuple[str, str]] = []
    unfilled: dict[str, int] = {}
    for g in state.inst.games:
        gid = g.id
        roster = state.roster.get(gid, [])
        for pid in sorted(roster):
            raw.append((pid, gid))
        unfilled[gid] = state.upper.get(gid, int(g.max_players)) - len(roster)

    raw.sort(key=lambda pair: (pair[1], pair[0]))
    state.raw = raw
    state.unfilled = unfilled
    return state


# ---------------------------------------------------------------------------
# core + the public match callable
# ---------------------------------------------------------------------------
def _core(
    inst: Instance, graph: EligibilityGraph
) -> tuple[list[tuple[str, str]], Any, Optional[Mapping[str, Any]]]:
    """Run Algorithm 1's eight steps once each, in order (Req 10.1).

    Returns the Raw_Assignment, ``None`` for ``reported_obj`` (Proposed_Static
    does not report its own objective; the Evaluator scores it, Req 5.9), and a
    ``solver_info`` mapping recording the ablation flag, α′, and the per-game
    unfilled positions. More than one static ablation flag raises
    :class:`~engine.model.ValidationError` before any step runs (Req 10.9).
    """
    flag = _static_flag(inst.config)
    state = _State(inst=inst, flag=flag)

    # Each step exactly once, in order (Req 10.1). task 17.3 spies this order.
    build_eligibility_graph(state, graph)
    compute_edge_costs(state, graph)
    rank_candidates(state, graph)
    construct_rosters(state, graph)
    verify_min_rosters(state, graph)
    form_and_fill(state, graph)
    resolve_time_conflicts(state, graph)
    finalize(state, graph)

    solver_info: dict[str, Any] = {
        "ablation": flag,
        "alpha_prime": _alpha_prime(inst.config, flag),
        "unfilled": dict(state.unfilled),
    }
    return state.raw, None, solver_info


_core.method_id = "Proposed"  # type: ignore[attr-defined]

# The public Method callable, assembled by the common wrapper (Req 1.1, 1.4).
match = make_match(_core)
