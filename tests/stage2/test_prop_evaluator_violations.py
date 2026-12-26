# Feature: s2-research-engine, Property 12: Evaluator counts injected violations
"""Property test: the Evaluator counts injected Constraint_Violations (Req 5.1, 5.2, 5.12).

**Property 12: Evaluator counts injected violations.**

For any feasible Raw_Assignment ``A`` of a valid ``Instance`` and any multiset of
injected defects, the Evaluator's per-type counts equal those injected,
``feasible`` is False iff any count > 0, and every Game's classification follows
the L/U rule on distinct-player counts.

Strategy. A valid small ``Instance`` is generated with a *geometry* that
guarantees a dense Eligibility_Graph: every Player is co-located with every Game
and shares a wide availability window, so with a large radius and small ``tau``
*every* (Player, Game) pair is an Eligible_Edge. Game intervals are drawn so
that whether two Games overlap is known to the test (a controllable number of
Games share one common interval; the rest are pairwise disjoint). On that base a
**feasible** Raw_Assignment is built directly (each assigned Player placed in at
most one Game, never above ``Uⱼ``, never two Overlapping_Games, no duplicate
pair), so it has zero violations of all four types.

Four independent defect injectors then add a *known* number of violations of
each type (Req 5.1):

(a) **ineligible** -- append pairs that are not Eligible_Edges. The base graph is
    complete over the real ids, so an ineligible pair is manufactured by adding
    a brand-new Player id *and* Game id to the Instance that have **no**
    Eligible_Edge between them (the new Player is placed far away / with a
    disjoint window), then referencing that pair. Each appended copy counts once
    (Req 5.1a).

(b) **over_capacity** -- push one or more Formed/empty Games above ``Uⱼ`` by
    assigning ``Uⱼ + 1`` distinct Players to them; each such Game contributes
    exactly one type-(b) violation and is classified as neither formed nor
    not-formed (Req 5.1b, 5.2).

(c) **overlap** -- assign a Player to two Games that are known to overlap; each
    such conflicting Game pair held by a Player counts once (Req 5.1c).

(d) **duplicate** -- append extra copies of an existing feasible (Player, Game)
    pair; ``k`` extra copies count as ``k`` duplicate violations (Req 5.1d).

The injectors are composed so their counts are additive and do not interfere:
over-capacity and overlap use *disjoint* sets of Games and Players from the
feasible base, and ineligible/duplicate only append pairs. The test asserts the
four Evaluator counts equal the injected counts exactly, ``feasible`` is False
iff the total is positive (Req 5.12), and each Game's formed / not-formed /
over-capacity classification matches a direct recomputation of ``nⱼ`` as the
number of distinct Players assigned to Game ``j`` against ``Lⱼ``/``Uⱼ``
(Req 5.2).

**Validates: Requirements 5.1, 5.2, 5.12**

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

# A single wide instant span (whole seconds, zero microseconds per Req 1.10).
# Players share this full window; "common" Games sit inside a sub-interval of it
# so they all pairwise overlap, while "disjoint" Games are packed into
# non-overlapping slots after it.
_BASE_EPOCH = 1_700_000_000  # 2023-11-14T22:13:20Z
_HOUR = 3_600
_DAY = 86_400


def _utc(sec: int) -> datetime:
    """Aware UTC datetime with zero microseconds from an epoch second."""
    return datetime.fromtimestamp(sec, tz=UTC)


def _config() -> Config:
    """A Config making the base geometry a *complete* Eligibility_Graph.

    All base Players and Games sit at the same coordinate, so Haversine distance
    is 0 <= r for any positive radius; ``tau`` is tiny so any non-trivial
    temporal overlap clears the threshold. ``alpha`` is fixed; cost does not
    affect violation counts or classification.
    """
    return Config(
        radius_mi=10.0,
        tau=1e-6,
        alpha=0.5,
        beta=0.0,
        gamma=0.0,
        seed=0,
    )


@st.composite
def _scenario(draw: st.DrawFn):
    """Build a base Instance plus a feasible Raw_Assignment and injected defects.

    Returns ``(inst, feasible_pairs, extra_pairs, expected)`` where ``expected``
    is the dict of injected per-type violation counts. The returned Instance
    includes the two extra "far" ids used to manufacture ineligible pairs.
    """
    # --- Game layout: `n_common` mutually overlapping Games + `n_disjoint`
    # pairwise-disjoint Games. Overlap among the common Games is total, so any
    # two of them form an Overlapping_Games pair. ---
    n_common = draw(st.integers(min_value=2, max_value=4))
    n_disjoint = draw(st.integers(min_value=1, max_value=4))

    common_start = _BASE_EPOCH
    common_end = _BASE_EPOCH + 6 * _HOUR  # all common games share this interval

    games: list[Game] = []
    # Common (mutually overlapping) games g0..g{n_common-1}: identical interval.
    for j in range(n_common):
        lo = draw(st.integers(min_value=1, max_value=3))
        hi = draw(st.integers(min_value=lo, max_value=lo + 3))
        games.append(
            Game(
                id=f"g{j}",
                lat=0.0,
                lon=0.0,
                start=_utc(common_start),
                end=_utc(common_end),
                min_players=lo,
                max_players=hi,
            )
        )
    # Disjoint games packed into later, non-overlapping day-apart slots.
    for k in range(n_disjoint):
        gid = n_common + k
        s = _BASE_EPOCH + (k + 2) * _DAY
        lo = draw(st.integers(min_value=1, max_value=3))
        hi = draw(st.integers(min_value=lo, max_value=lo + 3))
        games.append(
            Game(
                id=f"g{gid}",
                lat=0.0,
                lon=0.0,
                start=_utc(s),
                end=_utc(s + _HOUR),
                min_players=lo,
                max_players=hi,
            )
        )

    # --- Players: enough to fill capacities and seed each defect, all sharing a
    # window that spans every game interval so they are eligible everywhere. ---
    win_start = _BASE_EPOCH - _DAY
    win_end = _BASE_EPOCH + (n_disjoint + 3) * _DAY
    n_players = draw(st.integers(min_value=6, max_value=14))
    players: list[Player] = [
        Player(
            id=f"p{i}",
            lat=0.0,
            lon=0.0,
            avail_start=_utc(win_start),
            avail_end=_utc(win_end),
        )
        for i in range(n_players)
    ]

    # "Far" ids used to manufacture *distinct* ineligible pairs without
    # disturbing the complete base graph. One far Game gFAR sits ~half the globe
    # away at (0, 179); several far Players pFAR0.. sit at the base coordinate
    # (0, 0). Each (pFARk, gFAR) distance exceeds r, so every such pair is a
    # non-edge (eligibility fails on distance). Using a *different* far Player
    # per injected ineligible pair keeps the pairs distinct, so repeated
    # ineligible injections add no spurious duplicate (type-d) violation.
    #
    # gFAR has L = U = _MAX_FAR + 1, larger than the number of far Players ever
    # assigned, so even when every far Player is assigned to it n < L and gFAR is
    # a Not_Formed_Game: the ineligible pairs are excluded from the
    # Final_Assignment (Req 5.3) and surface only as type-(a) counts (Req 5.1a).
    _MAX_FAR = 3
    far_players = [
        Player(
            id=f"pFAR{k}",
            lat=0.0,
            lon=0.0,
            avail_start=_utc(win_start),
            avail_end=_utc(win_end),
        )
        for k in range(_MAX_FAR)
    ]
    far_start = _BASE_EPOCH + (n_disjoint + 2) * _DAY
    far_game = Game(
        id="gFAR",
        lat=0.0,
        lon=179.0,
        start=_utc(far_start),
        end=_utc(far_start + _HOUR),
        min_players=_MAX_FAR + 1,
        max_players=_MAX_FAR + 1,
    )
    players.extend(far_players)
    games.append(far_game)

    inst = Instance(
        players=tuple(players),
        games=tuple(games),
        config=_config(),
    )

    # Confirm the base graph is as expected: every (pFARk, gFAR) is NOT an edge.
    graph = build_graph(inst)
    for k in range(_MAX_FAR):
        assert graph.lookup(f"pFAR{k}", "gFAR") is None

    real_player_ids = [f"p{i}" for i in range(n_players)]

    # --- Build a FEASIBLE base assignment (zero violations). Each Player used
    # here is assigned to at most one Game, Games stay at or below Uⱼ, and no
    # Player is placed in two Games (so no overlap or duplicate). We fill each
    # common game up to a modest count <= Uⱼ using distinct Players. ---
    feasible_pairs: list[tuple[str, str]] = []
    next_player = 0
    # Fill only the common games here (disjoint games are left for over-capacity
    # injection to keep the counts cleanly separated); use at most min(Uj, 2).
    for j in range(n_common):
        g = games[j]
        want = min(g.max_players, 2)
        for _ in range(want):
            if next_player >= n_players:
                break
            feasible_pairs.append((f"p{next_player}", f"g{j}"))
            next_player += 1

    # Players still unused and available for defect seeding.
    free_players = real_player_ids[next_player:]

    extra_pairs: list[tuple[str, str]] = []
    expected = {"ineligible": 0, "over_capacity": 0, "overlap": 0, "duplicate": 0}

    # --- (a) ineligible: append DISTINCT known non-edges (pFARk, gFAR). Using a
    # different far Player each time keeps the pairs distinct, so no duplicate
    # (type-d) violation is introduced as a side effect. ---
    n_ineligible = draw(st.integers(min_value=0, max_value=_MAX_FAR))
    for k in range(n_ineligible):
        extra_pairs.append((f"pFAR{k}", "gFAR"))
    expected["ineligible"] = n_ineligible

    # --- (d) duplicate: append extra copies of an existing feasible pair. Each
    # extra copy is one duplicate violation; it does not change nⱼ (distinct
    # players) and both copies are eligible, so no other count moves. ---
    n_duplicate = draw(st.integers(min_value=0, max_value=3))
    if feasible_pairs and n_duplicate > 0:
        dup = feasible_pairs[0]
        for _ in range(n_duplicate):
            extra_pairs.append(dup)
        expected["duplicate"] = n_duplicate
    else:
        expected["duplicate"] = 0

    # --- (c) overlap: pick a free Player and assign it to two of the common
    # (mutually overlapping) Games. That is exactly one conflicting Game pair for
    # that Player => one type-(c) violation. Use a dedicated free Player so this
    # does not disturb the feasible base counts. These two assignments are
    # eligible and distinct pairs, so they add no ineligible/duplicate count;
    # they add one player to each of two common games (still <= Uj because we
    # only filled to min(Uj, 2) and these games have Uj >= 1 headroom only when
    # Uj > 2 -- so we guard capacity below). ---
    want_overlap = draw(st.booleans())
    if want_overlap and len(free_players) >= 1 and n_common >= 2:
        # Choose two common games that both still have capacity for one more
        # distinct player after the overlap player is added.
        pair_choice = None
        for a in range(n_common):
            for b in range(a + 1, n_common):
                na = sum(1 for _p, gg in feasible_pairs if gg == f"g{a}")
                nb = sum(1 for _p, gg in feasible_pairs if gg == f"g{b}")
                if na + 1 <= games[a].max_players and nb + 1 <= games[b].max_players:
                    pair_choice = (a, b)
                    break
            if pair_choice is not None:
                break
        if pair_choice is not None:
            op = free_players.pop(0)
            a, b = pair_choice
            extra_pairs.append((op, f"g{a}"))
            extra_pairs.append((op, f"g{b}"))
            expected["overlap"] = 1
        else:
            expected["overlap"] = 0
    else:
        expected["overlap"] = 0

    # --- (b) over_capacity: take a disjoint Game and assign Uj + 1 DISTINCT
    # free Players to it, so nⱼ = Uj + 1 > Uj => exactly one type-(b) violation
    # and the Game is classified as neither. Disjoint games share no interval, so
    # these assignments add no overlap; distinct players and a fresh game add no
    # duplicate; all are eligible. ---
    want_over = draw(st.booleans())
    if want_over and n_disjoint >= 1:
        gj = n_common  # first disjoint game id index
        g = games[gj]
        need = g.max_players + 1
        if len(free_players) >= need:
            for _ in range(need):
                p = free_players.pop(0)
                extra_pairs.append((p, f"g{gj}"))
            expected["over_capacity"] = 1
        else:
            expected["over_capacity"] = 0
    else:
        expected["over_capacity"] = 0

    return inst, feasible_pairs, extra_pairs, expected


def _distinct_counts(raw, game_ids):
    """Recompute nⱼ = number of distinct Players per Game (Req 5.2)."""
    per_game = {gid: set() for gid in game_ids}
    for pid, gid in raw:
        if gid in per_game:
            per_game[gid].add(pid)
    return {gid: len(ps) for gid, ps in per_game.items()}


@pytest.mark.criteria("5.1", "5.2", "5.12")
@given(scenario=_scenario())
def test_evaluator_counts_injected_violations(scenario) -> None:
    """Evaluator per-type counts equal the injected defects; feasibility and
    classification follow Req 5.1, 5.2, 5.12."""
    inst, feasible_pairs, extra_pairs, expected = scenario

    graph = build_graph(inst)
    raw = list(feasible_pairs) + list(extra_pairs)

    # Sanity: the feasible base alone must have zero violations (Req 5.1).
    base = evaluate(inst, graph, feasible_pairs)
    assert base.violations == {
        "ineligible": 0,
        "over_capacity": 0,
        "overlap": 0,
        "duplicate": 0,
    }, f"feasible base reported violations: {base.violations}"
    assert base.feasible is True

    result = evaluate(inst, graph, raw)

    # (1) Per-type counts equal the injected multiset exactly (Req 5.1). ---
    assert result.violations["ineligible"] == expected["ineligible"], (
        f"ineligible: got {result.violations['ineligible']}, "
        f"expected {expected['ineligible']}"
    )
    assert result.violations["over_capacity"] == expected["over_capacity"], (
        f"over_capacity: got {result.violations['over_capacity']}, "
        f"expected {expected['over_capacity']}"
    )
    assert result.violations["overlap"] == expected["overlap"], (
        f"overlap: got {result.violations['overlap']}, "
        f"expected {expected['overlap']}"
    )
    assert result.violations["duplicate"] == expected["duplicate"], (
        f"duplicate: got {result.violations['duplicate']}, "
        f"expected {expected['duplicate']}"
    )

    # (2) feasible is False iff any count > 0 (Req 5.12). ---
    total = sum(expected.values())
    assert result.feasible == (total == 0), (
        f"feasible={result.feasible} but total injected={total}"
    )

    # (3) Every Game's classification follows the L/U rule on distinct-player
    # counts nⱼ (Req 5.2). Classes are mutually exclusive and exhaustive. ---
    game_ids = [g.id for g in inst.games]
    n = _distinct_counts(raw, game_ids)
    games_by_id = {g.id: g for g in inst.games}
    for gid in game_ids:
        g = games_by_id[gid]
        nj = n[gid]
        in_formed = gid in result.formed
        in_not_formed = gid in result.not_formed
        in_over = gid in result.over_capacity
        # Exactly one class.
        assert in_formed + in_not_formed + in_over == 1, (
            f"game {gid} not in exactly one class: formed={in_formed}, "
            f"not_formed={in_not_formed}, over_capacity={in_over}"
        )
        if nj > g.max_players:
            assert in_over, f"game {gid}: n={nj} > U={g.max_players} must be over_capacity"
        elif nj < g.min_players:
            assert in_not_formed, (
                f"game {gid}: n={nj} < L={g.min_players} must be not_formed"
            )
        else:
            assert in_formed, (
                f"game {gid}: L={g.min_players} <= n={nj} <= U={g.max_players} "
                "must be formed"
            )
