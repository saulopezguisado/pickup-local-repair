"""Tests for the S9 shared source-repair skeleton (task 4, R4/R7).

Coverage required by the task:

* multi-game move-time source classification;
* formed donor at exactly ``L_j`` (protected) and at ``L_j + 1`` (may donate);
* overlap, capacity, and duplicate handling;
* failed-fill reverse-order rollback with append-only audit retention;
* input immutability and determinism;
* all pair masks;
* property tests with at least 100 generated examples.

Every test is labelled with the S9 acceptance criteria it verifies.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.methods import b3_flow, b3_repair, proposed_static, s9_diagnostics
from engine.methods.s9_diagnostics import DIAGNOSTIC_MATCHES
from engine.methods.s9_sources import (
    MOVE_SOURCES,
    ROLLBACK_TARGET_DID_NOT_REACH_L,
    SOURCE_FREE,
    SOURCE_SURPLUS,
    SOURCE_UNFORMED,
    SourceAudit,
    assert_reconciled,
    fill_rows,
    game_summary_rows,
    move_rows,
    reconciliation_errors,
    repair_from_assignment,
    source_mask_tuple,
    v3_equivalent_counters,
)
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc
BASE = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Fixed-instance builders
# ---------------------------------------------------------------------------
def at(hours: float = 0.0, minutes: float = 0.0) -> datetime:
    return BASE + timedelta(hours=hours, minutes=minutes)


def make_config(seed: int = 0) -> Config:
    return Config(
        radius_mi=100.0,
        tau=0.5,
        alpha=0.5,
        beta=0.0,
        gamma=0.0,
        seed=seed,
    )


def make_player(
    pid: str,
    *,
    lat: float = 0.0,
    lon: float = 0.0,
    start: datetime | None = None,
    end: datetime | None = None,
) -> Player:
    return Player(
        id=pid,
        lat=lat,
        lon=lon,
        avail_start=start if start is not None else at(0),
        avail_end=end if end is not None else at(12),
    )


def make_game(
    gid: str,
    *,
    start: datetime,
    end: datetime,
    lo: int,
    hi: int,
    lat: float = 0.0,
    lon: float = 0.0,
) -> Game:
    return Game(
        id=gid,
        lat=lat,
        lon=lon,
        start=start,
        end=end,
        min_players=lo,
        max_players=hi,
    )


def make_instance(
    players,
    games,
    edges=None,
    *,
    seed: int = 0,
) -> Instance:
    return Instance(
        players=tuple(players),
        games=tuple(games),
        config=make_config(seed),
        explicit_edges=None if edges is None else frozenset(edges),
    )


def run_repair(inst: Instance, start_raw, mask, audit=None):
    graph = build_graph(inst)
    return repair_from_assignment(inst, graph, start_raw, mask, audit)


def public_instance(inst: Instance) -> Instance:
    """Return the Instance a public ``match`` rebuilds from players/games/config.

    The common ``match(players, games, config)`` signature cannot carry an
    explicit edge set, so reference cores must be evaluated on this geometry
    graph when they are compared with a public arm.
    """
    return Instance(
        players=inst.players,
        games=inst.games,
        config=inst.config,
        metadata=inst.metadata,
    )


def scenario_all_sources():
    """Target needs 3; free, unformed, and surplus sources are all available."""
    players = [make_player(f"p{i}") for i in range(1, 5)]
    games = [
        make_game("gT", start=at(0), end=at(2), lo=3, hi=3),
        make_game("gU", start=at(0), end=at(2), lo=2, hi=2),
        make_game("gS", start=at(0), end=at(2), lo=1, hi=2),
    ]
    edges = [
        ("p1", "gS"),
        ("p2", "gS"),
        ("p3", "gU"),
        ("p1", "gT"),
        ("p2", "gT"),
        ("p3", "gT"),
        ("p4", "gT"),
    ]
    start = [("p1", "gS"), ("p2", "gS"), ("p3", "gU")]
    return make_instance(players, games, edges), start


def scenario_multi_game_unformed():
    """p5 holds unformed gA and formed gB; gA is the preferred source."""
    players = [make_player(pid) for pid in ("p5", "p6", "p7")]
    games = [
        make_game("gT", start=at(0), end=at(2), lo=2, hi=2),
        make_game("gA", start=at(2), end=at(4), lo=2, hi=2),
        make_game("gB", start=at(4), end=at(6), lo=1, hi=2),
    ]
    edges = [
        ("p5", "gA"),
        ("p5", "gB"),
        ("p6", "gB"),
        ("p5", "gT"),
        ("p7", "gT"),
    ]
    start = [("p5", "gA"), ("p5", "gB"), ("p6", "gB")]
    return make_instance(players, games, edges), start


def scenario_multi_game_surplus():
    """The unformed source leaves an overlapping game, so surplus gB is used."""
    players = [make_player(pid) for pid in ("p5", "p6", "p7")]
    games = [
        make_game("gT", start=at(0), end=at(1), lo=2, hi=2),
        make_game("gA", start=at(2.5), end=at(4.5), lo=2, hi=2),
        make_game("gB", start=at(0.5), end=at(2.5), lo=1, hi=2),
    ]
    edges = [
        ("p5", "gA"),
        ("p5", "gB"),
        ("p6", "gB"),
        ("p5", "gT"),
        ("p7", "gT"),
    ]
    start = [("p5", "gA"), ("p5", "gB"), ("p6", "gB")]
    return make_instance(players, games, edges), start


def scenario_donor_at_L():
    players = [make_player("p1"), make_player("p2")]
    games = [
        make_game("gT", start=at(0), end=at(2), lo=2, hi=2),
        make_game("gD", start=at(0), end=at(2), lo=1, hi=1),
    ]
    edges = [("p1", "gD"), ("p1", "gT"), ("p2", "gT")]
    return make_instance(players, games, edges), [("p1", "gD")]


def scenario_donor_at_L_plus_one():
    players = [make_player("p1"), make_player("p2"), make_player("p3")]
    games = [
        make_game("gT", start=at(0), end=at(2), lo=2, hi=2),
        make_game("gD", start=at(0), end=at(2), lo=1, hi=2),
    ]
    edges = [
        ("p1", "gD"),
        ("p3", "gD"),
        ("p1", "gT"),
        ("p2", "gT"),
        ("p3", "gT"),
    ]
    return make_instance(players, games, edges), [("p1", "gD"), ("p3", "gD")]


def scenario_failed_fill():
    """Target needs 3 but only a free and an unformed player can be moved."""
    players = [make_player("p1"), make_player("p2")]
    games = [
        make_game("gT", start=at(0), end=at(2), lo=3, hi=3),
        make_game("gU", start=at(0), end=at(2), lo=2, hi=2),
    ]
    edges = [("p2", "gU"), ("p1", "gT"), ("p2", "gT")]
    return make_instance(players, games, edges), [("p2", "gU")]


def geometry_instance(seed: int = 0) -> Instance:
    """A small geometry-built instance with distinct edge costs."""
    players = [
        make_player(
            f"p{i}",
            lat=((i * 7) % 11 - 5) * 0.001,
            lon=((i * 3) % 9 - 4) * 0.001,
        )
        for i in range(1, 16)
    ]
    games = [
        make_game(
            "gA",
            start=at(0),
            end=at(2),
            lo=3,
            hi=4,
            lat=0.001,
            lon=-0.001,
        ),
        make_game(
            "gB",
            start=at(1),
            end=at(3),
            lo=2,
            hi=3,
            lat=-0.002,
            lon=0.002,
        ),
        make_game(
            "gC",
            start=at(3),
            end=at(5),
            lo=2,
            hi=3,
            lat=0.002,
            lon=0.001,
        ),
        make_game(
            "gD",
            start=at(5),
            end=at(7),
            lo=1,
            hi=2,
            lat=-0.001,
            lon=-0.002,
        ),
    ]
    return make_instance(players, games, seed=seed)


# ---------------------------------------------------------------------------
# Hypothesis strategies: small valid instances, explicit and geometry graphs
# ---------------------------------------------------------------------------
@st.composite
def explicit_instances(draw):
    n_players = draw(st.integers(min_value=1, max_value=9))
    n_games = draw(st.integers(min_value=1, max_value=5))
    pids = tuple(f"p{i}" for i in range(n_players))
    gids = tuple(f"g{i}" for i in range(n_games))

    players = tuple(
        make_player(pid, lat=0.0, lon=0.0, start=at(0), end=at(12))
        for pid in pids
    )
    games = []
    for gid in gids:
        start_h = draw(st.integers(min_value=0, max_value=8))
        duration = draw(st.integers(min_value=1, max_value=3))
        lo = draw(st.integers(min_value=1, max_value=max(1, min(4, n_players))))
        hi = draw(
            st.integers(
                min_value=lo, max_value=max(lo, min(5, n_players))
            )
        )
        games.append(
            make_game(
                gid,
                start=at(start_h),
                end=at(start_h + duration),
                lo=lo,
                hi=hi,
            )
        )

    all_edges = [(pid, gid) for pid in pids for gid in gids]
    edges = draw(
        st.frozensets(st.sampled_from(all_edges), max_size=len(all_edges))
    )
    seed = draw(st.integers(min_value=0, max_value=1_000_000))
    return make_instance(players, games, edges, seed=seed)


@st.composite
def geometry_instances(draw):
    n_players = draw(st.integers(min_value=1, max_value=14))
    n_games = draw(st.integers(min_value=1, max_value=5))
    players = tuple(
        make_player(
            f"p{i}",
            lat=draw(st.floats(min_value=-0.05, max_value=0.05)),
            lon=draw(st.floats(min_value=-0.05, max_value=0.05)),
            start=at(0),
            end=at(12),
        )
        for i in range(n_players)
    )
    games = []
    for j in range(n_games):
        start_h = draw(st.integers(min_value=0, max_value=9))
        duration = draw(st.integers(min_value=1, max_value=3))
        lo = draw(st.integers(min_value=1, max_value=max(1, min(4, n_players))))
        hi = draw(
            st.integers(
                min_value=lo, max_value=max(lo, min(5, n_players))
            )
        )
        games.append(
            make_game(
                f"g{j}",
                start=at(start_h),
                end=at(start_h + duration),
                lo=lo,
                hi=hi,
                lat=draw(st.floats(min_value=-0.05, max_value=0.05)),
                lon=draw(st.floats(min_value=-0.05, max_value=0.05)),
            )
        )
    seed = draw(st.integers(min_value=0, max_value=1_000_000))
    return make_instance(players, games, seed=seed)


def s9_instances():
    return st.one_of(explicit_instances(), geometry_instances())


# ---------------------------------------------------------------------------
# Move-time source classification
# ---------------------------------------------------------------------------
@pytest.mark.criteria("4.4", "7.4")
def test_all_three_sources_are_classified_at_move_time():
    inst, start = scenario_all_sources()
    raw, counters, audit = run_repair(inst, start, MOVE_SOURCES)

    assert counters["commits"] == 1
    assert counters["moves"] == 3
    assert counters["attempted_free"] == 1
    assert counters["attempted_unformed"] == 1
    assert counters["attempted_surplus"] == 1
    assert counters["kept_free"] == 1
    assert counters["kept_unformed"] == 1
    assert counters["kept_surplus"] == 1

    by_player = {move.player_id: move for move in audit.moves}
    assert by_player["p1"].source_game == "gS"
    assert by_player["p1"].source_class == SOURCE_SURPLUS
    assert by_player["p3"].source_game == "gU"
    assert by_player["p3"].source_class == SOURCE_UNFORMED
    assert by_player["p4"].source_game is None
    assert by_player["p4"].source_class == SOURCE_FREE
    # p2 was left on the formed donor at exactly L and was not scanned again.
    assert set(by_player) == {"p1", "p3", "p4"}

    # The donor stayed at L; the unformed game was emptied; the target formed.
    held: dict[str, set[str]] = {}
    for pid, gid in raw:
        held.setdefault(gid, set()).add(pid)
    assert held["gS"] == {"p2"}
    assert held["gT"] == {"p1", "p3", "p4"}
    assert "gU" not in held

    # A later failed pass must not erase the committed working counters, and
    # its failed fill must remain in the append-only audit.
    assert counters["working"] == {
        "commits": 1,
        "moves_kept": 3,
        "kept_free": 1,
        "kept_unformed": 1,
        "kept_surplus": 1,
    }
    assert len(audit.fills) == 3
    assert [fill.successful for fill in audit.fills] == [False, True, False]
    assert_reconciled(counters, audit)


@pytest.mark.criteria("4.4", "7.4")
def test_multi_game_holder_contributes_the_game_actually_left_unformed():
    inst, start = scenario_multi_game_unformed()
    raw, counters, audit = run_repair(inst, start, MOVE_SOURCES)

    moves = {
        move.player_id: move
        for move in audit.moves
        if move.target_game == "gT" and move.kept
    }
    assert moves["p5"].source_game == "gA"
    assert moves["p5"].source_class == SOURCE_UNFORMED
    assert moves["p7"].source_class == SOURCE_FREE

    held: dict[str, set[str]] = {}
    for pid, gid in raw:
        held.setdefault(pid, set()).add(gid)
    assert held["p5"] == {"gB", "gT"}
    assert held["p6"] == {"gB"}
    assert counters["kept_unformed"] == 1
    assert counters["kept_surplus"] == 0
    assert_reconciled(counters, audit)


@pytest.mark.criteria("4.4", "7.4")
def test_multi_game_holder_falls_through_to_surplus_when_unformed_leaves_overlap():
    inst, start = scenario_multi_game_surplus()
    raw, counters, audit = run_repair(inst, start, MOVE_SOURCES)

    moves = {move.player_id: move for move in audit.moves}
    assert moves["p5"].source_game == "gB"
    assert moves["p5"].source_class == SOURCE_SURPLUS

    held: dict[str, set[str]] = {}
    for pid, gid in raw:
        held.setdefault(pid, set()).add(gid)
    assert held["p5"] == {"gA", "gT"}
    assert held["p6"] == {"gB"}
    assert counters["kept_surplus"] == 1
    assert counters["kept_unformed"] == 0
    assert_reconciled(counters, audit)


# ---------------------------------------------------------------------------
# Donor protection
# ---------------------------------------------------------------------------
@pytest.mark.criteria("4.4", "7.4", "7.5")
def test_formed_donor_at_exactly_L_is_protected():
    inst, start = scenario_donor_at_L()
    raw, counters, audit = run_repair(inst, start, MOVE_SOURCES)

    assert list(raw) == [("p1", "gD")]
    assert counters["commits"] == 0
    assert counters["moves"] == 0
    assert counters["kept_surplus"] == 0
    assert counters["attempted_surplus"] == 0
    # The free player was tentatively moved, but the target could not reach L.
    assert counters["attempted_free"] == 1
    assert counters["kept_free"] == 0
    assert len(audit.fills) == 1
    assert audit.fills[0].successful is False
    assert_reconciled(counters, audit)


@pytest.mark.criteria("4.4", "7.4", "7.5")
def test_formed_donor_at_L_plus_one_may_donate_and_stays_at_L():
    inst, start = scenario_donor_at_L_plus_one()
    raw, counters, audit = run_repair(inst, start, MOVE_SOURCES)

    held: dict[str, set[str]] = {}
    for pid, gid in raw:
        held.setdefault(gid, set()).add(pid)
    assert held["gD"] == {"p3"}
    assert held["gT"] == {"p1", "p2"}
    assert counters["commits"] == 1
    assert counters["kept_surplus"] == 1
    assert counters["kept_free"] == 1
    assert_reconciled(counters, audit)


# ---------------------------------------------------------------------------
# Rollback and audit retention
# ---------------------------------------------------------------------------
@pytest.mark.criteria("7.3", "7.6")
def test_failed_fill_rolls_back_in_reverse_and_retains_audit():
    inst, start = scenario_failed_fill()
    start_snapshot = list(start)
    raw, counters, audit = run_repair(inst, start, MOVE_SOURCES)

    assert list(raw) == start_snapshot
    assert start == start_snapshot, "start_raw must not be mutated"

    assert counters["commits"] == 0
    assert counters["moves"] == 0
    assert counters["kept_moves"] == 0
    assert counters["attempted_fills"] == 2
    assert counters["failed_fills"] == 2
    assert counters["successful_fills"] == 0
    assert counters["attempted_moves"] == 2
    assert counters["attempted_free"] == 1
    assert counters["attempted_unformed"] == 1
    assert counters["kept_free"] == 0
    assert counters["kept_unformed"] == 0

    # Rollback-protected working counters are exactly the pre-fill values.
    assert counters["working"] == {
        "commits": 0,
        "moves_kept": 0,
        "kept_free": 0,
        "kept_unformed": 0,
        "kept_surplus": 0,
    }

    assert len(audit.fills) == 2
    g_u_fill = next(f for f in audit.fills if f.target_game == "gU")
    assert g_u_fill.successful is False
    assert g_u_fill.attempted_moves == 0
    fill = next(f for f in audit.fills if f.target_game == "gT")
    assert fill.successful is False
    assert fill.target_reached_L is False
    assert fill.target_n_start == 0
    assert fill.target_n_end == 0
    assert fill.attempted_moves == 2
    assert fill.kept_moves == 0
    assert fill.committed_at_pass is None

    assert len(audit.moves) == 2
    assert [move.player_id for move in audit.moves] == ["p1", "p2"]
    for move in audit.moves:
        assert move.attempted is True
        assert move.kept is False
        assert move.rollback_reason == ROLLBACK_TARGET_DID_NOT_REACH_L
    # The unformed source was tentatively emptied, then restored.
    assert audit.moves[1].source_game == "gU"
    assert audit.moves[1].source_n_before == 1
    assert audit.moves[1].source_n_after == 0

    assert_reconciled(counters, audit)
    # The assignment is feasible and identical to the pre-fill assignment.
    result = evaluate(inst, build_graph(inst), raw)
    assert result.feasible


@pytest.mark.criteria("7.3")
def test_audit_sink_is_append_only_across_calls():
    inst, start = scenario_failed_fill()
    sink: list = []
    raw1, counters1, returned = run_repair(inst, start, MOVE_SOURCES, sink)
    assert returned is sink
    first_len = len(sink)
    assert first_len > 0
    assert {event["record_type"] for event in sink} == {"fill", "move"}

    raw2, counters2, returned_again = run_repair(
        inst, start, MOVE_SOURCES, sink
    )
    assert returned_again is sink
    assert len(sink) > first_len
    assert raw1 == raw2
    assert counters1 == counters2


@pytest.mark.criteria("7.3")
def test_source_audit_object_can_be_reused_without_erasing_failed_attempts():
    inst, start = scenario_failed_fill()
    audit = SourceAudit()
    _, counters1, returned = run_repair(inst, start, MOVE_SOURCES, audit)
    assert returned is audit
    assert len(audit.fills) == 2
    assert all(not fill.successful for fill in audit.fills)

    _, counters2, returned_again = run_repair(
        inst, start, MOVE_SOURCES, audit
    )
    assert returned_again is audit
    assert len(audit.fills) == 4
    assert all(not fill.successful for fill in audit.fills)
    assert counters1 == counters2


# ---------------------------------------------------------------------------
# Overlap, capacity, duplicates
# ---------------------------------------------------------------------------
@pytest.mark.criteria("7.4")
def test_capacity_is_never_exceeded_when_more_players_are_eligible():
    players = [make_player("p1"), make_player("p2"), make_player("p3")]
    games = [make_game("gT", start=at(0), end=at(2), lo=1, hi=1)]
    edges = [("p1", "gT"), ("p2", "gT"), ("p3", "gT")]
    inst = make_instance(players, games, edges)
    raw, counters, audit = run_repair(inst, [], MOVE_SOURCES)

    assert raw == [("p1", "gT")]
    result = evaluate(inst, build_graph(inst), raw)
    assert result.feasible
    assert result.violations["over_capacity"] == 0
    assert result.violations["duplicate"] == 0
    assert counters["moves"] == 1
    assert_reconciled(counters, audit)


@pytest.mark.criteria("7.4", "7.7")
def test_duplicate_start_pairs_do_not_propagate_to_raw_or_evaluator():
    players = [make_player("p1"), make_player("p2")]
    games = [make_game("gA", start=at(0), end=at(2), lo=2, hi=2)]
    edges = [("p1", "gA"), ("p2", "gA")]
    inst = make_instance(players, games, edges)
    start = [("p1", "gA"), ("p1", "gA")]
    raw, counters, audit = run_repair(inst, start, MOVE_SOURCES)

    assert raw == [("p1", "gA"), ("p2", "gA")]
    assert len(raw) == len(set(raw))
    result = evaluate(inst, build_graph(inst), raw)
    assert result.feasible
    assert result.violations["duplicate"] == 0
    assert counters["commits"] == 1
    assert_reconciled(counters, audit)


@pytest.mark.criteria("7.4")
def test_overlap_is_never_introduced_by_a_move():
    # gA and gT overlap. p1 holds gA only, so it cannot move to gT while
    # keeping another overlapping game; the free player p2 can still move.
    players = [make_player("p1"), make_player("p2")]
    games = [
        make_game("gT", start=at(0), end=at(2), lo=2, hi=2),
        make_game("gA", start=at(1), end=at(3), lo=1, hi=1),
    ]
    edges = [("p1", "gA"), ("p1", "gT"), ("p2", "gT")]
    inst = make_instance(players, games, edges)
    raw, counters, audit = run_repair(
        inst, [("p1", "gA")], MOVE_SOURCES
    )
    result = evaluate(inst, build_graph(inst), raw)
    assert result.feasible
    assert result.violations["overlap"] == 0
    assert_reconciled(counters, audit)


# ---------------------------------------------------------------------------
# Input immutability and determinism
# ---------------------------------------------------------------------------
@pytest.mark.criteria("7.1", "7.7")
def test_input_immutability_for_skeleton_and_match_arms():
    inst, start = scenario_all_sources()
    players_snapshot = copy.deepcopy(inst.players)
    games_snapshot = copy.deepcopy(inst.games)
    config_snapshot = copy.deepcopy(inst.config)
    start_snapshot = copy.deepcopy(start)

    run_repair(inst, start, MOVE_SOURCES)
    assert inst.players == players_snapshot
    assert inst.games == games_snapshot
    assert inst.config == config_snapshot
    assert start == start_snapshot

    for match in DIAGNOSTIC_MATCHES.values():
        match(inst.players, inst.games, inst.config)
        assert inst.players == players_snapshot
        assert inst.games == games_snapshot
        assert inst.config == config_snapshot


@pytest.mark.criteria("7.1")
def test_every_arm_is_deterministic_on_fixed_instances():
    for inst in (scenario_all_sources()[0], geometry_instance(seed=7)):
        for method_id, match in DIAGNOSTIC_MATCHES.items():
            first = match(inst.players, inst.games, inst.config)
            second = match(inst.players, inst.games, inst.config)
            assert first.raw == second.raw, method_id
            assert (
                first.solver_info["counters"]
                == second.solver_info["counters"]
            ), method_id
            assert first.solver_info["source_fills"] == second.solver_info[
                "source_fills"
            ], method_id


# ---------------------------------------------------------------------------
# All pair masks and counter reconciliation
# ---------------------------------------------------------------------------
@pytest.mark.criteria("4.2", "4.5", "7.6")
def test_every_pair_and_single_mask_uses_only_enabled_sources():
    inst, _ = scenario_all_sources()
    for method_id, match in DIAGNOSTIC_MATCHES.items():
        if not method_id.startswith("S9-Diag-Add-"):
            continue
        result = match(inst.players, inst.games, inst.config)
        counters = result.solver_info["counters"]
        mask = set(result.solver_info["source_mask"])
        assert mask == set(s9_diagnostics.ADDITIVE_ARMS[method_id])
        for source in MOVE_SOURCES:
            if source not in mask:
                assert counters[f"attempted_{source}"] == 0, method_id
                assert counters[f"kept_{source}"] == 0, method_id
        assert_reconciled(counters, result.solver_info["source_audit"])


@pytest.mark.criteria("4.5", "7.6")
def test_fill_rows_game_summary_and_successful_targets_reconcile():
    for inst in (scenario_all_sources()[0], geometry_instance(seed=3)):
        for method_id, match in DIAGNOSTIC_MATCHES.items():
            result = match(inst.players, inst.games, inst.config)
            counters = result.solver_info["counters"]
            audit = result.solver_info["source_audit"]
            assert reconciliation_errors(counters, audit) == [], method_id

            fills = fill_rows(audit)
            summary = game_summary_rows(counters)
            assert len(fills) == counters["attempted_fills"]
            assert len(summary) == len(inst.games)
            for fill in fills:
                if fill["successful"]:
                    assert fill["target_reached_L"] is True
                else:
                    assert fill["target_reached_L"] is False
                    assert fill["kept_moves"] == 0

            # Every debug move belongs to a fill and is marked attempted.
            for move in move_rows(audit):
                assert move["attempted"] is True


@pytest.mark.criteria("4.5")
def test_fill_level_and_compact_game_counters_are_emitted():
    inst, _ = scenario_all_sources()
    result = s9_diagnostics.match_add_all(
        inst.players, inst.games, inst.config
    )
    info = result.solver_info
    assert info["source_fills"], "fill-level counters must be emitted"
    assert info["source_game_summary"], "per-game counters must be emitted"
    assert {row["target_game"] for row in info["source_game_summary"]} == {
        "gT",
        "gU",
        "gS",
    }
    for row in info["source_game_summary"]:
        assert row["attempted_fills"] == (
            row["successful_fills"] + row["failed_fills"]
        )
        assert row["attempted_moves"] == (
            row["attempted_free"]
            + row["attempted_unformed"]
            + row["attempted_surplus"]
        )
        assert row["kept_moves"] == (
            row["kept_free"] + row["kept_unformed"] + row["kept_surplus"]
        )


# ---------------------------------------------------------------------------
# Direct returns and the subtractive all-sources identity
# ---------------------------------------------------------------------------
@pytest.mark.criteria("4.2", "4.3", "13.2")
def test_additive_none_direct_return_matches_proposed_core():
    for inst in (scenario_all_sources()[0], geometry_instance(seed=11)):
        public = public_instance(inst)
        graph = build_graph(public)
        expected = proposed_static._core(public, graph)[0]
        result = s9_diagnostics.match_add_none(
            public.players, public.games, public.config
        )
        assert list(result.raw) == list(expected)
        assert result.solver_info["reference_core_direct_return"] is True
        assert result.solver_info["reference_core"] == "proposed_static._core"
        assert result.solver_info["source_mask"] == ()
        assert result.solver_info["commits"] == 0
        assert result.solver_info["moves"] == 0


@pytest.mark.criteria("4.3", "13.2")
def test_subtractive_none_direct_return_matches_greedy_core():
    for inst in (scenario_all_sources()[0], geometry_instance(seed=12)):
        public = public_instance(inst)
        graph = build_graph(public)
        expected = b3_flow.core(public, graph)[0]
        result = s9_diagnostics.match_sub_none(
            public.players, public.games, public.config
        )
        assert list(result.raw) == list(expected)
        assert result.solver_info["reference_core_direct_return"] is True
        assert result.solver_info["reference_core"] == "b3_flow.core"
        assert result.solver_info["source_mask"] == ()
        assert result.solver_info["commits"] == 0
        assert result.solver_info["moves"] == 0


@pytest.mark.criteria("4.3", "7.1", "13.2")
def test_subtractive_all_reproduces_b3_repair_ordered_raw_and_counters():
    for inst in (
        scenario_all_sources()[0],
        scenario_failed_fill()[0],
        geometry_instance(seed=13),
        geometry_instance(seed=14),
    ):
        public = public_instance(inst)
        graph = build_graph(public)
        expected_raw, _, expected_info = b3_repair.core(public, graph)
        result = s9_diagnostics.match_sub_all(
            public.players, public.games, public.config
        )
        assert list(result.raw) == list(expected_raw)
        assert v3_equivalent_counters(result.solver_info["counters"]) == {
            "commits": expected_info["commits"],
            "moves": expected_info["moves"],
        }
        assert result.solver_info["reference_core_direct_return"] is False
        assert result.solver_info["reference_core"] is None


# ---------------------------------------------------------------------------
# Property tests: >=100 generated examples each (R13.4)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("4.9", "7.1", "7.4", "7.6", "13.4")
@settings(max_examples=100, deadline=None)
@given(inst=s9_instances())
def test_property_all_arms_feasible_deterministic_and_reconciled(inst):
    graph = build_graph(inst)
    player_index = {pid: i for i, pid in enumerate(graph.player_ids)}
    for method_id, match in DIAGNOSTIC_MATCHES.items():
        first = match(inst.players, inst.games, inst.config)
        second = match(inst.players, inst.games, inst.config)

        assert first.raw == second.raw, method_id
        assert (
            first.solver_info["counters"]
            == second.solver_info["counters"]
        ), method_id
        assert first.evaluation.feasible, (
            method_id,
            first.evaluation.violations,
        )
        assert sum(first.evaluation.violations.values()) == 0

        counters = first.solver_info["counters"]
        audit = first.solver_info["source_audit"]
        assert reconciliation_errors(counters, audit) == [], method_id

        mask = set(first.solver_info["source_mask"])
        for source in MOVE_SOURCES:
            if source not in mask:
                assert counters[f"attempted_{source}"] == 0, method_id
                assert counters[f"kept_{source}"] == 0, method_id

        if not first.solver_info["reference_core_direct_return"]:
            assert list(first.raw) == sorted(
                first.raw,
                key=lambda pair: (player_index[pair[0]], pair[1]),
            ), method_id
            assert len(first.raw) == len(set(first.raw)), method_id


@pytest.mark.criteria("4.2", "4.3", "7.1", "13.2", "13.4")
@settings(max_examples=100, deadline=None)
@given(inst=s9_instances())
def test_property_required_identities_hold_on_generated_instances(inst):
    public = public_instance(inst)
    graph = build_graph(public)

    add_none = s9_diagnostics.match_add_none(
        public.players, public.games, public.config
    )
    assert list(add_none.raw) == list(proposed_static._core(public, graph)[0])

    sub_none = s9_diagnostics.match_sub_none(
        public.players, public.games, public.config
    )
    assert list(sub_none.raw) == list(b3_flow.core(public, graph)[0])

    expected_raw, _, expected_info = b3_repair.core(public, graph)
    sub_all = s9_diagnostics.match_sub_all(
        public.players, public.games, public.config
    )
    assert list(sub_all.raw) == list(expected_raw)
    assert v3_equivalent_counters(sub_all.solver_info["counters"]) == {
        "commits": expected_info["commits"],
        "moves": expected_info["moves"],
    }


@pytest.mark.criteria("7.7", "13.4")
@settings(max_examples=100, deadline=None)
@given(inst=s9_instances())
def test_property_match_inputs_are_immutable(inst):
    players_snapshot = copy.deepcopy(inst.players)
    games_snapshot = copy.deepcopy(inst.games)
    config_snapshot = copy.deepcopy(inst.config)
    for match in DIAGNOSTIC_MATCHES.values():
        match(inst.players, inst.games, inst.config)
    assert inst.players == players_snapshot
    assert inst.games == games_snapshot
    assert inst.config == config_snapshot


# ---------------------------------------------------------------------------
# Cross-process determinism (R7.2)
# ---------------------------------------------------------------------------
def _cross_process_fingerprint_script() -> str:
    return r"""
import json
from datetime import datetime, timedelta, timezone
from engine.eligibility import build_graph
from engine.methods import s9_diagnostics
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc
BASE = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
def at(h):
    return BASE + timedelta(hours=h)

cfg = Config(radius_mi=100.0, tau=0.5, alpha=0.5, beta=0.0, gamma=0.0, seed=0)
players = tuple(
    Player(
        id=f"p{i}",
        lat=((i * 7) % 11 - 5) * 0.001,
        lon=((i * 3) % 9 - 4) * 0.001,
        avail_start=at(0),
        avail_end=at(10),
    )
    for i in range(1, 13)
)
games = (
    Game(id="gA", lat=0.0, lon=0.0, start=at(0), end=at(2), min_players=3, max_players=4),
    Game(id="gB", lat=0.002, lon=0.001, start=at(1), end=at(3), min_players=2, max_players=3),
    Game(id="gC", lat=-0.001, lon=0.002, start=at(3), end=at(5), min_players=2, max_players=3),
)
inst = Instance(players=players, games=games, config=cfg)
out = {"player_order": list(build_graph(inst).player_ids), "arms": {}}
for method_id, match in s9_diagnostics.DIAGNOSTIC_MATCHES.items():
    result = match(inst.players, inst.games, inst.config)
    out["arms"][method_id] = {
        "raw": list(result.raw),
        "counters": result.solver_info["counters"],
        "fills": result.solver_info["source_fills"],
        "games": result.solver_info["source_game_summary"],
    }
print(json.dumps(out, sort_keys=True))
"""


@pytest.mark.criteria("7.2", "13.3")
def test_cross_process_determinism_under_hash_seeds_1_2_3():
    script = _cross_process_fingerprint_script()
    outputs = []
    for hash_seed in ("1", "2", "3"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        outputs.append(completed.stdout)
    assert outputs[0] == outputs[1] == outputs[2]
    payload = json.loads(outputs[0])
    assert set(payload["arms"]) == set(DIAGNOSTIC_MATCHES)
    player_order = payload["player_order"]
    player_index = {pid: i for i, pid in enumerate(player_order)}
    for method_id, body in payload["arms"].items():
        raw = [tuple(pair) for pair in body["raw"]]
        if method_id in ("S9-Diag-Add-none", "S9-Diag-Sub-none"):
            continue
        assert raw == sorted(
            raw, key=lambda pair: (player_index[pair[0]], pair[1])
        ), method_id
        assert len(raw) == len(set(raw)), method_id

# ---------------------------------------------------------------------------
# Task 17: frozen_game_ids / unavailable_player_ids extension
# ---------------------------------------------------------------------------
@pytest.mark.criteria("7.1", "13.4")
def test_repair_from_assignment_defaults_backward_compatible():
    from tests.s9.capture_v3_golden_fixtures import _fixed_instances

    for spec in _fixed_instances():
        inst = spec.build()
        graph = build_graph(inst)
        start = proposed_static.match(inst.players, inst.games, inst.config).raw
        for mask in (
            (),
            (SOURCE_FREE,),
            (SOURCE_UNFORMED, SOURCE_SURPLUS),
            MOVE_SOURCES,
        ):
            default = repair_from_assignment(inst, graph, start, mask)
            explicit = repair_from_assignment(
                inst,
                graph,
                start,
                mask,
                None,
                frozen_game_ids=frozenset(),
                unavailable_player_ids=frozenset(),
            )
            as_sets = repair_from_assignment(
                inst, graph, start, mask, None, set(), set()
            )
            assert default[0] == explicit[0] == as_sets[0]  # ordered raw tuples
            assert default[1] == explicit[1] == as_sets[1]  # counters
    # The all-source subtractive arm still reproduces B3-repair byte for byte.
    spec = _fixed_instances()[1]
    inst = spec.build()
    graph = build_graph(inst)
    greedy = b3_flow.core(inst, graph)[0]
    raw, counters, _ = repair_from_assignment(
        inst, graph, greedy, MOVE_SOURCES, None, frozenset(), frozenset()
    )
    assert tuple(raw) == tuple(b3_repair.core(inst, graph)[0])


def _frozen_fixture():
    # A (L2) holds one player; F is frozen (kicked off) and unformed.
    games = [
        make_game("A", start=at(4), end=at(5), lo=2, hi=3),
        make_game("F", start=at(1), end=at(2), lo=2, hi=3),
    ]
    players = [make_player(p) for p in ("p1", "p2", "p3")]
    edges = [("p1", "A"), ("p2", "A"), ("p2", "F"), ("p3", "F"), ("p3", "A")]
    return make_instance(players, games, edges), {("p1", "A"), ("p2", "F")}


@pytest.mark.criteria("7.1", "11.17")
def test_frozen_games_are_never_targets_sources_or_donors():
    inst, start = _frozen_fixture()
    graph = build_graph(inst)
    # Without the extension, p2 is a source (leaves unformed F) for target A.
    raw, _, _ = repair_from_assignment(inst, graph, start, MOVE_SOURCES)
    assert ("p2", "A") in raw and ("p2", "F") not in raw
    # With F frozen it stays in state but is neither target nor source.
    raw, counters, _ = repair_from_assignment(
        inst, graph, start, MOVE_SOURCES, None, frozenset({"F"}), frozenset()
    )
    assert ("p2", "F") in raw and ("p2", "A") not in raw
    assert counters["games"]["F"]["attempted_fills"] == 0
    # p3 is free and eligible to the frozen game F, but F is not a target.
    assert ("p3", "F") not in raw


@pytest.mark.criteria("7.1", "11.22")
def test_unavailable_players_are_neither_added_nor_moved():
    inst, start = _frozen_fixture()
    graph = build_graph(inst)
    raw, _, _ = repair_from_assignment(
        inst, graph, start, MOVE_SOURCES, None, frozenset(), frozenset({"p2", "p3"})
    )
    assert set(raw) == set(start)  # no candidate left for A, nothing moved
    raw, _, _ = repair_from_assignment(
        inst, graph, start, MOVE_SOURCES, None, frozenset(), frozenset({"p3"})
    )
    assert ("p2", "A") in raw  # p2 (available) may still be moved
