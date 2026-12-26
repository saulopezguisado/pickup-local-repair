"""Tests for the twelve S9 diagnostic arms (task 4, R4/R7/R13).

The registry exposes seven additive and five subtractive arms. The three
required identities are checked on ordered raw tuples and, for subtractive
all-sources, v3-equivalent ``commits``/``moves`` only. S9 labels, masks, and
audit fields never participate in an identity decision.
"""

from __future__ import annotations

import copy

import pytest

from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.methods import b3_flow, b3_repair, proposed_static, s9_diagnostics
from engine.methods.registry import S9_METHOD_IDS, get_method
from engine.methods.s9_diagnostics import (
    ADDITIVE_ARMS,
    DIAGNOSTIC_CORES,
    DIAGNOSTIC_MATCHES,
    DIAGNOSTIC_METHOD_IDS,
    SUBTRACTIVE_ARMS,
)
from engine.methods.s9_sources import (
    MOVE_SOURCES,
    SOURCE_FREE,
    SOURCE_SURPLUS,
    SOURCE_UNFORMED,
    reconciliation_errors,
    source_mask_tuple,
    v3_equivalent_counters,
)
from tests.s9.test_sources import (
    geometry_instance,
    make_game,
    make_instance,
    make_player,
    public_instance,
    run_repair,
    scenario_all_sources,
    scenario_failed_fill,
    at,
)


EXPECTED_ADDITIVE_IDS = (
    "S9-Diag-Add-none",
    "S9-Diag-Add-free",
    "S9-Diag-Add-unformed",
    "S9-Diag-Add-surplus",
    "S9-Diag-Add-free_surplus",
    "S9-Diag-Add-unformed_surplus",
    "S9-Diag-Add-all",
)

EXPECTED_SUBTRACTIVE_IDS = (
    "S9-Diag-Sub-all",
    "S9-Diag-Sub-no_free",
    "S9-Diag-Sub-no_unformed",
    "S9-Diag-Sub-no_surplus",
    "S9-Diag-Sub-none",
)


# ---------------------------------------------------------------------------
# Registry surface
# ---------------------------------------------------------------------------
@pytest.mark.criteria("4.1", "4.2", "4.3", "13.2")
def test_registry_exposes_exactly_twelve_diagnostic_arms():
    assert DIAGNOSTIC_METHOD_IDS == EXPECTED_ADDITIVE_IDS + EXPECTED_SUBTRACTIVE_IDS
    assert tuple(ADDITIVE_ARMS) == EXPECTED_ADDITIVE_IDS
    assert tuple(SUBTRACTIVE_ARMS) == EXPECTED_SUBTRACTIVE_IDS
    assert tuple(DIAGNOSTIC_MATCHES) == DIAGNOSTIC_METHOD_IDS
    assert tuple(DIAGNOSTIC_CORES) == DIAGNOSTIC_METHOD_IDS
    assert S9_METHOD_IDS[:12] == DIAGNOSTIC_METHOD_IDS
    for method_id in DIAGNOSTIC_METHOD_IDS:
        assert get_method(method_id) is DIAGNOSTIC_MATCHES[method_id]


@pytest.mark.criteria("4.2", "4.3")
def test_arm_masks_are_the_pre_registered_sets():
    assert ADDITIVE_ARMS["S9-Diag-Add-none"] == frozenset()
    assert ADDITIVE_ARMS["S9-Diag-Add-free"] == frozenset({SOURCE_FREE})
    assert ADDITIVE_ARMS["S9-Diag-Add-unformed"] == frozenset(
        {SOURCE_UNFORMED}
    )
    assert ADDITIVE_ARMS["S9-Diag-Add-surplus"] == frozenset({SOURCE_SURPLUS})
    assert ADDITIVE_ARMS["S9-Diag-Add-free_surplus"] == frozenset(
        {SOURCE_FREE, SOURCE_SURPLUS}
    )
    assert ADDITIVE_ARMS["S9-Diag-Add-unformed_surplus"] == frozenset(
        {SOURCE_UNFORMED, SOURCE_SURPLUS}
    )
    assert ADDITIVE_ARMS["S9-Diag-Add-all"] == frozenset(MOVE_SOURCES)

    assert SUBTRACTIVE_ARMS["S9-Diag-Sub-all"] == frozenset(MOVE_SOURCES)
    assert SUBTRACTIVE_ARMS["S9-Diag-Sub-no_free"] == frozenset(
        {SOURCE_UNFORMED, SOURCE_SURPLUS}
    )
    assert SUBTRACTIVE_ARMS["S9-Diag-Sub-no_unformed"] == frozenset(
        {SOURCE_FREE, SOURCE_SURPLUS}
    )
    assert SUBTRACTIVE_ARMS["S9-Diag-Sub-no_surplus"] == frozenset(
        {SOURCE_FREE, SOURCE_UNFORMED}
    )
    assert SUBTRACTIVE_ARMS["S9-Diag-Sub-none"] == frozenset()


# ---------------------------------------------------------------------------
# Direct returns and identity checks
# ---------------------------------------------------------------------------
@pytest.mark.criteria("4.2", "13.2")
def test_additive_none_is_direct_proposed_core_return():
    inst = public_instance(geometry_instance(seed=21))
    graph = build_graph(inst)
    expected_raw, _, _ = proposed_static._core(inst, graph)

    result = s9_diagnostics.match_add_none(
        inst.players, inst.games, inst.config
    )
    assert list(result.raw) == list(expected_raw)
    assert result.solver_info["reference_core_direct_return"] is True
    assert result.solver_info["reference_core"] == "proposed_static._core"
    assert result.solver_info["source_mask"] == ()
    assert result.solver_info["commits"] == 0
    assert result.solver_info["moves"] == 0


@pytest.mark.criteria("4.3", "13.2")
def test_subtractive_none_is_direct_greedy_core_return():
    inst = public_instance(geometry_instance(seed=22))
    graph = build_graph(inst)
    expected_raw, _, _ = b3_flow.core(inst, graph)

    result = s9_diagnostics.match_sub_none(
        inst.players, inst.games, inst.config
    )
    assert list(result.raw) == list(expected_raw)
    assert result.solver_info["reference_core_direct_return"] is True
    assert result.solver_info["reference_core"] == "b3_flow.core"
    assert result.solver_info["source_mask"] == ()
    assert result.solver_info["commits"] == 0
    assert result.solver_info["moves"] == 0


@pytest.mark.criteria("4.3", "7.1", "13.2")
def test_subtractive_all_runs_skeleton_and_matches_b3_repair_exactly():
    for inst in (
        scenario_all_sources()[0],
        scenario_failed_fill()[0],
        geometry_instance(seed=23),
        geometry_instance(seed=24),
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
        # Identity excludes S9-only fields.
        assert result.solver_info["reference_core_direct_return"] is False
        assert result.solver_info["reference_core"] is None
        assert result.solver_info["source_mask"] == source_mask_tuple(
            MOVE_SOURCES
        )
        assert result.solver_info["method"] == "S9-Diag-Sub-all"


@pytest.mark.criteria("4.2", "4.3")
def test_non_direct_arms_emit_player_then_game_ordered_raw():
    inst = geometry_instance(seed=25)
    graph = build_graph(inst)
    player_index = {pid: i for i, pid in enumerate(graph.player_ids)}
    direct = {"S9-Diag-Add-none", "S9-Diag-Sub-none"}
    for method_id, match in DIAGNOSTIC_MATCHES.items():
        result = match(inst.players, inst.games, inst.config)
        if method_id in direct:
            continue
        assert list(result.raw) == sorted(
            result.raw,
            key=lambda pair: (player_index[pair[0]], pair[1]),
        ), method_id
        assert len(result.raw) == len(set(result.raw)), method_id


# ---------------------------------------------------------------------------
# Masks and source usage
# ---------------------------------------------------------------------------
@pytest.mark.criteria("4.2", "4.4", "4.10")
def test_additive_arms_only_attempt_enabled_sources():
    inst, _ = scenario_all_sources()
    for method_id, match in DIAGNOSTIC_MATCHES.items():
        if method_id not in ADDITIVE_ARMS:
            continue
        result = match(inst.players, inst.games, inst.config)
        counters = result.solver_info["counters"]
        mask = set(ADDITIVE_ARMS[method_id])
        assert set(result.solver_info["source_mask"]) == mask
        for source in MOVE_SOURCES:
            if source not in mask:
                assert counters[f"attempted_{source}"] == 0, method_id
                assert counters[f"kept_{source}"] == 0, method_id
        assert reconciliation_errors(
            counters, result.solver_info["source_audit"]
        ) == []

    # The targeted instance makes each single source observable in the audit.
    _, start = scenario_all_sources()
    for method_id, mask in ADDITIVE_ARMS.items():
        if method_id == "S9-Diag-Add-none":
            continue
        _, counters, audit = run_repair(inst, start, mask)
        for source in MOVE_SOURCES:
            if source in mask:
                assert counters[f"attempted_{source}"] > 0, method_id
            else:
                assert counters[f"attempted_{source}"] == 0, method_id
        assert reconciliation_errors(counters, audit) == []

    free = run_repair(inst, start, ADDITIVE_ARMS["S9-Diag-Add-free"])[1]
    assert free["attempted_free"] > 0
    unformed = run_repair(
        inst, start, ADDITIVE_ARMS["S9-Diag-Add-unformed"]
    )[1]
    assert unformed["attempted_unformed"] > 0
    surplus = run_repair(
        inst, start, ADDITIVE_ARMS["S9-Diag-Add-surplus"]
    )[1]
    assert surplus["attempted_surplus"] > 0

    free_surplus = run_repair(
        inst, start, ADDITIVE_ARMS["S9-Diag-Add-free_surplus"]
    )[1]
    assert free_surplus["attempted_free"] > 0
    assert free_surplus["attempted_surplus"] > 0
    assert free_surplus["attempted_unformed"] == 0

    unformed_surplus = run_repair(
        inst, start, ADDITIVE_ARMS["S9-Diag-Add-unformed_surplus"]
    )[1]
    assert unformed_surplus["attempted_unformed"] > 0
    assert unformed_surplus["attempted_surplus"] > 0
    assert unformed_surplus["attempted_free"] == 0


@pytest.mark.criteria("4.3", "4.4", "4.10")
def test_subtractive_leave_one_out_arms_never_use_removed_source():
    inst = geometry_instance(seed=26)
    for method_id, match in DIAGNOSTIC_MATCHES.items():
        if method_id not in SUBTRACTIVE_ARMS:
            continue
        result = match(inst.players, inst.games, inst.config)
        counters = result.solver_info["counters"]
        mask = set(SUBTRACTIVE_ARMS[method_id])
        assert set(result.solver_info["source_mask"]) == mask
        for source in MOVE_SOURCES:
            if source not in mask:
                assert counters[f"attempted_{source}"] == 0, method_id
                assert counters[f"kept_{source}"] == 0, method_id
        assert reconciliation_errors(
            counters, result.solver_info["source_audit"]
        ) == []


# ---------------------------------------------------------------------------
# Rollback through a public arm
# ---------------------------------------------------------------------------
@pytest.mark.criteria("7.3", "7.6")
def test_additive_free_failed_fill_keeps_audit_but_no_assignment():
    inst, start = scenario_all_sources()
    raw, counters, audit = run_repair(inst, start, {SOURCE_FREE})

    # gU is attempted with no eligible free player; gT gets only free p4 and
    # cannot reach L=3. Both attempts fail and roll back.
    assert counters["attempted_fills"] == 2
    assert counters["failed_fills"] == 2
    assert counters["successful_fills"] == 0
    assert counters["attempted_free"] == 1
    assert counters["kept_free"] == 0
    assert counters["commits"] == 0
    assert counters["moves"] == 0

    target_fill = next(f for f in audit.fills if f.target_game == "gT")
    assert target_fill.successful is False
    assert target_fill.target_reached_L is False
    assert target_fill.attempted_moves == 1
    assert target_fill.kept_moves == 0
    assert target_fill.attempted_free == 1
    assert len(audit.moves) == 1
    assert audit.moves[0].player_id == "p4"
    assert audit.moves[0].kept is False
    assert audit.moves[0].rollback_reason == "target_did_not_reach_L"
    assert reconciliation_errors(counters, audit) == []
    assert list(raw) == sorted(start, key=lambda pair: (pair[0], pair[1]))


@pytest.mark.criteria("7.3", "7.4")
def test_subtractive_all_failed_fill_matches_b3_repair_state():
    inst = public_instance(scenario_failed_fill()[0])
    graph = build_graph(inst)
    expected_raw, _, expected_info = b3_repair.core(inst, graph)

    result = s9_diagnostics.match_sub_all(
        inst.players, inst.games, inst.config
    )
    assert list(result.raw) == list(expected_raw)
    assert v3_equivalent_counters(result.solver_info["counters"]) == {
        "commits": expected_info["commits"],
        "moves": expected_info["moves"],
    }
    assert result.evaluation.feasible


# ---------------------------------------------------------------------------
# Input immutability and determinism of public match callables
# ---------------------------------------------------------------------------
@pytest.mark.criteria("7.1", "7.7")
def test_public_arms_leave_inputs_unchanged_and_are_deterministic():
    for inst in (scenario_all_sources()[0], geometry_instance(seed=27)):
        players_snapshot = copy.deepcopy(inst.players)
        games_snapshot = copy.deepcopy(inst.games)
        config_snapshot = copy.deepcopy(inst.config)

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

        assert inst.players == players_snapshot
        assert inst.games == games_snapshot
        assert inst.config == config_snapshot


@pytest.mark.criteria("4.9", "7.4")
def test_all_arms_are_evaluator_feasible_on_fixed_instances():
    for inst in (
        scenario_all_sources()[0],
        scenario_failed_fill()[0],
        geometry_instance(seed=28),
    ):
        for method_id, match in DIAGNOSTIC_MATCHES.items():
            result = match(inst.players, inst.games, inst.config)
            assert result.evaluation.feasible, (
                method_id,
                result.evaluation.violations,
            )
            assert sum(result.evaluation.violations.values()) == 0


# ---------------------------------------------------------------------------
# Direct skeleton call with a custom start (audit/mask edge cases)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("4.4", "7.3")
def test_direct_skeleton_call_with_custom_start_and_mask():
    players = [make_player("p1"), make_player("p2"), make_player("p3")]
    games = [
        make_game("gT", start=at(0), end=at(2), lo=2, hi=2),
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
    ]
    inst = make_instance(players, games, edges)
    start = [("p1", "gS"), ("p2", "gS"), ("p3", "gU")]

    # Only free is enabled, but no free player is eligible: no moves at all.
    raw, counters, audit = run_repair(inst, start, {SOURCE_FREE})
    assert counters["attempted_moves"] == 0
    assert counters["commits"] == 0
    assert list(raw) == sorted(start, key=lambda pair: (pair[0], pair[1]))
    assert reconciliation_errors(counters, audit) == []

    # Only surplus is enabled: p1 donates, p2 is then protected at L.
    raw, counters, audit = run_repair(inst, start, {SOURCE_SURPLUS})
    assert counters["attempted_surplus"] == 1
    assert counters["kept_surplus"] == 0  # target needs 2, so the fill fails
    assert counters["attempted_free"] == 0
    assert counters["attempted_unformed"] == 0
    assert reconciliation_errors(counters, audit) == []
    # Rollback restored the donor pair.
    assert ("p1", "gS") in raw
    assert ("p2", "gS") in raw