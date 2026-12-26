"""S9 V4_Local_Search candidate, component variants, fallback, and R5 gate.

Task 11 coverage (R5.3-R5.10, R6, R7, R12.2, R13.2/R13.4):

* common match contract and Evaluator-scored better start with the
  deterministic B3-repair tie-break;
* per-seed no-regression and feasibility at 100+ generated examples;
* B5 dominance on 20+ exact small instances;
* strict Evaluator acceptance and termination without a pass cap;
* rollback, donor protection, and input immutability;
* component isolation and the ``not_applicable`` semantics;
* candidate-gate per-size/study fields, method-only failures/timeouts, fixed
  ``S9-Diag-Add-all`` novelty reference, all-zero stop, and fallback
  ``gate_applicable=false``/R5.3 ``not_applicable`` semantics;
* timeout-as-ordinary-failure accounting.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.methods import b3_repair, s9_b3_repair_fallback, s9_v4_local_search as ls
from engine.methods.registry import S9_METHOD_IDS, get_method
from engine.methods.s9_sources import (
    MOVE_SOURCES,
    SOURCE_FREE,
    SOURCE_SURPLUS,
    SOURCE_UNFORMED,
)
from evaluation.s9.config import S9_CONFIG_DIR, load_s9_config
from evaluation.s9.runner import (
    ADDITIVE_NOVELTY_REFERENCE,
    FailureLog,
    build_candidate_gate,
    candidate_gate_summary,
)
from evaluation.s9.schemas import (
    S9_CANDIDATE_GATE_COLUMNS,
    S9_COMPONENT_ABLATION_COLUMNS,
)
from evaluation.s9.diagnostics_report import (
    AllZeroResult,
    build_component_ablation,
    evaluate_all_zero,
)
from evaluation.stats import StatsConfig
from tests.s9.test_sources import (
    at,
    geometry_instance,
    make_game,
    make_instance,
    make_player,
    public_instance,
    s9_instances,
    scenario_all_sources,
    scenario_donor_at_L,
    scenario_failed_fill,
)

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Fixed scenarios used by several tests
# ---------------------------------------------------------------------------
def scenario_quality_backfill():
    """B3-repair leaves a free player who can be added to a formed game."""
    players = [make_player(f"p{i}") for i in range(1, 6)]
    games = [
        make_game("gT", start=at(0), end=at(2), lo=3, hi=3),
        make_game("gU", start=at(0), end=at(2), lo=2, hi=2),
        make_game("gS", start=at(0), end=at(2), lo=1, hi=2),
        make_game("gU2", start=at(3), end=at(5), lo=1, hi=1),
    ]
    edges = [
        ("p1", "gS"),
        ("p2", "gS"),
        ("p3", "gU"),
        ("p1", "gT"),
        ("p2", "gT"),
        ("p3", "gT"),
        ("p4", "gT"),
        ("p2", "gU2"),
        ("p5", "gS"),
    ]
    return make_instance(players, games, edges)


def scenario_donor_macro_only():
    """Only backfill-first donation can form gT from the B3-repair start."""
    players = [make_player("p1"), make_player("q")]
    games = [
        make_game("gD", start=at(0), end=at(2), lo=1, hi=2),
        make_game("gT", start=at(1), end=at(3), lo=1, hi=1),
        make_game("gA_X", start=at(0), end=at(2), lo=2, hi=2),
    ]
    edges = [("p1", "gD"), ("p1", "gT"), ("q", "gD"), ("q", "gA_X")]
    return make_instance(players, games, edges)


def _run(inst, spec=ls.TEST_SEARCH_SPEC):
    graph = build_graph(inst)
    return ls.run_search(inst, graph, spec)


def _key(inst, raw):
    return tuple(evaluate(inst, build_graph(inst), raw).static_obj)


# ---------------------------------------------------------------------------
# Registry, fallback identity, and production refusal
# ---------------------------------------------------------------------------
@pytest.mark.criteria("6.1", "13.2")
def test_registry_targets_and_fallback_are_structural_aliases():
    assert get_method("S9-V4-LS") is ls.match
    for suffix in (
        "no_compound",
        "no_donor_macro",
        "no_unformed_rebuild",
        "no_quality",
        "no_surplus",
    ):
        method_id = f"S9-V4-LS-{suffix}"
        assert method_id in S9_METHOD_IDS
        assert get_method(method_id) is getattr(ls, f"match_{suffix}")

    assert s9_b3_repair_fallback.match is b3_repair.match
    assert s9_b3_repair_fallback.core is b3_repair.core
    assert get_method("S9-B3-repair") is b3_repair.match


@pytest.mark.criteria("5.1", "6.1")
def test_production_candidate_uses_r4_selected_search_spec():
    spec = ls.PRODUCTION_SEARCH_SPEC
    assert spec.source_mask == frozenset({SOURCE_FREE})
    assert spec.donor_macro_sources == frozenset()
    assert spec.enable_donor_supported_fill is False
    assert spec.enable_direct_source_fill is True
    assert spec.enable_unformed_rebuild is True
    assert spec.enable_quality_exchange is True
    assert spec.is_configured
    provenance = ls.PRODUCTION_SEARCH_SPEC_PROVENANCE
    assert provenance["source_mask"] == ["free"]
    assert provenance["donor_macro_sources"] == []
    assert provenance["donor_macro_switches"] == {
        "free": False,
        "unformed": False,
    }

    inst = public_instance(geometry_instance(seed=1))
    result = ls.match(inst.players, inst.games, inst.config)
    assert result.solver_info["source_mask"] == ("free",)
    assert result.solver_info["search_stop_reason"] == (
        ls.SEARCH_STOP_REASON_COMPLETED
    )


@pytest.mark.criteria("5.1", "6.1")
def test_unconfigured_search_spec_still_refuses_to_run():
    assert ls.UNCONFIGURED_SEARCH_SPEC.source_mask is None
    assert ls.UNCONFIGURED_SEARCH_SPEC.donor_macro_sources is None
    assert not ls.UNCONFIGURED_SEARCH_SPEC.is_configured
    inst = public_instance(geometry_instance(seed=1))
    graph = build_graph(inst)
    with pytest.raises(ls.SearchSpecNotConfiguredError, match="R4"):
        ls.run_search(inst, graph, ls.UNCONFIGURED_SEARCH_SPEC)
    unconfigured_match = ls.match_with_spec(ls.UNCONFIGURED_SEARCH_SPEC)
    with pytest.raises(ls.SearchSpecNotConfiguredError, match="R4"):
        unconfigured_match(inst.players, inst.games, inst.config)


@pytest.mark.criteria("6.1", "12.2")
def test_search_spec_is_immutable_and_component_effects_are_exact():
    spec = ls.TEST_SEARCH_SPEC
    assert spec.is_configured
    assert spec.source_mask == frozenset(MOVE_SOURCES)
    assert spec.donor_macro_sources == frozenset(
        {SOURCE_FREE, SOURCE_UNFORMED}
    )

    compound = ls.apply_component_variant(spec, "no_compound")
    assert compound.enable_donor_supported_fill is False
    assert compound.enable_unformed_rebuild is False
    assert compound.enable_quality_exchange is True

    no_macro = ls.apply_component_variant(spec, "no_donor_macro")
    assert no_macro.enable_donor_supported_fill is False
    assert no_macro.enable_unformed_rebuild is True

    no_rebuild = ls.apply_component_variant(spec, "no_unformed_rebuild")
    assert no_rebuild.enable_unformed_rebuild is False
    assert no_rebuild.enable_donor_supported_fill is True

    no_quality = ls.apply_component_variant(spec, "no_quality")
    assert no_quality.enable_quality_exchange is False

    no_surplus = ls.apply_component_variant(spec, "no_surplus")
    assert SOURCE_SURPLUS not in no_surplus.source_mask
    assert no_surplus.enable_donor_supported_fill is False
    status = ls.component_status(no_surplus)
    assert status["surplus_source"] == "not_applicable"
    assert status["donor_supported_fill"] == "not_applicable"
    assert status["direct_source_fill"] == "applicable"
    assert ls.component_status(ls.UNCONFIGURED_SEARCH_SPEC)[
        "direct_source_fill"
    ] == "not_applicable"

    # A donor-macro source is usable only when it is also in the final source
    # mask, matching the pair-arm synergy selection rule.
    macro_not_in_mask = ls.SearchSpec(
        source_mask=frozenset({SOURCE_SURPLUS}),
        donor_macro_sources=frozenset({SOURCE_FREE, SOURCE_UNFORMED}),
    )
    assert macro_not_in_mask.is_configured
    assert ls.component_status(macro_not_in_mask)[
        "donor_supported_fill"
    ] == "not_applicable"


# ---------------------------------------------------------------------------
# Better start, no-regression, determinism, feasibility (100+ examples)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("6.3", "7.1")
def test_better_start_uses_evaluator_and_b3_repair_tie_break():
    inst = public_instance(scenario_all_sources()[0])
    graph = build_graph(inst)
    refs = ls.evaluate_references(inst, graph)
    assert refs["B3-repair"].evaluation.static_obj == (2, 4.0)
    assert refs["Proposed"].evaluation.static_obj == (1, 3.0)
    start, _ = ls.select_better_start(inst, graph, refs)
    assert start == refs["B3-repair"].raw
    assert ls.TIE_START == "B3-repair"

    # A geometry case where the references tie: the deterministic tie-break
    # must select B3-repair's ordered raw tuple.
    tied = public_instance(geometry_instance(seed=5))
    tied_graph = build_graph(tied)
    tied_refs = ls.evaluate_references(tied, tied_graph)
    assert (
        tied_refs["Proposed"].evaluation.static_obj
        == tied_refs["B3-repair"].evaluation.static_obj
    )
    tied_start, _ = ls.select_better_start(tied, tied_graph, tied_refs)
    assert tied_start == tied_refs["B3-repair"].raw


@pytest.mark.criteria("6.1", "6.2", "6.4", "6.5", "7.1", "7.7", "13.4")
@settings(max_examples=100, deadline=None)
@given(inst=s9_instances())
def test_property_candidate_feasible_deterministic_and_non_regressing(inst):
    graph = build_graph(inst)
    refs = ls.evaluate_references(inst, graph)
    raw1, _, info1 = ls.run_search(inst, graph, ls.TEST_SEARCH_SPEC)
    raw2, _, info2 = ls.run_search(inst, graph, ls.TEST_SEARCH_SPEC)

    assert raw1 == raw2
    assert info1 == info2
    ev = evaluate(inst, graph, raw1)
    assert ev.feasible
    assert all(int(value) == 0 for value in ev.violations.values())
    for ref in refs.values():
        assert ev.static_obj[0] >= ref.evaluation.static_obj[0]
        if ev.static_obj[0] == ref.evaluation.static_obj[0]:
            assert ev.static_obj[1] >= ref.evaluation.static_obj[1]
    assert info1["search_stop_reason"] == "completed_no_improvement"


@pytest.mark.criteria("6.1", "7.7")
def test_public_match_leaves_inputs_unchanged_and_is_deterministic():
    inst = public_instance(geometry_instance(seed=27))
    players_snapshot = copy.deepcopy(inst.players)
    games_snapshot = copy.deepcopy(inst.games)
    config_snapshot = copy.deepcopy(inst.config)

    first = ls.test_match(inst.players, inst.games, inst.config)
    second = ls.test_match(inst.players, inst.games, inst.config)
    assert first.raw == second.raw
    assert first.solver_info == second.solver_info
    assert first.evaluation.feasible
    assert inst.players == players_snapshot
    assert inst.games == games_snapshot
    assert inst.config == config_snapshot


@pytest.mark.criteria("7.2")
def test_cross_process_determinism_under_hash_seeds():
    code = (
        "import json;"
        "from tests.s9.test_sources import geometry_instance, public_instance;"
        "from engine.methods import s9_v4_local_search as m;"
        "inst=public_instance(geometry_instance(seed=9));"
        "r=m.test_match(inst.players, inst.games, inst.config);"
        "print(json.dumps([list(r.raw), r.solver_info['source_mask'],"
        "r.solver_info['search_passes'],"
        "r.solver_info['candidate_moves_evaluated'],"
        "r.solver_info['compound_plans_evaluated'],"
        "r.solver_info['kept_moves']]))"
    )
    outputs = []
    for hash_seed in ("1", "2", "3"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["HYPOTHESIS_PROFILE"] = "solver"
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        outputs.append(json.loads(completed.stdout))
    assert outputs[0] == outputs[1] == outputs[2]


# ---------------------------------------------------------------------------
# B5 dominance on exact small instances (20+ examples)
# ---------------------------------------------------------------------------
@st.composite
def small_exact_instances(draw):
    n_players = draw(st.integers(min_value=1, max_value=6))
    n_games = draw(st.integers(min_value=1, max_value=3))
    players = tuple(
        make_player(
            f"p{i}",
            lat=draw(st.floats(min_value=-0.02, max_value=0.02)),
            lon=draw(st.floats(min_value=-0.02, max_value=0.02)),
            start=at(0),
            end=at(12),
        )
        for i in range(n_players)
    )
    games = []
    for j in range(n_games):
        start_h = draw(st.integers(min_value=0, max_value=6))
        duration = draw(st.integers(min_value=1, max_value=3))
        lo = draw(st.integers(min_value=1, max_value=max(1, min(3, n_players))))
        hi = draw(
            st.integers(
                min_value=lo, max_value=max(lo, min(4, n_players))
            )
        )
        games.append(
            make_game(
                f"g{j}",
                start=at(start_h),
                end=at(start_h + duration),
                lo=lo,
                hi=hi,
                lat=draw(st.floats(min_value=-0.02, max_value=0.02)),
                lon=draw(st.floats(min_value=-0.02, max_value=0.02)),
            )
        )
    return make_instance(players, tuple(games), seed=draw(st.integers(0, 10_000)))


@pytest.mark.criteria("6.7", "13.4")
@settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(inst=small_exact_instances())
def test_property_b5_exact_dominates_candidate(inst):
    b5_match = get_method("B5")
    b5 = b5_match(inst.players, inst.games, inst.config)
    assume(b5.solver_info.get("status") == "OPTIMAL")
    assume(b5.solver_info.get("label") == "exact")

    candidate = ls.test_match(inst.players, inst.games, inst.config)
    assert candidate.evaluation.feasible
    b5_key = tuple(b5.evaluation.static_obj)
    cand_key = tuple(candidate.evaluation.static_obj)
    assert cand_key[0] <= b5_key[0]
    if cand_key[0] == b5_key[0]:
        assert cand_key[1] <= b5_key[1]


# ---------------------------------------------------------------------------
# Strict improvement, termination, rollback, and donor protection
# ---------------------------------------------------------------------------
@pytest.mark.criteria("6.4", "6.5", "7.5")
def test_quality_backfill_strictly_improves_and_terminates():
    inst = scenario_quality_backfill()
    graph = build_graph(inst)
    refs = ls.evaluate_references(inst, graph)
    best_start = max(
        refs["Proposed"].evaluation.static_obj,
        refs["B3-repair"].evaluation.static_obj,
    )
    raw, _, info = ls.run_search(inst, graph, ls.TEST_SEARCH_SPEC)
    ev = evaluate(inst, graph, raw)
    assert ev.static_obj > best_start
    assert info["search_passes"] >= 1
    assert info["kept_moves"] >= 1
    assert info["search_stop_reason"] == "completed_no_improvement"
    # Re-running from the improved assignment cannot improve it again.
    again, _, info_again = ls.run_search(
        inst, graph, ls.TEST_SEARCH_SPEC, references=refs
    )
    assert evaluate(inst, graph, again).static_obj == ev.static_obj
    assert info_again["search_stop_reason"] == "completed_no_improvement"


@pytest.mark.criteria("6.5", "7.3", "7.4", "7.5")
def test_unformed_rebuild_clears_and_refills_from_actual_start():
    players = [make_player(f"p{i}") for i in (1, 2, 3)]
    games = [make_game("gT", start=at(0), end=at(2), lo=2, hi=2)]
    edges = [("p1", "gT"), ("p2", "gT"), ("p3", "gT")]
    inst = make_instance(players, games, edges)
    graph = build_graph(inst)
    state = ls.build_state(inst, graph, [("p1", "gT")])

    plans = ls.unformed_rebuild(inst, graph, state, "gT", ls.TEST_SEARCH_SPEC)
    assert plans, "the cleared target must be refilled from its actual empty state"
    assert all(plan.neighborhood == "unformed_rebuild" for plan in plans)
    assert all(plan.neighborhood_rank == 2 for plan in plans)
    assert all(plan.evaluation.static_obj == (1, 2.0) for plan in plans)

    # no_unformed_rebuild is the exact component isolation switch.
    disabled = ls.apply_component_variant(
        ls.TEST_SEARCH_SPEC, "no_unformed_rebuild"
    )
    assert ls.unformed_rebuild(inst, graph, state, "gT", disabled) == []


@pytest.mark.criteria("6.2", "7.4")
def test_donor_macro_backfill_requires_an_eligible_edge():
    players = [make_player("p1"), make_player("q")]
    games = [
        make_game("gD", start=at(0), end=at(2), lo=1, hi=2),
        make_game("gT", start=at(1), end=at(3), lo=1, hi=1),
    ]
    # q is eligible for the target but not for the formed donor gD.
    edges = [("p1", "gD"), ("p1", "gT"), ("q", "gT")]
    inst = make_instance(players, games, edges)
    graph = build_graph(inst)
    state = ls.build_state(inst, graph, [("p1", "gD")])
    macros = ls.donor_supported_moves(
        inst, graph, state, "gT", ls.TEST_SEARCH_SPEC
    )
    assert macros == []
    assert all(
        graph.lookup(macro.backfill.player_id, macro.backfill.target_game)
        is not None
        for macro in macros
    )


@pytest.mark.criteria("6.5", "7.3", "7.4", "7.5")
def test_failed_fill_rolls_back_and_donor_at_L_is_protected():
    inst, start = scenario_failed_fill()
    graph = build_graph(inst)
    plans = ls.beam_fill_target(
        inst, graph, ls.build_state(inst, graph, []), "gT", ls.TEST_SEARCH_SPEC
    )
    assert plans == []
    raw, _, info = ls.run_search(inst, graph, ls.TEST_SEARCH_SPEC)
    ev = evaluate(inst, graph, raw)
    assert ev.feasible
    assert info["kept_moves"] == 0

    donor_inst, donor_start = scenario_donor_at_L()
    donor_graph = build_graph(donor_inst)
    state = ls.build_state(donor_inst, donor_graph, donor_start)
    source = ls._source_for_player(
        state,
        "p1",
        "gT",
        spec=ls.TEST_SEARCH_SPEC,
        lo={g.id: g.min_players for g in donor_inst.games},
        overlap_pairs=donor_graph.overlap_pairs,
    )
    assert source is None
    assert (
        ls.donor_supported_moves(
            donor_inst, donor_graph, state, "gT", ls.TEST_SEARCH_SPEC
        )
        == []
    )


@pytest.mark.criteria("5.8", "7.4", "7.5", "12.2")
def test_donor_supported_macro_is_component_isolated():
    inst = scenario_donor_macro_only()
    graph = build_graph(inst)
    refs = ls.evaluate_references(inst, graph)
    state = ls.build_state(inst, graph, refs["B3-repair"].raw)
    macros = ls.donor_supported_moves(
        inst, graph, state, "gT", ls.TEST_SEARCH_SPEC
    )
    assert macros, "the backfill-first donor macro must be generated"
    assert all(
        macro.backfill.target_game == "gD"
        and macro.donation.target_game == "gT"
        and macro.donation.source_class == SOURCE_SURPLUS
        for macro in macros
    )

    no_quality = replace(ls.TEST_SEARCH_SPEC, enable_quality_exchange=False)
    full_raw, _, _ = ls.run_search(inst, graph, no_quality)
    no_macro = ls.apply_component_variant(no_quality, "no_donor_macro")
    no_macro_raw, _, _ = ls.run_search(inst, graph, no_macro)
    assert _key(inst, full_raw) == (2, 2.0)
    assert _key(inst, no_macro_raw) == (1, 1.0)

    # no_compound disables the macro and unformed_rebuild together.
    no_compound = ls.apply_component_variant(no_quality, "no_compound")
    compound_raw, _, _ = ls.run_search(inst, graph, no_compound)
    assert _key(inst, compound_raw) == (1, 1.0)


@pytest.mark.criteria("7.3", "7.4")
def test_unformed_rebuild_does_not_touch_over_capacity_or_formed_games():
    inst = public_instance(geometry_instance(seed=3))
    graph = build_graph(inst)
    state = ls.build_state(inst, graph, [])
    lo = {g.id: g.min_players for g in inst.games}
    hi = {g.id: g.max_players for g in inst.games}
    for gid in graph.game_ids:
        state.roster[gid] = hi[gid] + 1  # over capacity
        assert ls.unformed_rebuild(inst, graph, state, gid, ls.TEST_SEARCH_SPEC) == []
        state.roster[gid] = lo[gid]  # formed
        assert ls.unformed_rebuild(inst, graph, state, gid, ls.TEST_SEARCH_SPEC) == []


# ---------------------------------------------------------------------------
# Candidate gate: per-size R5.3, study fields, novelty, stop, fallback
# ---------------------------------------------------------------------------
def _gate_frames(
    *,
    candidate_rate=(0.60, 0.50),
    repair_rate=0.50,
    additive_rate=0.55,
    candidate_method="S9-V4-LS",
):
    seeds = list(range(1300, 1330))
    candidate_rows: list[dict] = []
    diagnostic_rows: list[dict] = []
    for config_id, rate in zip(
        ("S9D_CAND_500x10", "S9D_CAND_250x25"), candidate_rate
    ):
        diagnostic_config = config_id.replace("S9D_CAND_", "S9D_STATIC_")
        for seed in seeds:
            candidate_rows.append(
                {
                    "config_id": config_id,
                    "method": candidate_method,
                    "seed": seed,
                    "formation_rate": rate,
                    "runtime_s": 1.0,
                    "n_edges": 100,
                    "candidate_moves_evaluated": 12,
                    "compound_plans_evaluated": 2,
                    "tentative_fills": 3,
                    "kept_moves": 1,
                    "search_passes": 1,
                    "viol_ineligible": 0,
                    "viol_over_capacity": 0,
                    "viol_overlap": 0,
                    "viol_duplicate": 0,
                }
            )
            candidate_rows.append(
                {
                    "config_id": config_id,
                    "method": "B3-repair",
                    "seed": seed,
                    "formation_rate": repair_rate,
                    "runtime_s": 1.0,
                    "n_edges": 100,
                }
            )
            diagnostic_rows.append(
                {
                    "config_id": diagnostic_config,
                    "method": ADDITIVE_NOVELTY_REFERENCE,
                    "seed": seed,
                    "formation_rate": additive_rate,
                }
            )
    return pd.DataFrame(candidate_rows), pd.DataFrame(diagnostic_rows)


def _gate(**overrides):
    candidate, diagnostic = _gate_frames(
        candidate_rate=overrides.pop("candidate_rate", (0.60, 0.55)),
        repair_rate=overrides.pop("repair_rate", 0.50),
        additive_rate=overrides.pop("additive_rate", 0.45),
        candidate_method=overrides.pop("candidate_method", "S9-V4-LS"),
    )
    kwargs = dict(
        run_id="candidate-run",
        diagnostic_run_id="diagnostic-run",
        method="S9-V4-LS",
        diagnostic_complete=True,
        all_zero_source_effect=False,
        all_zero_source_effect_status="measured",
        exact_gap_available=True,
        test_gate_passed=True,
    )
    kwargs.update(overrides)
    return build_candidate_gate(candidate, diagnostic, **kwargs)


@pytest.mark.criteria("5.3", "5.5")
def test_candidate_gate_per_size_and_study_fields():
    gate = _gate()
    assert tuple(gate.columns) == S9_CANDIDATE_GATE_COLUMNS
    assert len(gate) == 2
    assert set(gate["config_id"]) == {
        "S9D_CAND_500x10",
        "S9D_CAND_250x25",
    }
    assert (gate["additive_reference_method"] == "S9-Diag-Add-all").all()
    assert (gate["n_seeds"] == 30).all()
    assert (gate["n_strict_improved"] == 30).all()
    assert (gate["size_gate_passed"] == True).all()  # noqa: E712
    assert (gate["gate_passed"] == True).all()  # noqa: E712
    assert (gate["confirmatory_allowed"] == True).all()  # noqa: E712
    assert (gate["novelty_decision"] == "not_required").all()
    summary = candidate_gate_summary(gate)
    assert summary["gate_passed"] is True
    assert summary["confirmatory_allowed"] is True


@pytest.mark.criteria("5.3", "10.2", "13.4")
def test_candidate_gate_requires_search_counter_measurements():
    candidate, diagnostic = _gate_frames()
    candidate.loc[
        candidate["method"] == "S9-V4-LS", "candidate_moves_evaluated"
    ] = float("nan")
    gate = build_candidate_gate(
        candidate,
        diagnostic,
        run_id="candidate-run",
        diagnostic_run_id="diagnostic-run",
        method="S9-V4-LS",
        diagnostic_complete=True,
        all_zero_source_effect=False,
        all_zero_source_effect_status="measured",
        exact_gap_available=True,
        test_gate_passed=True,
    )
    assert (gate["candidate_edges_complete"] == False).all()  # noqa: E712
    assert (gate["size_gate_passed"] == False).all()  # noqa: E712
    assert (gate["gate_passed"] == False).all()  # noqa: E712


@pytest.mark.criteria("5.3", "13.7")
def test_candidate_gate_counts_only_method_failures_and_timeouts():
    candidate, diagnostic = _gate_frames()
    failures = pd.DataFrame(
        [
            {
                "config_id": "S9D_CAND_500x10",
                "method": "B5",
                "seed": 1300,
                "failure_type": "timeout",
            },
            {
                "config_id": "S9D_CAND_500x10",
                "method": "S9-V4-LS",
                "seed": 1301,
                "failure_type": "error",
            },
            {
                "config_id": "S9D_CAND_500x10",
                "method": "S9-V4-LS",
                "seed": 1302,
                "failure_type": "timeout",
            },
        ]
    )
    gate = build_candidate_gate(
        candidate,
        diagnostic,
        run_id="candidate-run",
        diagnostic_run_id="diagnostic-run",
        method="S9-V4-LS",
        diagnostic_complete=True,
        all_zero_source_effect=False,
        all_zero_source_effect_status="measured",
        exact_gap_available=True,
        test_gate_passed=True,
        failures=failures,
    )
    row = gate[gate["config_id"] == "S9D_CAND_500x10"].iloc[0]
    assert row["n_failures"] == 1
    assert row["n_timeouts"] == 1
    assert row["size_gate_passed"] is False or row["size_gate_passed"] == False  # noqa: E712
    assert row["gate_passed"] is False or row["gate_passed"] == False  # noqa: E712
    assert "size_gate_failed" in row["failure_reason"]


@pytest.mark.criteria("5.5")
def test_candidate_gate_novelty_defaults_to_reframe():
    gate = _gate(additive_rate=0.70)
    assert (gate["novelty_review_required"] == True).all()  # noqa: E712
    assert (gate["novelty_decision"] == "reframe").all()
    assert (gate["confirmatory_allowed"] == False).all()  # noqa: E712

    proceed = _gate(additive_rate=0.70, novelty_decision="proceed")
    assert (proceed["novelty_decision"] == "proceed").all()
    # R5.3 still passes, so an explicit Saul exception permits confirmation.
    assert (proceed["confirmatory_allowed"] == True).all()  # noqa: E712


@pytest.mark.criteria("5.6")
def test_candidate_gate_all_zero_stop_and_alternative_mechanism():
    stopped = _gate(
        all_zero_source_effect=True,
        all_zero_source_effect_status="measured",
        alternative_mechanism_approved=False,
    )
    assert (stopped["all_zero_stop_rule_met"] == True).all()  # noqa: E712
    assert (stopped["confirmatory_allowed"] == False).all()  # noqa: E712

    approved = _gate(
        all_zero_source_effect=True,
        all_zero_source_effect_status="measured",
        alternative_mechanism_approved=True,
        alternative_mechanism_used=True,
    )
    assert (approved["all_zero_stop_rule_met"] == False).all()  # noqa: E712
    assert (approved["confirmatory_allowed"] == True).all()  # noqa: E712

    incomplete = _gate(
        diagnostic_complete=False,
        all_zero_source_effect=None,
        all_zero_source_effect_status="undefined_incomplete",
    )
    assert (incomplete["all_zero_stop_rule_met"] == False).all()  # noqa: E712
    assert (incomplete["confirmatory_allowed"] == False).all()  # noqa: E712
    assert (
        incomplete["all_zero_source_effect_status"]
        == "undefined_incomplete"
    ).all()


@pytest.mark.criteria("5.6", "13.4")
def test_all_zero_requires_both_reference_method_rows():
    seeds = list(range(1300, 1330))
    diagnostic_methods = [
        method_id
        for method_id in S9_METHOD_IDS
        if method_id.startswith("S9-Diag-")
    ]
    rows = []
    for config_id in ("S9D_STATIC_500x10", "S9D_STATIC_250x25"):
        for method in diagnostic_methods + ["Proposed"]:
            for seed in seeds:
                rows.append(
                    {
                        "config_id": config_id,
                        "method": method,
                        "seed": seed,
                        "formation_rate": 0.5,
                        "kept_moves": 0,
                        "viol_ineligible": 0,
                        "viol_over_capacity": 0,
                        "viol_overlap": 0,
                        "viol_duplicate": 0,
                    }
                )
    missing_reference = evaluate_all_zero(pd.DataFrame(rows))
    assert missing_reference.status == "undefined_incomplete"
    assert missing_reference.all_zero_source_effect is None
    assert missing_reference.diagnostic_complete is False
    assert missing_reference.all_zero_stop_rule_met is False

    for seed in seeds:
        rows.append(
            {
                "config_id": "S9D_STATIC_500x10",
                "method": "B3-repair",
                "seed": seed,
                "formation_rate": 0.5,
                "kept_moves": 0,
                "viol_ineligible": 0,
                "viol_over_capacity": 0,
                "viol_overlap": 0,
                "viol_duplicate": 0,
            }
        )
        rows.append(
            {
                "config_id": "S9D_STATIC_250x25",
                "method": "B3-repair",
                "seed": seed,
                "formation_rate": 0.5,
                "kept_moves": 0,
                "viol_ineligible": 0,
                "viol_over_capacity": 0,
                "viol_overlap": 0,
                "viol_duplicate": 0,
            }
        )
    measured = evaluate_all_zero(pd.DataFrame(rows))
    assert measured.status == "measured"
    assert measured.all_zero_source_effect is True
    assert measured.diagnostic_complete is True
    assert measured.all_zero_stop_rule_met is True


@pytest.mark.criteria("5.10")
def test_fallback_gate_is_not_applicable_and_uses_identity_checks():
    candidate, diagnostic = _gate_frames(candidate_method="S9-B3-repair")
    gate = build_candidate_gate(
        candidate,
        diagnostic,
        run_id="candidate-run",
        diagnostic_run_id="diagnostic-run",
        method="S9-B3-repair",
        selection_path="fallback",
        diagnostic_complete=True,
        all_zero_source_effect=False,
        all_zero_source_effect_status="measured",
        test_gate_passed=True,
        fallback_decision_recorded=True,
        fallback_checks_passed=True,
    )
    assert (gate["gate_applicable"] == False).all()  # noqa: E712
    for column in (
        "mean_paired_diff_vs_b3repair",
        "n_strict_improved",
        "size_gate_passed",
        "gate_passed",
    ):
        assert (gate[column] == "not_applicable").all()
    assert (gate["confirmatory_allowed"] == True).all()  # noqa: E712

    blocked = build_candidate_gate(
        candidate,
        diagnostic,
        run_id="candidate-run",
        diagnostic_run_id="diagnostic-run",
        method="S9-B3-repair",
        selection_path="fallback",
        diagnostic_complete=True,
        all_zero_source_effect=True,
        all_zero_source_effect_status="measured",
        test_gate_passed=True,
        fallback_decision_recorded=True,
        fallback_checks_passed=True,
    )
    assert (blocked["all_zero_stop_rule_met"] == True).all()  # noqa: E712
    assert (blocked["confirmatory_allowed"] == False).all()  # noqa: E712


@pytest.mark.criteria("13.7")
def test_timeout_is_an_ordinary_candidate_failure_for_d38():
    log = FailureLog("candidate-run", "candidate")
    assert log.add(
        experiment="S9D",
        config_id="S9D_CAND_500x10",
        method="S9-V4-LS",
        seed=1300,
        failure_type="timeout",
        description="exceeded inherited 300 s timeout",
    )
    assert log.consecutive_excluded == 1
    log.note_non_excluded()
    assert log.consecutive_excluded == 0


# ---------------------------------------------------------------------------
# Component ablation table and configs
# ---------------------------------------------------------------------------
@pytest.mark.criteria("12.2")
def test_component_ablation_rows_and_not_applicable():
    seeds = list(range(1300, 1330))
    rows = []
    for config_id in ("S9D_ABLATION_500x10", "S9D_ABLATION_250x25"):
        for seed in seeds:
            rows.append(
                {
                    "config_id": config_id,
                    "method": "S9-V4-LS",
                    "seed": seed,
                    "formation_rate": 0.6,
                }
            )
            rows.append(
                {
                    "config_id": config_id,
                    "method": "S9-V4-LS-no_compound",
                    "seed": seed,
                    "formation_rate": 0.5,
                }
            )
    frame = pd.DataFrame(rows)
    fast_stats = StatsConfig(n_resamples=99, rng_seed=7)
    ablation = build_component_ablation(
        frame,
        variants={"no_compound": "S9-V4-LS-no_compound"},
        stats_cfg=fast_stats,
    )
    assert tuple(ablation.columns) == S9_COMPONENT_ABLATION_COLUMNS
    assert len(ablation) == 2
    assert (ablation["status"] == "measured").all()
    assert (ablation["n"] == 30).all()
    assert (ablation["mean_paired_diff"] > 0).all()

    absent = build_component_ablation(
        frame,
        variants={"no_quality": "S9-V4-LS-no_quality"},
        applicable_components={"no_quality": False},
        stats_cfg=fast_stats,
    )
    assert (absent["status"] == "not_applicable").all()
    assert absent["reason"].str.contains("absent").all()


@pytest.mark.criteria("1.4", "2.1")
def test_candidate_configs_load_with_development_seeds_and_canonical_ids():
    development = load_s9_config(
        S9_CONFIG_DIR / "s9_candidate_development.toml",
        enforce_method_roles=True,
    )
    assert development.config_ids == (
        "S9D_CAND_500x10",
        "S9D_CAND_250x25",
        "S9D_CAND_EXACT_50x5",
        "S9D_CAND_EXACT_100x10",
        "S9D_CAND_EXACT_200x20",
        "S9D_CAND_EXACT_250x25",
        "S9D_CAND_EXACT_300x30",
    )
    assert development.seeds == tuple(range(1300, 1330))
    assert "S9-V4-LS" in development.methods
    assert "B5" in development.methods
    assert "S9-B3-repair" not in development.methods

    ablation = load_s9_config(
        S9_CONFIG_DIR / "s9_candidate_ablation.toml",
        enforce_method_roles=True,
    )
    assert ablation.config_ids == (
        "S9D_ABLATION_500x10",
        "S9D_ABLATION_250x25",
    )
    assert ablation.seeds == tuple(range(1300, 1330))
    assert set(ablation.methods) == {
        "S9-V4-LS",
        "S9-V4-LS-no_compound",
        "S9-V4-LS-no_donor_macro",
        "S9-V4-LS-no_unformed_rebuild",
        "S9-V4-LS-no_quality",
        "S9-V4-LS-no_surplus",
    }


@pytest.mark.criteria("6.8")
def test_pseudocode_to_function_map_is_callable():
    for name in (
        "evaluate_references",
        "select_better_start",
        "build_state",
        "formation_pass",
        "beam_fill_target",
        "donor_supported_moves",
        "unformed_rebuild",
        "quality_pass",
        "evaluate_plan",
        "commit_plan",
        "finalize",
    ):
        assert callable(getattr(ls, name)), name@pytest.mark.criteria("7.2", "13.4")
def test_cross_process_objectives_and_source_counters_under_hash_seeds():
    code = (
        "import json;"
        "from engine import build_graph, evaluate;"
        "from tests.s9.test_sources import geometry_instance, public_instance;"
        "from engine.methods import s9_v4_local_search as m;"
        "inst=public_instance(geometry_instance(seed=11));"
        "r=m.test_match(inst.players, inst.games, inst.config);"
        "ev=evaluate(inst, build_graph(inst), tuple(sorted(r.raw)));"
        "print(json.dumps([[repr(v) for v in ev.static_obj], sorted(map(list, r.raw)),"
        "sorted((k, repr(v)) for k, v in r.solver_info.items()"
        " if k in ('source_mask','search_passes','candidate_moves_evaluated',"
        "'compound_plans_evaluated','tentative_fills','kept_moves'))]))"
    )
    outputs = []
    for hash_seed in ("1", "2", "3"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["HYPOTHESIS_PROFILE"] = "solver"
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env=env,
            check=True, capture_output=True, text=True,
        )
        outputs.append(json.loads(completed.stdout))
    assert outputs[0] == outputs[1] == outputs[2]
