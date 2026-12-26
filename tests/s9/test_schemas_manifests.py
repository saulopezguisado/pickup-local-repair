"""S9 raw/aggregate/statistics/failure/run/Manifest schema tests (task 5).

Covers the v3 raw prefix assertion, S9 appended fields, graph-edge versus
method-counter separation, exact-raw gap invariants, Manifest extras, and
atomic CSV-then-Manifest writes.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from evaluation.runner import (
    AGG_COLUMNS as V3_AGG_COLUMNS,
    FAILURE_COLUMNS as V3_FAILURE_COLUMNS,
    RAW_COLUMNS as V3_RAW_COLUMNS,
    _config_from,
    _scenario_from,
)
from evaluation.s9 import paths as s9_paths
from evaluation.s9.runner import (
    S9_AGG_COLUMNS,
    S9_FAILURE_COLUMNS,
    S9_MANIFEST_EXTRA_KEYS,
    S9_RAW_APPEND_COLUMNS,
    S9_RAW_COLUMNS,
    S9_RUN_JSON_FIELDS,
    S9_RUN_STATUSES,
    S9RunContext,
    S9RunSpec,
    build_s9_manifest_extra,
    build_s9_raw_row,
    create_run_context,
    method_code_sha256_map,
    method_version_for,
    static_worker,
    write_s9_csv,
)
from evaluation.s9.schemas import (
    S9_EXACT_UNDEFINED_FLAGS,
    S9_SCHEMAS,
    S9_SEARCH_COUNTER_COLUMNS,
    S9_STATISTICS_COLUMNS,
    assert_raw_row_invariants,
    is_blank,
)
from evaluation.stats import CSV_COLUMNS as V3_STATS_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "evaluation" / "configs" / "baseline.toml"


def _tiny_scenario():
    raw = tomllib.loads(BASELINE.read_text(encoding="utf-8"))
    scenario = dict(raw["scenario"])
    scenario.update(
        {
            "name": "s9_schema_fixture",
            "n_players": 40,
            "n_games": 4,
            "n_fields": 4,
            "region": "bbox",
        }
    )
    return _scenario_from(scenario)


def _engine_config(seed: int = 1300):
    raw = tomllib.loads(BASELINE.read_text(encoding="utf-8"))
    return _config_from(raw["config"], seed)


def _spec(run_id: str = "schema-run", **overrides) -> S9RunSpec:
    payload = dict(
        run_id=run_id,
        run_type="diagnostic",
        experiment="S9D",
        config_ids=("S9D_STATIC_500x10",),
        method_ids=("B1", "B3-repair", "S9-B3-repair"),
        method_roles={"B1": "baseline", "B3-repair": "reference"},
        seed_role="development",
        family_id="S9_DEVELOPMENT",
        seeds=tuple(range(1300, 1330)),
        amendment_sha256="a" * 64,
        amendment_ancestor_sha256="a" * 64,
        method_versions={"B1": "v3", "B3-repair": "v3"},
        method_code_sha256={"B1": "b" * 64},
        evidence_status="development-only",
    )
    payload.update(overrides)
    return S9RunSpec(**payload)


# ---------------------------------------------------------------------------
# Schema construction
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.7", "10.1", "10.2", "13.9")
def test_raw_prefix_is_v3_and_s9_fields_are_appended():
    assert S9_RAW_COLUMNS[: len(V3_RAW_COLUMNS)] == V3_RAW_COLUMNS
    assert S9_RAW_COLUMNS[len(V3_RAW_COLUMNS) :] == S9_RAW_APPEND_COLUMNS
    assert len(S9_RAW_COLUMNS) == len(V3_RAW_COLUMNS) + len(S9_RAW_APPEND_COLUMNS)

    # n_edges is the eligible graph edge count and is never a search counter.
    assert "n_edges" in V3_RAW_COLUMNS
    assert "n_edges" not in S9_RAW_APPEND_COLUMNS
    assert "n_edges" not in S9_SEARCH_COUNTER_COLUMNS
    for counter in S9_SEARCH_COUNTER_COLUMNS:
        assert counter in S9_RAW_COLUMNS
        assert counter != "n_edges"


@pytest.mark.criteria("10.1", "13.9")
def test_failure_statistics_and_aggregate_schemas_keep_v3_prefixes():
    assert S9_FAILURE_COLUMNS[: len(V3_FAILURE_COLUMNS)] == V3_FAILURE_COLUMNS
    assert S9_FAILURE_COLUMNS[len(V3_FAILURE_COLUMNS) :] == (
        "run_id",
        "stage",
        "timestamp_utc",
        "consecutive_excluded",
    )
    assert S9_STATISTICS_COLUMNS[: len(V3_STATS_COLUMNS)] == V3_STATS_COLUMNS
    # The S9 aggregate inserts method_role/family_id after method; every v3
    # aggregate field remains present and the metric block is unchanged.
    for column in V3_AGG_COLUMNS:
        assert column in S9_AGG_COLUMNS
    assert S9_AGG_COLUMNS[:2] == ("config_id", "method")
    assert S9_AGG_COLUMNS[2:4] == ("method_role", "family_id")
    assert S9_SCHEMAS["raw"] == S9_RAW_COLUMNS
    assert S9_SCHEMAS["failure"] == S9_FAILURE_COLUMNS


@pytest.mark.criteria("8.3", "10.1", "10.2")
def test_exact_raw_row_keeps_gaps_blank_and_flags_true():
    worker = static_worker(
        {
            "scenario": _tiny_scenario(),
            "config": _engine_config(),
            "seed": 1300,
            "method": "B1",
        }
    )
    row = build_s9_raw_row(
        worker,
        experiment="S9D",
        config_id="S9D_EXACT_50x5",
        method="B1",
        seed=1300,
        run_id="schema-run",
        method_role="baseline",
        family_id="S9_DEVELOPMENT",
        method_version="v3",
        method_code_sha256="c" * 64,
        resolved_method_id="B1",
        dynamic_rule="not_applicable",
    )
    assert set(S9_RAW_COLUMNS).issubset(row)
    for column in ("formation_gap", "quality_gap"):
        assert is_blank(row[column])
    for flag in S9_EXACT_UNDEFINED_FLAGS:
        assert row[flag] is True
    assert row["n_edges"] == worker.info["n_edges"]
    assert_raw_row_invariants(row)


# ---------------------------------------------------------------------------
# Manifest extras and atomic writes
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.4", "10.4", "14.4")
def test_manifest_extras_contain_design_keys_and_hashes():
    spec = _spec()
    extra = build_s9_manifest_extra(
        spec,
        None,
        source_csv=("static/s9d_static_raw.csv",),
        row_filter="all rows",
        derivation="test",
    )
    assert set(S9_MANIFEST_EXTRA_KEYS).issubset(extra)
    assert extra["run_id"] == "schema-run"
    assert extra["seed_role"] == "development"
    assert extra["seed_range"] == [1300, 1329]
    assert extra["family_id"] == "S9_DEVELOPMENT"
    assert extra["worker_model"] == "fresh_process_per_replication"
    assert extra["evidence_status"] == "development-only"
    assert extra["amendment_ancestor_sha256"] == "a" * 64
    assert extra["source_csv"] == ["static/s9d_static_raw.csv"]
    assert extra["derivation_lineage"]["derivation"] == "test"
    assert extra["method_versions"]["B1"] == "v3"
    assert len(extra["method_code_sha256"]["B1"]) == 64
    assert extra["analysis_script_sha256"]
    assert all(len(value) == 64 for value in extra["analysis_script_sha256"].values())


@pytest.mark.criteria("1.7", "13.9")
def test_atomic_csv_then_manifest_and_append_only(tmp_path, monkeypatch):
    calls: list[str] = []
    real_write_text = s9_paths.atomic_write_text

    def recording_write_text(path, text, **kwargs):
        calls.append(Path(path).name)
        return real_write_text(path, text, **kwargs)

    monkeypatch.setattr(s9_paths, "atomic_write_text", recording_write_text)
    csv_path = tmp_path / "result.csv"
    written = write_s9_csv(
        csv_path,
        [{"a": 1, "b": 2}],
        ("a", "b"),
        role="development",
        development_root=tmp_path,
    )
    assert written == csv_path.resolve()
    assert calls == ["result.csv", "result.manifest.json"]
    assert csv_path.is_file()
    assert (tmp_path / "result.manifest.json").is_file()
    payload = json.loads((tmp_path / "result.manifest.json").read_text())
    assert payload["result_file"] == "result.csv"

    with pytest.raises(s9_paths.S9PathError, match="overwrite"):
        write_s9_csv(
            csv_path,
            [{"a": 3, "b": 4}],
            ("a", "b"),
            role="development",
            development_root=tmp_path,
        )
    assert csv_path.read_text().splitlines()[1] == "1,2"


@pytest.mark.criteria("1.7", "2.7", "13.9")
def test_run_json_transitions_and_snapshot(tmp_path):
    spec = _spec(run_id="run-json-001")
    context = create_run_context(
        spec,
        role="diagnostic",
        amendment={"amendment_version": 1, "status": "approved"},
        output_root=tmp_path,
        in_process=True,
    )
    assert context.run_dir is not None
    assert (context.run_dir / "amendment_snapshot.json").is_file()
    snapshot = json.loads(
        (context.run_dir / "amendment_snapshot.json").read_text()
    )
    assert snapshot["status"] == "approved"

    payload = json.loads((context.run_dir / "run.json").read_text())
    assert payload["status"] == "running"
    assert set(S9_RUN_JSON_FIELDS).issubset(payload)
    assert payload["run_id"] == "run-json-001"
    assert payload["ended_utc"] is None

    context.transition("complete", exit_code=0)
    payload = json.loads((context.run_dir / "run.json").read_text())
    assert payload["status"] == "complete"
    assert payload["ended_utc"] is not None
    with pytest.raises(Exception, match="immutable"):
        context.transition("incomplete", exit_code=1)


def test_method_version_and_code_hash_are_deterministic():
    assert method_version_for("Proposed") == "v3"
    assert method_version_for("S9-V4-LS") == "s9-v1"
    first = method_code_sha256_map(["Proposed", "B3-repair"])
    second = method_code_sha256_map(["Proposed", "B3-repair"])
    assert first == second
    assert all(len(value) == 64 for value in first.values())
from evaluation.s9 import diagnostics_report as s9_report
from evaluation.s9.config import (
    S9_CONFIG_DIR,
    load_s9_config,
)
from evaluation.s9.schemas import (
    S9_DIAGNOSTIC_COMPLETENESS_COLUMNS,
    S9_IDENTITY_CHECK_COLUMNS,
    S9_SOURCE_EFFECTS_COLUMNS,
)


# ---------------------------------------------------------------------------
# Task 8: development configs and diagnostic report fixtures
# ---------------------------------------------------------------------------
def _synthetic_raw(
    *,
    configs=s9_report.PRIMARY_CONFIG_IDS,
    methods=s9_report.COMPLETENESS_METHODS,
    seeds=tuple(range(1300, 1330)),
    value_fn=None,
):
    rows = []
    for config_id in configs:
        for method in methods:
            for seed in seeds:
                values = (
                    value_fn(config_id, method, seed)
                    if value_fn is not None
                    else {}
                )
                formation_rate = values.get("formation_rate", 0.4)
                rows.append(
                    {
                        "config_id": config_id,
                        "method": method,
                        "seed": seed,
                        "formation_rate": formation_rate,
                        "formed_count": values.get(
                            "formed_count", formation_rate * 10.0
                        ),
                        "quality": values.get("quality", 1.0),
                        "runtime_s": values.get("runtime_s", 0.01),
                        "runtime_total_s": values.get(
                            "runtime_total_s", 0.02
                        ),
                        "graph_build_s": values.get("graph_build_s", 0.01),
                        "peak_rss_mb": values.get("peak_rss_mb", 1.0),
                        "n_edges": values.get("n_edges", 100),
                        "kept_moves": values.get("kept_moves", 0),
                        "viol_ineligible": values.get(
                            "viol_ineligible", 0
                        ),
                        "viol_over_capacity": values.get(
                            "viol_over_capacity", 0
                        ),
                        "viol_overlap": values.get("viol_overlap", 0),
                        "viol_duplicate": values.get("viol_duplicate", 0),
                    }
                )
    return pd.DataFrame(rows)


def _identity_fixture(
    *,
    configs=s9_report.PRIMARY_CONFIG_IDS,
    seeds=tuple(range(1300, 1330)),
    passed=True,
):
    rows = []
    for config_id in configs:
        for method in s9_report.IDENTITY_METHODS:
            for seed in seeds:
                rows.append(
                    {
                        "config_id": config_id,
                        "method": method,
                        "seed": seed,
                        "reference_method": "ref",
                        "arm_raw_sha256": "a" * 64,
                        "reference_raw_sha256": "a" * 64,
                        "ordered_tuple_equal": passed,
                        "assignment_set_equal": True,
                        "reference_core_direct_return": True,
                        "reference_counters_equal": "not_applicable",
                        "check_passed": passed,
                        "failure_reason": "" if passed else "fixture",
                    }
                )
    return pd.DataFrame(
        rows, columns=S9_IDENTITY_CHECK_COLUMNS
    )


@pytest.mark.criteria("1.4", "2.1", "4.6", "4.7")
def test_development_configs_are_parent_frozen_and_250x25_ids_are_distinct():
    static = load_s9_config(
        S9_CONFIG_DIR / "s9_development_diagnostics.toml",
        enforce_method_roles=True,
    )
    exact = load_s9_config(
        S9_CONFIG_DIR / "s9_development_exact.toml",
        enforce_method_roles=True,
    )
    assert static.config_ids == (
        "S9D_STATIC_500x10",
        "S9D_STATIC_250x25",
    )
    assert exact.config_ids == (
        "S9D_EXACT_50x5",
        "S9D_EXACT_100x10",
        "S9D_EXACT_200x20",
        "S9D_EXACT_250x25",
        "S9D_EXACT_300x30",
    )
    assert static.seeds == tuple(range(1300, 1330))
    assert exact.seeds == static.seeds
    assert static.parent_path.name == "baseline.toml"
    assert exact.parent_path == static.parent_path
    assert len(static.parent_sha256) == 64
    assert len(static.config_sha256) == 64
    assert len(exact.config_sha256) == 64
    assert static.config_sha256 != exact.config_sha256
    assert set(static.config_ids).isdisjoint(exact.config_ids)
    assert "S9D_STATIC_250x25" in static.config_ids
    assert "S9D_EXACT_250x25" in exact.config_ids
    assert set(s9_report.DIAGNOSTIC_METHODS).issubset(static.methods)
    assert {"Proposed", "B3-repair"}.issubset(static.methods)
    assert "B5" in exact.methods
    # The loader records every parent/child hash used by a Manifest.
    assert static.config_hashes[str(static.path)] == static.config_sha256
    assert static.config_hashes[str(static.parent_path)] == static.parent_sha256
    assert exact.config_hashes[str(exact.path)] == exact.config_sha256


@pytest.mark.criteria("4.5", "4.9", "4.10", "13.5")
def test_fourteen_row_completeness_and_actual_start_all_zero_fixture():
    raw = _synthetic_raw()
    identities = _identity_fixture()
    completeness = s9_report.build_diagnostic_completeness(
        raw, identities
    )
    assert list(completeness.columns) == list(
        S9_DIAGNOSTIC_COMPLETENESS_COLUMNS
    )
    for config_id in s9_report.PRIMARY_CONFIG_IDS:
        rows = completeness[
            completeness["config_id"] == config_id
        ]
        assert len(rows) == 14
        assert set(rows["method"]) == set(
            s9_report.COMPLETENESS_METHODS
        )
        assert (rows["n_expected"] == 30).all()
        assert (rows["n_raw"] == 30).all()
        assert (rows["n_missing"] == 0).all()
        assert (rows["n_violations"] == 0).all()
        assert bool(rows["complete"].all())
        refs = rows[rows["method"].isin(("Proposed", "B3-repair"))]
        assert (refs["identity_required"] == False).all()  # noqa: E712
        assert (refs["identity_passed"] == "not_applicable").all()
    assert s9_report.study_diagnostic_complete(completeness)

    all_zero = s9_report.evaluate_all_zero(
        raw, completeness=completeness
    )
    assert all_zero.status == "measured"
    assert all_zero.all_zero_source_effect is True
    assert all_zero.all_zero_stop_rule_met is True
    assert len(all_zero.comparisons) == 24


@pytest.mark.criteria("4.5", "4.6", "4.8", "5.6")
def test_missing_arm_or_reference_is_undefined_incomplete_never_zero():
    raw = _synthetic_raw()
    identities = _identity_fixture()

    # A missing seed in one arm blocks the study and is not a zero effect.
    missing_seed = raw[
        ~(
            (raw["config_id"] == "S9D_STATIC_500x10")
            & (raw["method"] == "S9-Diag-Add-free")
            & (raw["seed"] == 1300)
        )
    ].reset_index(drop=True)
    completeness = s9_report.build_diagnostic_completeness(
        missing_seed, identities
    )
    assert not s9_report.study_diagnostic_complete(completeness)
    row = completeness[
        (completeness["config_id"] == "S9D_STATIC_500x10")
        & (completeness["method"] == "S9-Diag-Add-free")
    ].iloc[0]
    assert row["n_raw"] == 29
    assert row["n_missing"] == 1
    assert row["complete"] is False or row["complete"] == False  # noqa: E712
    all_zero = s9_report.evaluate_all_zero(
        missing_seed, completeness=completeness
    )
    assert all_zero.status == "undefined_incomplete"
    assert all_zero.all_zero_source_effect is None
    assert all_zero.all_zero_stop_rule_met is False

    # A missing V3 reference makes both completeness and source effects
    # undefined; the effect cells are blank, never zero-filled.
    missing_reference = raw[
        raw["method"] != "Proposed"
    ].reset_index(drop=True)
    completeness = s9_report.build_diagnostic_completeness(
        missing_reference, identities
    )
    assert not s9_report.study_diagnostic_complete(completeness)
    effects = s9_report.build_source_effects(missing_reference)
    proposed_rows = effects[
        effects["reference_method"] == "Proposed"
    ]
    assert (proposed_rows["source_effect_status"]
            == "undefined_incomplete").all()
    assert proposed_rows["mean_paired_diff"].isna().all()
    assert not (proposed_rows["mean_paired_diff"] == 0.0).any()


@pytest.mark.criteria("4.6", "4.10")
def test_source_effects_cover_both_v3_references_and_all_metrics():
    raw = _synthetic_raw()
    effects = s9_report.build_source_effects(raw)
    assert list(effects.columns) == list(S9_SOURCE_EFFECTS_COLUMNS)
    assert set(effects["reference_method"]) == {"Proposed", "B3-repair"}
    assert set(effects["method"]) == set(s9_report.DIAGNOSTIC_METHODS)
    assert set(effects["metric"]) == set(
        s9_report.SOURCE_EFFECT_METRICS
    )
    assert (effects["source_effect_status"] == "measured").all()
    assert (effects["n"] == 30).all()
    assert {"runtime_mean", "candidate_edges_mean"}.issubset(
        effects.columns
    )


@pytest.mark.criteria("4.10", "5.1")
def test_pair_arm_synergy_uses_pre_registered_min_rule():
    def values(_config_id, method, _seed):
        table = {
            "S9-Diag-Add-none": 0.0,
            "S9-Diag-Add-free": 0.10,
            "S9-Diag-Add-surplus": 0.20,
            "S9-Diag-Add-free_surplus": 0.50,
            "S9-Diag-Add-unformed": 0.10,
            "S9-Diag-Add-unformed_surplus": 0.25,
            "S9-Diag-Sub-all": 0.50,
            "S9-Diag-Sub-no_free": 0.40,
            "S9-Diag-Sub-no_unformed": 0.40,
            "S9-Diag-Sub-no_surplus": 0.40,
        }
        return {"formation_rate": table.get(method, 0.4)}

    raw = _synthetic_raw(value_fn=values)
    interactions = s9_report.build_source_interactions(raw)
    pair = interactions[
        (interactions["config_id"] == "S9D_STATIC_500x10")
        & (interactions["pair_method"] == "S9-Diag-Add-free_surplus")
    ].iloc[0]
    assert pair["pair_minus_a"] == pytest.approx(0.40)
    assert pair["pair_minus_b"] == pytest.approx(0.30)
    assert pair["synergy_min"] == pytest.approx(0.30)
    assert pair["donor_macro_enabled"] == "pending_final_source_mask"
    assert pair["single_a"] == "S9-Diag-Add-free"
    assert pair["single_b"] == "S9-Diag-Add-surplus"

    enabled = s9_report.build_source_interactions(
        raw, final_source_mask={"free", "surplus"}
    )
    pair = enabled[
        (enabled["config_id"] == "S9D_STATIC_500x10")
        & (enabled["pair_method"] == "S9-Diag-Add-free_surplus")
    ].iloc[0]
    assert pair["donor_macro_enabled"] is True

    disabled = s9_report.build_source_interactions(
        raw, final_source_mask={"free"}
    )
    pair = disabled[
        (disabled["config_id"] == "S9D_STATIC_500x10")
        & (disabled["pair_method"] == "S9-Diag-Add-free_surplus")
    ].iloc[0]
    assert pair["donor_macro_enabled"] is False

    single = interactions[
        (interactions["config_id"] == "S9D_STATIC_500x10")
        & (interactions["source"] == "free")
    ].iloc[0]
    assert single["add_single_minus_none"] == pytest.approx(0.10)
    assert single["sub_all_minus_no_source"] == pytest.approx(0.10)
    assert single["enabled_at_this_size"] is True
    assert single["selected_in_final_mask"] == "not_selected"
@pytest.mark.criteria("4.5", "13.5")
def test_duplicate_raw_keys_are_rejected_before_completeness():
    raw = _synthetic_raw(seeds=(1300,))
    duplicate = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    with pytest.raises(s9_report.DiagnosticReportError, match="duplicate"):
        s9_report.build_diagnostic_completeness(
            duplicate, _identity_fixture(seeds=(1300,))
        )


@pytest.mark.criteria("5.6")
def test_all_zero_requires_both_primary_sizes():
    raw = _synthetic_raw(configs=("S9D_STATIC_500x10",))
    result = s9_report.evaluate_all_zero(raw)
    assert result.status == "undefined_incomplete"
    assert result.all_zero_source_effect is None
    assert result.all_zero_stop_rule_met is False# ---------------------------------------------------------------------------
# Task 18: competitor schemas, roles, family ids
# ---------------------------------------------------------------------------
from evaluation.s9 import schemas as _schemas  # noqa: E402
from evaluation.stats import CSV_COLUMNS as _V3_STATS_COLUMNS  # noqa: E402


@pytest.mark.criteria("11.22", "11.25", "11.26")
def test_competitor_roles_family_ids_and_file_schemas():
    assert "mechanism_competitor" in _schemas.METHOD_ROLES
    assert {"S9_RECOVERY_MECHANISM", "S9_RECOVERY_RUNTIME"} <= set(_schemas.FAMILY_IDS)
    # The historical members of both registries are unchanged and in order.
    assert _schemas.FAMILY_IDS[:4] == (
        "S9_PRIMARY_STATIC", "S9_FALLBACK_STATIC",
        "S9_RECOVERY_PRIMARY", "S9_RECOVERY_EXPLORATORY",
    )
    for name in (
        "s9r_recovery_solver_events.csv",
        "s9r_recovery_mechanism_stats.csv",
        "s9r_recovery_runtime_stats.csv",
        "s9r_recovery_mechanism_holm_check.csv",
        "s9r_recovery_runtime_holm_check.csv",
    ):
        assert name in _schemas.S9_FILE_SCHEMAS


@pytest.mark.criteria("11.22", "11.25")
def test_mechanism_and_runtime_statistics_columns_match_the_design_order():
    common = (
        "family_id", "config_id", "comparison_role", "raw_method_pair",
        "resolved_method_pair", "wins", "ties", "losses", "defined_seeds_main",
        "defined_seeds_competitor", "gate_main", "gate_competitor",
        "mean_ci_undefined_reason", "median_ci_undefined_reason",
        "r_ci_undefined_reason",
    )
    v3 = tuple(_V3_STATS_COLUMNS)
    assert _schemas.S9_RECOVERY_MECHANISM_STATISTICS_COLUMNS == (
        v3 + common + ("pair_claim_allowed", "family_wide_claim_allowed", "undefined_reason")
    )
    assert _schemas.S9_RECOVERY_RUNTIME_STATISTICS_COLUMNS == v3 + common + (
        "raw_complete_main", "raw_complete_competitor", "runtime_defined_main",
        "runtime_defined_competitor", "failures_main", "failures_competitor",
        "n_raw_main", "n_raw_competitor", "n_timeouts_main", "n_timeouts_competitor",
        "complete_200_main", "complete_200_competitor", "runtime_claim_allowed",
        "undefined_reason",
    )
    holm_common = (
        "family_id", "config_id", "comparison_role", "raw_method_pair",
        "resolved_method_pair", "method_pair", "p_uncorrected", "p_holm_statsmodels",
        "p_holm_manual", "abs_difference", "tolerance", "paired_seed_set_hash",
        "n_paired", "seed_set_check_passed", "check_passed",
    )
    assert _schemas.S9_RECOVERY_MECHANISM_HOLM_CHECK_COLUMNS == holm_common + (
        "gate_main", "gate_competitor", "pair_claim_allowed", "family_wide_claim_allowed",
    )
    assert _schemas.S9_RECOVERY_RUNTIME_HOLM_CHECK_COLUMNS == holm_common + (
        "raw_complete_main", "raw_complete_competitor", "runtime_defined_main",
        "runtime_defined_competitor", "failures_main", "failures_competitor",
        "runtime_claim_allowed",
    )
    assert _schemas.S9_RECOVERY_SOLVER_EVENT_COLUMNS == (
        "run_id", "config_id", "method", "seed", "event_index", "event_time_s",
        "event_kind", "solver_status", "solver_bound", "exact_label", "stage_status",
        "solve_runtime_s", "H", "Delta", "applied", "reason",
    )
    # The donor detail gains one trailing field; the design's own columns keep
    # their order.
    assert _schemas.S9_DONOR_AUDIT_COLUMNS[-1] == "donor_formed_after_direct"
    assert _schemas.S9_DONOR_AUDIT_COLUMNS[:16] == (
        "config_id", "method", "seed", "event_index", "event_time_s", "event_kind",
        "target_game", "donor_game", "donor_player", "donor_n_before",
        "donor_n_after", "donor_lower", "donor_kickoff_s", "donor_viable",
        "displaced_player_count", "replay_consistent",
    )


# ---------------------------------------------------------------------------
# Task 20: method-code identity for development/competitor ids, claims ledger,
# Manifest completeness, sensitivity register and runtime reports
# ---------------------------------------------------------------------------
import csv as _csv  # noqa: E402

from evaluation.s9 import claims as s9_claims  # noqa: E402
from evaluation.s9 import runner as s9_runner  # noqa: E402
from evaluation.s9.schemas import (  # noqa: E402
    S9_CLAIMS_COLUMNS,
)

COMPETITOR_MODULE = "engine.methods.s9_recovery_competitors"
RESULTS_V3 = ROOT / "evaluation" / "results"
_PAIR = "S9D-Recovery-Main vs S9D-Recovery-CPSAT"


@pytest.mark.criteria("11.22", "11.26", "13.9")
def test_competitor_and_development_code_hash_covers_every_executed_module():
    for method_id in (
        "S9D-Recovery-LQ-Greedy",
        "S9D-Recovery-CPSAT",
        "S9D-Recovery-Rolling",
        "S9D-Recovery-Rolling-H30-D15",
        "S9-Recovery-LQ-Greedy",
        "S9-Recovery-CPSAT",
        "S9-Recovery-Rolling",
    ):
        modules = s9_runner._reused_modules_for(method_id)
        assert COMPETITOR_MODULE in modules, method_id
        assert "engine.methods.b5_exact" in modules, method_id
        assert "engine.methods.dynamic_base" in modules, method_id
        assert "engine.methods.s9_recovery_dispatch" in modules, method_id
        assert len(modules) == len(set(modules))
    # A Proposed-based combined id never runs the competitor module.
    for method_id in ("S9D-Recovery-Main", "S9D-Recovery-NER", "S9-Recovery-Main"):
        modules = s9_runner._reused_modules_for(method_id)
        assert COMPETITOR_MODULE not in modules
        assert "engine.methods.proposed_dynamic" in modules
        assert "engine.methods.dynamic_base" in modules
    # The S9D- target module (the selected candidate) stays covered.
    assert "engine.methods.s9_sources" in s9_runner._reused_modules_for("S9D-Recovery-Main")
    # v3 and static ids are untouched.
    assert s9_runner._reused_modules_for("B1") == ()
    assert s9_runner._reused_modules_for("Proposed") == ()


@pytest.mark.criteria("11.22", "13.9")
def test_competitor_module_edit_changes_only_competitor_method_hashes(monkeypatch):
    ids = ("S9D-Recovery-CPSAT", "S9-Recovery-Rolling", "S9D-Recovery-Main", "B1")
    before = s9_runner.method_code_sha256_map(ids)
    original = s9_runner._module_sha256

    def edited(name):
        return "f" * 64 if name == COMPETITOR_MODULE else original(name)

    monkeypatch.setattr(s9_runner, "_module_sha256", edited)
    after = s9_runner.method_code_sha256_map(ids)
    assert after["S9D-Recovery-CPSAT"] != before["S9D-Recovery-CPSAT"]
    assert after["S9-Recovery-Rolling"] != before["S9-Recovery-Rolling"]
    assert after["S9D-Recovery-Main"] == before["S9D-Recovery-Main"]
    assert after["B1"] == before["B1"]


@pytest.mark.criteria("11.22", "13.9")
def test_competitor_method_code_hashes_name_each_module():
    mapping = s9_runner.competitor_method_code_hashes(
        ["B1", "S9D-Recovery-Main", "S9D-Recovery-CPSAT", "S9D-Recovery-Rolling-H60-D30"]
    )
    assert set(mapping) == {"S9D-Recovery-CPSAT", "S9D-Recovery-Rolling-H60-D30"}
    for modules in mapping.values():
        assert COMPETITOR_MODULE in modules
        assert all(len(digest) == 64 for digest in modules.values())
    spec = _spec(
        run_id="prov-run",
        competitor_method_code_hashes=mapping,
        recovery_addendum_sha256="a" * 64,
    )
    payload = spec.competitor_provenance()
    assert payload["recovery_addendum_sha256"] == "a" * 64
    assert "recovery_addendum_path" not in payload  # blank fields stay absent
    assert _spec().competitor_provenance() == {}  # historical runs unchanged


# -- synthetic complete run -------------------------------------------------
def _write_csv(path: Path, rows, columns, manifest: dict | None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = _csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})
    if manifest is not None:
        path.with_name(path.stem + ".manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )


def _competitor_run_json(run_id="claims-run", **overrides):
    modules = {COMPETITOR_MODULE: "c" * 64, "engine.methods.b5_exact": "d" * 64}
    payload = {
        "run_id": run_id,
        "status": "complete",
        "evidence_status": "development-only",
        "seed_role": "development",
        "seed_range": [1300, 1329],
        "config_ids": ["S9R_COMP_p030"],
        "method_ids": ["S9D-Recovery-Main", "S9D-Recovery-CPSAT"],
        "method_versions": {"S9D-Recovery-CPSAT": "s9-v1"},
        "method_code_sha256": {
            "S9D-Recovery-Main": "e" * 64,
            "S9D-Recovery-CPSAT": "f" * 64,
        },
        "freeze_record_sha256": "",
        "recovery_addendum_path": "amendment_recovery_v2.json",
        "recovery_addendum_sha256": "1" * 64,
        "development_selection_record_path": "evaluation/s9_development/x.json",
        "development_selection_record_sha256": "2" * 64,
        "rolling_selection_path": "evaluation/s9_development/rolling_selection.json",
        "rolling_selection_sha256": "3" * 64,
        "competitor_method_code_hashes": {"S9D-Recovery-CPSAT": modules},
        "family_definitions": {
            "S9_RECOVERY_MECHANISM": {"ordered_pairs": [["S9D-Recovery-Main", "S9D-Recovery-CPSAT"]]},
            "S9_RECOVERY_RUNTIME": {"ordered_pairs": [["S9D-Recovery-Main", "S9D-Recovery-CPSAT"]]},
        },
        "row_counts": {"recovery/s9r_recovery_solver_events.csv": 1},
    }
    payload.update(overrides)
    return payload


def _stats_row(kind, **overrides):
    family = "S9_RECOVERY_MECHANISM" if kind == "mechanism" else "S9_RECOVERY_RUNTIME"
    row = {
        "family_id": family,
        "config_id": "S9R_COMP_p030",
        "raw_method_pair": _PAIR,
        "mean_diff": 0.05,
        "n": 30,
        "gate_main": True,
        "gate_competitor": True,
        "pair_claim_allowed": True,
        "family_wide_claim_allowed": True,
        "runtime_claim_allowed": True,
        "raw_complete_main": True,
        "raw_complete_competitor": True,
        "runtime_defined_main": 30,
        "runtime_defined_competitor": 30,
        "n_raw_main": 30,
        "n_raw_competitor": 30,
        "failures_main": 0,
        "failures_competitor": 0,
        "complete_200_main": False,
        "complete_200_competitor": False,
    }
    row.update(overrides)
    return row


def _holm_row(kind, **overrides):
    row = {
        "family_id": "S9_RECOVERY_MECHANISM" if kind == "mechanism" else "S9_RECOVERY_RUNTIME",
        "raw_method_pair": _PAIR,
        "check_passed": True,
        "seed_set_check_passed": True,
    }
    row.update(overrides)
    return row


def _make_run(tmp_path, run_json=None, *, with_pair_files=True, manifest_overrides=None):
    run_dir = tmp_path / "runs" / "claims-run"
    run = run_json if run_json is not None else _competitor_run_json()
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    manifest = {
        "run_id": run["run_id"],
        "evidence_status": run["evidence_status"],
    }
    for name in ("recovery_addendum_sha256", "development_selection_record_sha256", "competitor_method_code_hashes"):
        if name in run:
            manifest[name] = run[name]
    manifest.update(manifest_overrides or {})
    reports = run_dir / "reports"
    _write_csv(
        reports / "s9r_recovery_mechanism_stats.csv",
        [_stats_row("mechanism")],
        list(_stats_row("mechanism")),
        manifest,
    )
    for relative in (run.get("row_counts") or {}):
        _write_csv(run_dir / relative, [], ["run_id"], manifest)
    if with_pair_files:
        _write_csv(reports / "s9r_recovery_mechanism_holm_check.csv", [_holm_row("mechanism")], list(_holm_row("mechanism")), manifest)
        _write_csv(reports / "s9r_recovery_runtime_stats.csv", [_stats_row("runtime")], list(_stats_row("runtime")), manifest)
        _write_csv(reports / "s9r_recovery_runtime_holm_check.csv", [_holm_row("runtime")], list(_holm_row("runtime")), manifest)
    return run_dir


@pytest.mark.criteria("12.1", "12.3", "13.9")
def test_claims_refuse_incomplete_runs_and_missing_manifests(tmp_path):
    run_dir = _make_run(tmp_path, _competitor_run_json(status="running"))
    with pytest.raises(s9_runner.IncompleteRunError):
        s9_claims.load_claim_source(run_dir, "reports/s9r_recovery_mechanism_stats.csv")
    complete = _make_run(tmp_path / "b", _competitor_run_json())
    (complete / "reports" / "s9r_recovery_runtime_stats.manifest.json").unlink()
    with pytest.raises(s9_runner.ManifestCompletenessError):
        s9_claims.load_claim_source(complete, "reports/s9r_recovery_mechanism_stats.csv")
    other = _make_run(tmp_path / "c", _competitor_run_json())
    with pytest.raises(s9_claims.ClaimError, match="outside run"):
        s9_claims.load_claim_source(other, tmp_path / "elsewhere.csv")


@pytest.mark.criteria("11.19", "11.22", "11.23", "12.3")
def test_competitor_manifest_completeness_lists_every_missing_field():
    assert s9_claims.competitor_manifest_gaps(_competitor_run_json()) == []
    # A run with no competitor method needs none of the competitor fields.
    assert s9_claims.competitor_manifest_gaps({"method_ids": ["B1", "S9D-Recovery-Main"]}) == []
    for field, expected in (
        ("recovery_addendum_sha256", "recovery_addendum_sha256"),
        ("development_selection_record_path", "development_selection_record_path"),
        ("rolling_selection_sha256", "rolling_selection_sha256"),
        ("competitor_method_code_hashes", "competitor_method_code_hashes"),
        ("family_definitions", "S9_RECOVERY_MECHANISM"),
        ("row_counts", "solver_events"),
    ):
        broken = _competitor_run_json()
        broken.pop(field)
        gaps = s9_claims.competitor_manifest_gaps(broken)
        assert any(expected in gap for gap in gaps), (field, gaps)
    # The hash list must name the competitor module itself.
    broken = _competitor_run_json()
    broken["competitor_method_code_hashes"] = {"S9D-Recovery-CPSAT": {"engine.methods.b5_exact": "d" * 64}}
    assert any("s9_recovery_competitors" in gap for gap in s9_claims.competitor_manifest_gaps(broken))
    # The tuning config predates the rolling selection artifact.
    tuning = _competitor_run_json(config_ids=["S9R_TUNE_p030"])
    tuning.pop("rolling_selection_path")
    tuning.pop("rolling_selection_sha256")
    assert s9_claims.competitor_manifest_gaps(tuning) == []


@pytest.mark.criteria("11.22", "11.25", "12.3", "12.4")
def test_pair_claims_enforce_holm_gates_runtime_completeness_and_evidence(tmp_path):
    run_dir = _make_run(tmp_path)
    mech = s9_claims.load_claim_source(run_dir, "reports/s9r_recovery_mechanism_stats.csv")
    pairs = [["S9D-Recovery-Main", "S9D-Recovery-CPSAT"]]
    row = s9_claims.build_pair_claim(
        mech, _stats_row("mechanism"), _holm_row("mechanism"),
        kind="mechanism", paper_location="t", evidence_status="development-only",
        allowed_pairs=pairs,
    )
    assert row["family_id"] == "S9_RECOVERY_MECHANISM"
    assert row["ordered_method_pair"] == _PAIR
    assert row["evidence_status"] == "development-only"
    assert set(row) <= set(S9_CLAIMS_COLUMNS)
    # A development run can never support a confirmatory claim.
    with pytest.raises(s9_claims.ClaimError, match="confirmatory"):
        s9_claims.build_pair_claim(
            mech, _stats_row("mechanism"), _holm_row("mechanism"),
            kind="mechanism", paper_location="t", evidence_status="confirmatory",
        )
    # A pair outside the addendum, or a failed independent Holm check, is refused.
    with pytest.raises(s9_claims.ClaimError, match="pre-registered"):
        s9_claims.build_pair_claim(
            mech, _stats_row("mechanism"), _holm_row("mechanism"),
            kind="mechanism", paper_location="t", evidence_status="development-only",
            allowed_pairs=[["S9D-Recovery-Main", "S9D-Recovery-Rolling"]],
        )
    with pytest.raises(s9_claims.ClaimError, match="Holm"):
        s9_claims.build_pair_claim(
            mech, _stats_row("mechanism"), _holm_row("mechanism", check_passed=False),
            kind="mechanism", paper_location="t", evidence_status="development-only",
        )
    runtime = s9_claims.load_claim_source(run_dir, "reports/s9r_recovery_runtime_stats.csv")
    good = s9_claims.build_pair_claim(
        runtime, _stats_row("runtime"), _holm_row("runtime"),
        kind="runtime", paper_location="t", evidence_status="development-only",
    )
    assert good["family_id"] == "S9_RECOVERY_RUNTIME"
    assert good["raw_complete_main"] is True and good["failures_competitor"] == 0
    # A partial cell or a blank runtime_s never yields a runtime claim.
    for override in (
        {"raw_complete_competitor": False},
        {"runtime_defined_main": 29},
    ):
        with pytest.raises(s9_claims.ClaimError, match="runtime"):
            s9_claims.build_pair_claim(
                runtime, _stats_row("runtime", **override), _holm_row("runtime"),
                kind="runtime", paper_location="t", evidence_status="development-only",
            )
    # The wrong source file cannot carry a pair claim.
    with pytest.raises(s9_claims.ClaimError, match="mechanism claims use"):
        s9_claims.build_pair_claim(
            runtime, _stats_row("mechanism"), _holm_row("mechanism"),
            kind="mechanism", paper_location="t", evidence_status="development-only",
        )


@pytest.mark.criteria("11.25", "12.4")
def test_confirmatory_pair_claim_needs_confirmatory_run_freeze_and_allowed_flag(tmp_path):
    final_methods = ["S9-Recovery-Main", "S9-Recovery-CPSAT"]
    final_pair = "S9-Recovery-Main vs S9-Recovery-CPSAT"
    run = _competitor_run_json(
        evidence_status="confirmatory",
        seed_role="recovery",
        seed_range=[1, 30],  # fixture label only; no protected seed is read
        config_ids=["S9R_FINAL_p030"],
        method_ids=final_methods,
        method_code_sha256={m: "e" * 64 for m in final_methods},
        freeze_record_sha256="9" * 64,
        competitor_method_code_hashes={"S9-Recovery-CPSAT": {COMPETITOR_MODULE: "c" * 64}},
        family_definitions={
            "S9_RECOVERY_MECHANISM": {"ordered_pairs": [final_methods]},
            "S9_RECOVERY_RUNTIME": {"ordered_pairs": [final_methods]},
        },
    )
    run_dir = _make_run(tmp_path, run)
    source = s9_claims.load_claim_source(run_dir, "reports/s9r_recovery_mechanism_stats.csv")
    stats = _stats_row("mechanism", raw_method_pair=final_pair, config_id="S9R_FINAL_p030")
    holm = _holm_row("mechanism", raw_method_pair=final_pair)
    row = s9_claims.build_pair_claim(
        source, stats, holm, kind="mechanism", paper_location="t",
        evidence_status="confirmatory", allowed_pairs=[final_methods],
    )
    assert row["evidence_status"] == "confirmatory" and row["pair_claim_allowed"] is True
    with pytest.raises(s9_claims.ClaimError, match="pair_claim_allowed"):
        s9_claims.build_pair_claim(
            source, {**stats, "pair_claim_allowed": False}, holm, kind="mechanism",
            paper_location="t", evidence_status="confirmatory",
        )
    unfrozen = _make_run(tmp_path / "u", {**run, "freeze_record_sha256": ""})
    src2 = s9_claims.load_claim_source(unfrozen, "reports/s9r_recovery_mechanism_stats.csv")
    with pytest.raises(s9_claims.ClaimError, match="freeze"):
        s9_claims.build_pair_claim(
            src2, stats, holm, kind="mechanism", paper_location="t",
            evidence_status="confirmatory",
        )


@pytest.mark.criteria("11.16", "12.3", "12.5")
def test_derived_recovery_donor_claims_and_ledger_rules(tmp_path):
    run_dir = _make_run(tmp_path)
    source = s9_claims.load_claim_source(run_dir, "reports/s9r_recovery_mechanism_stats.csv")
    derived = s9_claims.build_derived_claim(
        source, claim_id="d1", paper_location="t", method_id="S9D-Recovery-Main",
        config_id="S9R_COMP_p030", row_filter="all", aggregation_rule="ratio",
        derivation_formula="restored/lost", numerator=3, denominator=4, n_defined=30,
        evidence_status="development-only",
    )
    assert derived["value"] == 0.75 and derived["claim_type"] == "derived"
    with pytest.raises(s9_claims.ClaimError, match="zero denominator"):
        s9_claims.build_derived_claim(
            source, claim_id="d2", paper_location="t", method_id="m", config_id="c",
            row_filter="", aggregation_rule="", derivation_formula="x", numerator=1,
            denominator=0, n_defined=1, evidence_status="development-only",
        )
    # Donor-count claims accept only the event-level donor CSV.
    with pytest.raises(s9_claims.ClaimError, match="donor_events"):
        s9_claims.build_donor_claim(
            source, claim_id="g", paper_location="t", value=1, method_id="m",
            config_id="c", evidence_status="development-only",
        )
    # Recovery claims: partial pooled is never confirmatory; full-cell needs completeness.
    summary_dir = tmp_path / "s"
    sdir = _make_run(summary_dir)
    _write_csv(
        sdir / "recovery" / "s9r_recovery_summary.csv",
        [{"config_id": "S9R_COMP_p030", "method": "S9D-Recovery-Main", "n_planned": 30,
          "n_raw": 30, "n_missing": 0, "n_defined": 28, "full_cell_complete": True,
          "mean_per_seed_recovery": 0.5, "pooled_recovery": 0.4,
          "pooled_recovery_available_rows": 0.41}],
        ["config_id", "method", "n_planned", "n_raw", "n_missing", "n_defined",
         "full_cell_complete", "mean_per_seed_recovery", "pooled_recovery",
         "pooled_recovery_available_rows"],
        {"run_id": "claims-run", "evidence_status": "development-only",
         **{k: v for k, v in _competitor_run_json().items() if k in ("recovery_addendum_sha256", "development_selection_record_sha256", "competitor_method_code_hashes")}},
    )
    src = s9_claims.load_claim_source(sdir, "recovery/s9r_recovery_summary.csv")
    summary_row = src.frame().iloc[0].to_dict()
    ids = set()
    for kind in ("mean_per_seed", "pooled_full_cell", "pooled_partial"):
        built = s9_claims.build_recovery_claim(
            src, summary_row, kind=kind, paper_location="t", evidence_status="development-only"
        )
        ids.add(built["claim_id"])
        assert built["n_planned"] == 30 and built["n_total"] == 30
    assert len(ids) == 3  # three separate claim ids
    with pytest.raises(s9_claims.ClaimError, match="descriptive"):
        s9_claims.build_recovery_claim(
            src, summary_row, kind="pooled_partial", paper_location="t",
            evidence_status="confirmatory",
        )
    # Ledger: duplicates and unknown columns are refused; a valid ledger gets a Manifest.
    ledger = tmp_path / "ledger" / "claims_ledger.csv"
    with pytest.raises(s9_claims.ClaimError, match="duplicated"):
        s9_claims.write_claims_ledger([derived, dict(derived)], ledger)
    written = s9_claims.write_claims_ledger(
        [derived], ledger, role="development",
        development_root=tmp_path / "ledger",
    )
    assert written.is_file()
    assert written.with_name("claims_ledger.manifest.json").is_file()
    assert list(pd.read_csv(written).columns) == list(S9_CLAIMS_COLUMNS)


@pytest.mark.criteria("12.6", "12.7", "12.8", "12.9")
def test_sensitivity_register_scalability_and_v3_labels():
    frame = s9_claims.build_sensitivity_register(RESULTS_V3)
    assert list(frame["factor"]) == list(s9_claims.SENSITIVITY_FACTORS)
    assert set(frame["factor"]) == {
        "density", "radius", "availability", "cancellation_timing", "arrival_rate",
        "correlated_cancellations", "real_geography", "spatial_clustering",
    }
    by = frame.set_index("factor")
    # Deferred clustering has no result file and is never filled in.
    assert by.loc["spatial_clustering", "result_file"] == "NOT FOUND"
    assert "deferred" in by.loc["spatial_clustering", "limitation"]
    assert "Haversine" in by.loc["real_geography", "limitation"]
    # v3 rows are exploratory, v3 evidence, and carry no invented effect.
    assert set(frame["evidence_version"]) == {"v3"}
    assert set(frame["evidence_status"]) == {"exploratory"}
    assert (frame["paired_effect"] == "").all() and (frame["ci_low"] == "").all()
    for name, row in by.iterrows():
        if row["result_file"] != "NOT FOUND":
            assert (RESULTS_V3 / row["result_file"]).is_file()
    # A changed S9 method cannot inherit v3 evidence, and an S9 row needs an interval or the label.
    s9_row = {"claim_id": "s", "factor": "density", "evidence_version": "S9",
              "evidence_status": "confirmatory"}
    with pytest.raises(s9_claims.ClaimError, match="paired effect"):
        s9_claims.build_sensitivity_register(RESULTS_V3, s9_rows=[s9_row])
    ok = s9_claims.build_sensitivity_register(
        RESULTS_V3, s9_rows=[{**s9_row, "evidence_status": "exploratory"}]
    )
    assert len(ok) == 9
    statement = s9_claims.scalability_statement(RESULTS_V3)
    assert "V3_Proposed is absent at 256,000 players" in statement
    assert "NOT FOUND / not measured" in statement


def _runtime_raw(seeds=range(1300, 1306)):
    rows = []
    for method, base in (("S9D-Recovery-Main", 0.5), ("S9D-Recovery-CPSAT", 2.0)):
        for seed in seeds:
            runtime = base + 0.01 * (seed % 5)
            rows.append({"config_id": "S9R_COMP_p030", "method": method, "seed": seed,
                         "runtime_s": runtime, "graph_build_s": 0.1,
                         "runtime_total_s": runtime + 0.1, "kept_moves": seed % 3})
    return pd.DataFrame(rows)


@pytest.mark.criteria("12.4", "12.8", "14.5")
def test_runtime_summary_keeps_timing_boundaries_and_reports_paired_bca_intervals():
    raw = _runtime_raw()
    summary = s9_claims.build_runtime_summary(
        raw, run_id="r", evidence_status="development-only",
        n_planned={"S9R_COMP_p030": 6},
    )
    assert summary["runtime_total_identity_ok"].all() and summary["complete_cell"].all()
    broken = raw.copy()
    broken.loc[0, "runtime_s"] = float("nan")  # missing runtime_s: never imputed
    flagged = s9_claims.build_runtime_summary(
        broken, run_id="r", evidence_status="development-only",
        n_planned={"S9R_COMP_p030": 6},
    ).set_index("method")
    assert bool(flagged.loc["S9D-Recovery-Main", "complete_cell"]) is False
    assert flagged.loc["S9D-Recovery-Main", "n_runtime_defined"] == 5
    report = s9_claims.build_paired_counter_report(
        raw, [("S9D-Recovery-Main", "S9D-Recovery-CPSAT")],
        run_id="r", evidence_status="development-only",
        metrics=("runtime_s", "kept_moves", "not_a_column"),
    ).set_index("metric")
    assert report.loc["runtime_s", "n_paired"] == 6
    assert report.loc["runtime_s", "mean_diff"] < 0  # main faster
    assert report.loc["runtime_s", "interval_method"] == "BCa"
    assert report.loc["runtime_s", "ci_low"] <= report.loc["runtime_s", "mean_diff"] <= report.loc["runtime_s", "ci_high"]
    assert report.loc["not_a_column", "undefined_reason"] == "metric_not_in_raw"
    tiny = s9_claims.build_paired_counter_report(
        raw[raw["seed"] == 1300], [("S9D-Recovery-Main", "S9D-Recovery-CPSAT")],
        run_id="r", evidence_status="development-only", metrics=("runtime_s",),
    )
    assert tiny.loc[0, "undefined_reason"] == "fewer_than_2_paired_seeds"
