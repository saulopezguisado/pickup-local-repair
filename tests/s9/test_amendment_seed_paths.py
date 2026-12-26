"""Amendment, seed-separation, and output-path guard tests (task 3).

These tests exercise the fail-closed governance guards with temporary copies
of the approved v1 artifact. They never create a v2, freeze record, access
record, or experiment output in the real repository.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from evaluation.s9 import paths as s9_paths
from evaluation.s9.amendment_guard import (
    AMENDMENT_V2_FILENAME,
    DEVELOPMENT_LOG_COLUMNS,
    DEVELOPMENT_LOG_FILENAME,
    EXPECTED_DIAGNOSTIC_ARMS,
    REQUIRED_V1_FIELDS,
    SPEC_DIR,
    V1_LOCK_FILENAME,
    AmendmentError,
    AmendmentMissingError,
    AmendmentMutationError,
    DevelopmentLogError,
    append_development_log,
    assert_config_matches_amendment,
    has_development_run,
    load_amendment_json,
    load_v1,
    read_development_log,
    require_confirmatory_amendment,
    require_development_amendment,
    validate_v1,
)
from evaluation.s9.config import (
    CONFIRMATORY_SEEDS,
    DEVELOPMENT_SEEDS,
    RECOVERY_SEEDS,
    S9_CONFIG_DIR,
    sha256_file,
)
from evaluation.s9.seed_guard import (
    ProtectedSeedError,
    SeedGuardError,
    SeedRoleError,
    assert_disjoint_seed_sets,
    seed_set_hash,
    validate_config_seed_list,
    validate_exact_seed_list,
)

ROOT = Path(__file__).resolve().parents[2]
V1_PATH = SPEC_DIR / "amendment.json"
STATS_HASH = sha256_file(S9_CONFIG_DIR / "stats.toml")


def _copy_v1(tmp_path: Path) -> Path:
    spec = tmp_path / "spec"
    spec.mkdir(parents=True, exist_ok=True)
    shutil.copy2(V1_PATH, spec / "amendment.json")
    return spec


def _v1_dict() -> dict:
    return json.loads(V1_PATH.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def _valid_v2(v1_sha256: str, **overrides: object) -> dict:
    payload = {
        "status": "approved",
        "approved_by": "Saul",
        "approval_date": "2026-12-03",
        "amendment_version": 2,
        "parent_amendment_sha256": v1_sha256,
        "selection_path": "candidate",
        "selected_method_id": "S9-V4-LS",
        "final_source_mask": ["free", "surplus"],
        "diagnostic_run_id": "dev-run-001",
        "diagnostic_complete": True,
        "all_zero_source_effect": False,
        "all_zero_source_effect_status": "measured",
        "all_zero_stop_rule_met": False,
        "novelty_decision": "not_required",
        "alternative_mechanism_approved": False,
        "config_hashes": {
            "evaluation/configs/s9/s9_development_diagnostics.toml": "a" * 64
        },
        "method_code_hashes": {"engine/methods/s9_v4_local_search.py": "b" * 64},
        "analysis_script_hashes": {"evaluation/s9/analyze_static.py": "c" * 64},
        "recovery_time_zero_static_id": "S9-Static-Main",
        "freeze_record_path": "evaluation/results_v4/freeze_record.json",
        "stats_config_hash": STATS_HASH,
    }
    payload.update(overrides)
    return payload


def _valid_freeze(v2_sha256: str, **overrides: object) -> dict:
    payload = {
        "selected_method_id": "S9-V4-LS",
        "pseudocode_version": "s9-v4-ls-v1",
        "code_git_commit": "a" * 40,
        "amendment_freeze_sha256": v2_sha256,
        "config_hashes": {"evaluation/configs/s9/s9_development_diagnostics.toml": "a" * 64},
        "method_code_hashes": {"engine/methods/s9_v4_local_search.py": "b" * 64},
        "analysis_script_hashes": {"evaluation/s9/analyze_static.py": "c" * 64},
        "exact_grid": ["50x5", "100x10", "200x20", "250x25", "300x30"],
        "primary_family": {"family_id": "S9_PRIMARY_STATIC", "n_tests": 2},
        "success_rule": {"mean": "strictly_positive", "holm_p": 0.05},
        "recovery_plan": {"config_ids": ["S9R_p020", "S9R_p030"]},
        "first_confirmatory_access_date": "2026-12-03",
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# v1 materialization and validation
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.5", "1.6", "2.1", "2.2", "2.3", "2.9")
def test_v1_is_materialized_approved_dated_and_complete():
    amendment = load_v1()
    data = amendment.data

    assert data["status"] == "approved"
    assert data["approved_by"] == "Saul"
    assert data["approval_date"] == "2026-12-03"
    assert data["amendment_version"] == 1
    assert data["d2_status"] == "saul_approved_not_advisor_endorsed"
    assert tuple(data["diagnostic_arms"]) == EXPECTED_DIAGNOSTIC_ARMS
    assert data["additive_reference_method"] == "S9-Diag-Add-all"
    assert data["development_seeds"] == {"start": 1300, "stop": 1329, "count": 30}
    assert data["confirmatory_seeds"] == {"start": 1400, "stop": 1499, "count": 100}
    assert data["recovery_seeds"] == {"start": 1500, "stop": 1699, "count": 200}
    assert data["primary_family"]["family_id"] == "S9_PRIMARY_STATIC"
    assert data["primary_family"]["n_tests"] == 2
    assert data["exact_keep_rule"]["confirmatory"]["min_required"] == 90
    assert data["exact_keep_rule"]["development"]["keep_rule"] == "none"
    assert data["recovery_reliability_gate"]["min_defined"] == 168
    assert data["p_roles"]["0.30"]["family_id"] == "S9_RECOVERY_PRIMARY"
    assert data["p_roles"]["0.20"]["role"] == "exploratory"
    assert data["development_output_dir"] == "evaluation/s9_development"
    assert data["confirmatory_output_dir"] == "evaluation/results_v4"
    assert data["d17_gate_preserved"] is True
    assert data["d31_comparator"] == "B3-repair"
    assert data["d37_determinism_rule"]["cross_process_hash_seeds"] == [1, 2, 3]
    assert data["d38_counter_scope"] == "timeout_or_worker_error"
    assert data["stats_config_hash"] == STATS_HASH
    assert data["all_zero_stop_rule_met"] == (
        "all_zero_source_effect AND NOT alternative_mechanism_approved"
    )
    assert amendment.sha256 == sha256_file(V1_PATH)


@pytest.mark.criteria("1.5", "1.8")
def test_no_freeze_or_access_artifact_is_created():
    # Approved v2 exists since task 22 (2026-12-06).  Before the task-23 freeze
    # no freeze record or access ledger may exist.  After the freeze (written
    # once, after clean commit C) the record must be valid and name v2, and an
    # access ledger may exist only beside it, naming that record's hash.
    freeze = s9_paths.RESULTS_V4_DIR / "freeze_record.json"
    access = s9_paths.RESULTS_V4_DIR / "confirmatory_access.json"
    if not freeze.exists():
        assert not access.exists()
        return
    record = json.loads(freeze.read_text(encoding="utf-8"))
    assert record["amendment_freeze_sha256"] == amendment_sha256(
        SPEC_DIR / AMENDMENT_V2_FILENAME
    )
    assert "freeze_record_sha256" not in record
    if access.exists():
        ledger = json.loads(access.read_text(encoding="utf-8"))
        assert ledger["freeze_record_sha256"] == amendment_sha256(freeze)


@pytest.mark.criteria("1.5", "1.8")
def test_missing_v1_refuses_before_any_development_write(tmp_path):
    dev = tmp_path / "s9_development"
    with pytest.raises(AmendmentMissingError, match="v1 development amendment"):
        require_development_amendment(
            spec_dir=tmp_path / "empty-spec",
            development_dir=dev,
            run_id="dev-001",
        )
    assert not dev.exists()
    assert not (dev / V1_LOCK_FILENAME).exists()


@pytest.mark.criteria("1.5")
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "draft"),
        ("approved_by", "Mallory"),
        ("approval_date", "not-a-date"),
        ("amendment_version", 2),
        ("d2_status", "advisor_endorsed"),
    ],
)
def test_v1_requires_approval_date_and_d2_status(field, value):
    data = _v1_dict()
    data[field] = value
    with pytest.raises(AmendmentError):
        validate_v1(data)


@pytest.mark.criteria("1.5")
def test_v1_requires_an_iso_approval_date():
    data = _v1_dict()
    del data["approval_date"]
    with pytest.raises(AmendmentError, match="approval_date"):
        validate_v1(data)


@pytest.mark.criteria("1.5")
@pytest.mark.parametrize("field", REQUIRED_V1_FIELDS)
def test_v1_missing_any_required_field_is_refused(field):
    data = _v1_dict()
    del data[field]
    with pytest.raises(AmendmentError, match=field):
        validate_v1(data)


@pytest.mark.criteria("1.5", "4.1")
def test_v1_rejects_missing_pair_arms_and_source_rules():
    data = _v1_dict()
    data["diagnostic_arms"].remove("S9-Diag-Add-free_surplus")
    with pytest.raises(AmendmentError, match="diagnostic_arms"):
        validate_v1(data)

    data = _v1_dict()
    del data["source_selection_rule"]["pair_arm_min_synergy_donor_macro"]
    with pytest.raises(AmendmentError, match="pair_arm_min_synergy"):
        validate_v1(data)

    data = _v1_dict()
    del data["source_selection_rule"]["single_source_marginal_effect_mask"]
    with pytest.raises(AmendmentError, match="single_source_marginal"):
        validate_v1(data)


@pytest.mark.criteria("1.5")
def test_v1_contains_rules_not_measured_outcomes():
    data = _v1_dict()
    data["selected_method_id"] = "S9-V4-LS"
    with pytest.raises(AmendmentError, match="rules, not the outcome"):
        validate_v1(data)


# ---------------------------------------------------------------------------
# v1 immutability and development log
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.5", "2.5")
def test_v1_is_immutable_after_first_development_run(tmp_path):
    spec = _copy_v1(tmp_path)
    dev = tmp_path / "s9_development"

    first = require_development_amendment(
        spec_dir=spec, development_dir=dev, run_id="dev-001"
    )
    assert (dev / V1_LOCK_FILENAME).is_file()

    mutated = dict(first.data)
    mutated["notes"] = "post-lock edit that changes the file hash"
    _write_json(spec / "amendment.json", mutated)

    with pytest.raises(AmendmentMutationError, match="immutable|changed"):
        require_development_amendment(
            spec_dir=spec, development_dir=dev, run_id="dev-002"
        )


@pytest.mark.criteria("2.5")
def test_development_log_is_append_only_and_records_unsuccessful_variants(tmp_path):
    log_path = tmp_path / DEVELOPMENT_LOG_FILENAME

    append_development_log(
        path=log_path,
        run_id="dev-001",
        stage="diagnostic",
        method_id="S9-Diag-Add-free",
        method_version="s9-v1",
        config_id="S9D_STATIC_500x10",
        seed_range=(1300, 1329),
        result_file="evaluation/s9_development/runs/dev-001/static/s9d_static_raw.csv",
        outcome="unsuccessful",
        failure_or_null_summary="zero mean paired difference",
        notes="null variant retained",
    )
    append_development_log(
        path=log_path,
        run_id="dev-001",
        stage="diagnostic",
        method_id="S9-Diag-Add-surplus",
        config_id="S9D_STATIC_500x10",
        seed_range=(1300, 1329),
        outcome="failed",
        failure_or_null_summary="worker timeout",
    )
    append_development_log(
        path=log_path,
        run_id="v3-evidence-001",
        stage="v3_evidence",
        method_id="Proposed",
        config_id="E1_small",
        seed_range=(1000, 1099),
        source_file_inspected="evaluation/results/e1_agg.csv",
        outcome="read_only",
        notes="v3 evidence only; not an S9 tuning input",
    )

    rows = read_development_log(log_path)
    assert len(rows) == 3
    assert tuple(rows[0]) == DEVELOPMENT_LOG_COLUMNS
    assert rows[0]["seed_range"] == "1300-1329"
    assert rows[0]["outcome"] == "unsuccessful"
    assert rows[1]["outcome"] == "failed"
    assert rows[2]["stage"] == "v3_evidence"
    assert rows[2]["source_file_inspected"] == "evaluation/results/e1_agg.csv"

    append_development_log(
        path=log_path,
        run_id="dev-002",
        stage="diagnostic",
        method_id="S9-Diag-Add-none",
        config_id="S9D_STATIC_250x25",
        seed_range=(1300, 1329),
        outcome="null",
    )
    assert len(read_development_log(log_path)) == 4
    assert read_development_log(log_path)[0]["notes"] == "null variant retained"


@pytest.mark.criteria("2.5")
def test_development_log_rejects_bad_schema_and_v3_evidence_without_source(tmp_path):
    log_path = tmp_path / DEVELOPMENT_LOG_FILENAME
    with pytest.raises(DevelopmentLogError, match="source_file_inspected"):
        append_development_log(
            path=log_path,
            run_id="v3-evidence-001",
            stage="v3_evidence",
            method_id="Proposed",
            config_id="E1",
            outcome="read_only",
        )
    assert not log_path.exists()

    log_path.write_text("wrong,header\n", encoding="utf-8")
    with pytest.raises(DevelopmentLogError, match="schema"):
        append_development_log(
            path=log_path,
            run_id="dev-001",
            stage="diagnostic",
            method_id="S9-Diag-Add-none",
            config_id="S9D_STATIC_500x10",
            outcome="null",
        )


@pytest.mark.criteria("2.5")
def test_v3_evidence_log_does_not_count_as_development_run(tmp_path):
    dev = tmp_path / "s9_development"
    append_development_log(
        path=dev / DEVELOPMENT_LOG_FILENAME,
        run_id="v3-evidence-001",
        stage="v3_evidence",
        method_id="Proposed",
        config_id="E1",
        source_file_inspected="evaluation/results/e1_agg.csv",
        outcome="read_only",
    )
    assert not has_development_run(dev)


# ---------------------------------------------------------------------------
# Seed separation and exact configured lists
# ---------------------------------------------------------------------------
@pytest.mark.criteria("2.1", "2.2", "2.3", "2.9")
def test_seed_roles_are_disjoint_and_exact():
    assert assert_disjoint_seed_sets()
    assert validate_exact_seed_list(DEVELOPMENT_SEEDS, "development") == DEVELOPMENT_SEEDS
    assert validate_exact_seed_list(CONFIRMATORY_SEEDS, "confirmatory") == CONFIRMATORY_SEEDS
    assert validate_exact_seed_list(RECOVERY_SEEDS, "recovery") == RECOVERY_SEEDS

    with pytest.raises(SeedRoleError, match="exact development list"):
        validate_exact_seed_list(DEVELOPMENT_SEEDS[:-1], "development")
    with pytest.raises(SeedRoleError, match="exact development list"):
        validate_exact_seed_list((*DEVELOPMENT_SEEDS, 1330), "development")
    reordered = (DEVELOPMENT_SEEDS[1], DEVELOPMENT_SEEDS[0], *DEVELOPMENT_SEEDS[2:])
    with pytest.raises(SeedRoleError, match="wrong order"):
        validate_exact_seed_list(reordered, "development")


@pytest.mark.criteria("2.3", "2.4")
@pytest.mark.parametrize("seed", [1000, 1029, 1099, 1100, 1200, 1299])
def test_protected_v3_seeds_are_rejected(seed):
    with pytest.raises(ProtectedSeedError, match="protected v3"):
        validate_exact_seed_list((seed,), "development")
    with pytest.raises(ProtectedSeedError, match="protected v3"):
        validate_exact_seed_list((seed,), "confirmatory")


@pytest.mark.criteria("2.4")
def test_role_cross_use_is_rejected():
    with pytest.raises(SeedRoleError, match="exact development list"):
        validate_exact_seed_list(CONFIRMATORY_SEEDS, "development")
    with pytest.raises(SeedRoleError, match="exact recovery list"):
        validate_exact_seed_list(CONFIRMATORY_SEEDS, "recovery")
    with pytest.raises(SeedGuardError):
        validate_exact_seed_list(DEVELOPMENT_SEEDS, "not-a-role")


@pytest.mark.criteria("2.4", "2.7")
def test_config_seed_list_must_match_role_and_amendment():
    amendment = load_v1()
    config = {
        "config_id": "S9D_STATIC_500x10",
        "seeds": DEVELOPMENT_SEEDS,
        "seed_role": "development",
        "stats_sha256": STATS_HASH,
        "output_dir": "evaluation/s9_development",
    }
    assert validate_config_seed_list(config, amendment=amendment.data)
    assert assert_config_matches_amendment(config, amendment)

    bad = dict(config, seeds=DEVELOPMENT_SEEDS[:-1])
    with pytest.raises(SeedRoleError):
        validate_config_seed_list(bad, amendment=amendment.data)
    with pytest.raises(AmendmentError, match="seed list"):
        assert_config_matches_amendment(bad, amendment)

    bad_root = dict(config, output_dir="evaluation/results_v4")
    with pytest.raises(AmendmentError, match="output root"):
        assert_config_matches_amendment(bad_root, amendment)

    bad_stats = dict(config, stats_sha256="0" * 64)
    with pytest.raises(AmendmentError, match="statistics hash"):
        assert_config_matches_amendment(bad_stats, amendment)


# ---------------------------------------------------------------------------
# Output roots, symlinks, and run directories
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.7", "13.3")
def test_output_roots_are_development_or_results_v4_only(tmp_path):
    dev = tmp_path / "s9_development"
    v4 = tmp_path / "results_v4"
    v3 = tmp_path / "results"

    dev_file = s9_paths.assert_output_path(
        dev / "runs" / "r1" / "raw.csv",
        role="diagnostic",
        development_root=dev,
        confirmatory_root=v4,
        protected_v3_roots=(v3,),
    )
    assert dev_file == (dev / "runs" / "r1" / "raw.csv").resolve()

    with pytest.raises(s9_paths.S9PathError, match="development output"):
        s9_paths.assert_output_path(
            v4 / "raw.csv",
            role="development",
            development_root=dev,
            confirmatory_root=v4,
            protected_v3_roots=(v3,),
        )
    with pytest.raises(s9_paths.S9PathError, match="confirmatory output"):
        s9_paths.assert_output_path(
            dev / "raw.csv",
            role="recovery",
            development_root=dev,
            confirmatory_root=v4,
            protected_v3_roots=(v3,),
        )
    with pytest.raises(s9_paths.S9PathError, match="frozen v3"):
        s9_paths.assert_output_path(
            v3 / "s9_raw.csv",
            role="confirmatory",
            development_root=dev,
            confirmatory_root=v4,
            protected_v3_roots=(v3,),
        )


@pytest.mark.criteria("1.7", "13.3")
def test_symlink_escape_is_refused(tmp_path):
    dev = tmp_path / "s9_development"
    outside = tmp_path / "outside"
    dev.mkdir()
    outside.mkdir()
    (dev / "escape").symlink_to(outside, target_is_directory=True)

    with pytest.raises(s9_paths.S9PathError, match="development output"):
        s9_paths.assert_output_path(
            dev / "escape" / "raw.csv",
            role="development",
            development_root=dev,
            confirmatory_root=tmp_path / "results_v4",
        )

    v3 = tmp_path / "results"
    v3.mkdir()
    (dev / "v3-link").symlink_to(v3, target_is_directory=True)
    with pytest.raises(s9_paths.S9PathError, match="frozen v3"):
        s9_paths.assert_output_path(
            dev / "v3-link" / "raw.csv",
            role="development",
            development_root=dev,
            confirmatory_root=tmp_path / "results_v4",
            protected_v3_roots=(v3,),
        )


@pytest.mark.criteria("1.7")
def test_run_directories_are_unique_and_traversal_safe(tmp_path):
    dev = tmp_path / "s9_development"
    run_dir = s9_paths.create_run_dir(
        "dev-001", role="diagnostic", development_root=dev
    )
    assert run_dir.is_dir()
    with pytest.raises(s9_paths.S9PathError, match="already exists"):
        s9_paths.create_run_dir(
            "dev-001", role="diagnostic", development_root=dev
        )
    for bad in ("", "../escape", "a/b", "..", "ok..bad"):
        with pytest.raises(s9_paths.S9PathError):
            s9_paths.create_run_dir(
                bad, role="diagnostic", development_root=dev
            )


# ---------------------------------------------------------------------------
# v2 / freeze requirement
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.5", "2.2", "13.10")
def test_confirmation_requires_v2_then_freeze(tmp_path):
    spec = _copy_v1(tmp_path)
    v4 = tmp_path / "results_v4"

    with pytest.raises(AmendmentMissingError, match="v2 freeze amendment"):
        require_confirmatory_amendment(
            spec_dir=spec, results_dir=v4, require_recovery_addendum=False
        )

    v1 = load_v1(spec_dir=spec)
    _write_json(spec / AMENDMENT_V2_FILENAME, _valid_v2(v1.sha256))
    with pytest.raises(Exception, match="freeze record is missing"):
        require_confirmatory_amendment(
            spec_dir=spec, results_dir=v4, require_recovery_addendum=False
        )


@pytest.mark.criteria("2.2", "2.7")
def test_confirmation_rejects_v2_parent_mismatch(tmp_path):
    spec = _copy_v1(tmp_path)
    _write_json(spec / AMENDMENT_V2_FILENAME, _valid_v2("0" * 64))
    with pytest.raises(AmendmentMutationError, match="parent_amendment_sha256"):
        require_confirmatory_amendment(
            spec_dir=spec,
            results_dir=tmp_path / "results_v4",
            require_recovery_addendum=False,
        )


@pytest.mark.criteria("2.2", "2.7", "13.10")
def test_confirmation_accepts_matching_v2_and_freeze_and_rejects_v2_edit(tmp_path):
    spec = _copy_v1(tmp_path)
    v4 = tmp_path / "results_v4"
    v1 = load_v1(spec_dir=spec)
    v2 = _valid_v2(v1.sha256)
    v2_path = _write_json(spec / AMENDMENT_V2_FILENAME, v2)
    v2_sha = sha256_file(v2_path)
    _write_json(v4 / "freeze_record.json", _valid_freeze(v2_sha))

    bundle = require_confirmatory_amendment(
        spec_dir=spec, results_dir=v4, require_recovery_addendum=False
    )
    assert bundle.v1_sha256 == v1.sha256
    assert bundle.v2_sha256 == v2_sha
    assert bundle.freeze_record_sha256 == sha256_file(v4 / "freeze_record.json")
    assert bundle.amendment_ancestor_sha256 == v1.sha256

    # A post-freeze v2 edit is refused even if the edited v2 is internally valid.
    edited = dict(v2)
    edited["analysis_note"] = "post-freeze edit"
    _write_json(v2_path, edited)
    with pytest.raises(AmendmentMutationError, match="does not name"):
        require_confirmatory_amendment(
            spec_dir=spec, results_dir=v4, require_recovery_addendum=False
        )


@pytest.mark.criteria("5.6", "5.7")
def test_confirmation_refuses_all_zero_stop_and_pending_novelty(tmp_path):
    spec = _copy_v1(tmp_path)
    v4 = tmp_path / "results_v4"
    v1 = load_v1(spec_dir=spec)

    stopped = _valid_v2(
        v1.sha256,
        all_zero_source_effect=True,
        all_zero_stop_rule_met=True,
    )
    stopped_path = _write_json(spec / AMENDMENT_V2_FILENAME, stopped)
    _write_json(v4 / "freeze_record.json", _valid_freeze(sha256_file(stopped_path)))
    with pytest.raises(AmendmentError, match="all_zero_stop_rule_met"):
        require_confirmatory_amendment(
            spec_dir=spec, results_dir=v4, require_recovery_addendum=False
        )

    pending = _valid_v2(v1.sha256, novelty_decision="pending")
    pending_path = _write_json(spec / AMENDMENT_V2_FILENAME, pending)
    _write_json(v4 / "freeze_record.json", _valid_freeze(sha256_file(pending_path)))
    with pytest.raises(AmendmentError, match="novelty_decision"):
        require_confirmatory_amendment(
            spec_dir=spec, results_dir=v4, require_recovery_addendum=False
        )


@pytest.mark.criteria("2.2")
def test_seed_set_hash_is_canonical_and_order_independent():
    assert seed_set_hash([1301, 1300]) == seed_set_hash([1300, 1301])
    assert seed_set_hash([1300, 1301]) != seed_set_hash([1300, 1302])


# ---------------------------------------------------------------------------
# Recovery-competitor addendum (task 16): draft, schema, chain, and guards
# ---------------------------------------------------------------------------
from evaluation.s9.amendment_guard import (  # noqa: E402
    RECOVERY_ADDENDUM_FILENAME,
    ROLLING_SELECTION_FILENAME,
    AmendmentValidationError,
    assert_development_selection_matches,
    assert_no_development_only_ids,
    assert_recovery_config_matches_addendum,
    assert_rolling_selection_ready,
    assert_single_addendum,
    config_requires_recovery_addendum,
    load_recovery_addendum_draft,
    recovery_addendum_filename,
    require_competitor_development_amendment,
    require_recovery_addendum,
    rolling_constants_sha256,
    validate_recovery_addendum,
)
from evaluation.s9.config import (  # noqa: E402
    RECOVERY_DEV_COMPETITOR_IDS,
    RECOVERY_FINAL_COMPETITOR_IDS,
    ROLLING_GRID_METHOD_IDS,
)

DRAFT_PATH = SPEC_DIR / RECOVERY_ADDENDUM_FILENAME
V1_SHA = sha256_file(V1_PATH)
_CONFIG_PATHS = (
    "evaluation/configs/s9/s9_development_recovery_competitors.toml",
    "evaluation/configs/s9/s9_recovery_rolling_tuning.toml",
    "evaluation/configs/s9/s9_recovery_final.toml",
)


def _draft_dict() -> dict:
    """The addendum content reverted to its pre-approval (draft) state.

    Task 18 approved the real file; the draft-state tests keep exercising the
    draft rules on this reverted copy, never on the approved file itself.
    """
    data = json.loads(DRAFT_PATH.read_text(encoding="utf-8"))
    data.update(status="draft", approved_by=None, approval_date=None, active=False)
    data.pop("approval_note", None)
    data["draft_note"] = "DRAFT. Not approved. Refuses every dependent run."
    data["recovery_config_sha256"] = {key: None for key in data["recovery_config_sha256"]}
    return data


def _approved_dict(version: int = 1, prior: Path | None = None) -> dict:
    data = _draft_dict()
    data["status"] = "approved"
    data["approved_by"] = "Saul"
    data["approval_date"] = "2026-12-06"
    data["active"] = True
    data["amendment_version"] = version
    data["recovery_config_sha256"] = {
        path: f"{index + 1:x}" * 64 for index, path in enumerate(_CONFIG_PATHS)
    }
    if prior is not None:
        data["supersedes_path"] = f".kiro/specs/x/{prior.name}"
        data["supersedes_sha256"] = sha256_file(prior)
    return data


def _write_addendum(spec: Path, data: dict, version: int = 1) -> Path:
    return _write_json(spec / recovery_addendum_filename(version), data)


def _spec_with_approved(tmp_path: Path) -> tuple[Path, Path]:
    spec = _copy_v1(tmp_path)
    path = _write_addendum(spec, _approved_dict())
    return spec, path


@pytest.mark.criteria("1.11", "1.12", "1.15")
def test_draft_addendum_is_valid_structure_but_not_approved(tmp_path):
    assert DRAFT_PATH.is_file()
    data = _draft_dict()
    assert data["status"] != "approved"
    assert data["approved_by"] is None and data["approval_date"] is None
    assert data["active"] is False
    assert data["parent_amendment_sha256"] == V1_SHA
    draft_file = tmp_path / "amendment_recovery.json"
    draft_file.write_text(json.dumps(data), encoding="utf-8")
    draft = load_recovery_addendum_draft(draft_file, v1_sha256=V1_SHA)
    assert draft.version == 1
    with pytest.raises(AmendmentValidationError, match="not 'approved'"):
        validate_recovery_addendum(data, v1_sha256=V1_SHA)
    # A draft has no config hashes; task 18 fills them only at approval.
    assert all(value is None for value in data["recovery_config_sha256"].values())


@pytest.mark.criteria("1.12", "11.16", "11.17", "11.19", "11.20", "11.26")
def test_draft_addendum_records_required_content():
    data = _draft_dict()
    methods = {m["mechanism_class"]: m for m in data["competitor_methods"]}
    assert list(methods) == ["LQ-Greedy", "CPSAT", "Rolling"]
    assert [m["final_method_id"] for m in methods.values()] == list(
        RECOVERY_FINAL_COMPETITOR_IDS
    )
    assert [m["development_method_id"] for m in methods.values()] == list(
        RECOVERY_DEV_COMPETITOR_IDS
    )
    record = data["development_selection_record"]
    assert record["sha256"] == sha256_file(ROOT / record["path"])
    for method in methods.values():
        assert method["development_time_zero_method_id"] == "S9-V4-LS"
        assert method["development_time_zero_static_target"] == "s9_v4_local_search:match"
        assert method["final_time_zero_static_id"] == "S9-Static-Main"
        assert method["method_role"] == "mechanism_competitor"
        assert method["required_regression_tests"]
    assert methods["LQ-Greedy"]["parameters"] == {}
    assert methods["CPSAT"]["parameters"]["cpsat_max_time_s"] == 60.0
    assert methods["CPSAT"]["parameters"]["parent_config_sha256"] == sha256_file(
        ROOT / "evaluation" / "configs" / "baseline.toml"
    )
    grid = data["parameter_selection"]
    assert grid["rolling_grid_method_ids"] == list(ROLLING_GRID_METHOD_IDS)
    assert grid["development_seed_subset"] == "1300-1309"
    assert grid["tie_break"] == ["lower mean runtime_s", "smaller H", "smaller Delta"]
    pairs = [["S9-Recovery-Main", fid] for fid in RECOVERY_FINAL_COMPETITOR_IDS]
    assert data["families"]["S9_RECOVERY_MECHANISM"]["ordered_pairs"] == pairs
    assert data["families"]["S9_RECOVERY_RUNTIME"]["ordered_pairs"] == pairs
    # Ramjattan stays excluded with a pointer to the register entry, no id.
    assert data["excluded_competitor_classes"][0]["source_register_entry"] == "X01"
    assert "S9-Recovery-Ramjattan" not in json.dumps(data["competitor_methods"])
    # No protected or confirmatory seed appears anywhere in the draft.
    assert not any(token in json.dumps(data) for token in ("1400-", "1500-", "1699"))


@pytest.mark.criteria("1.11", "1.14", "1.15", "2.10")
def test_real_draft_cannot_authorize_and_nothing_is_written(tmp_path):
    spec = tmp_path / "spec"
    spec.mkdir()
    shutil.copy2(V1_PATH, spec / "amendment.json")
    (spec / RECOVERY_ADDENDUM_FILENAME).write_text(
        json.dumps(_draft_dict()), encoding="utf-8"
    )
    dev = tmp_path / "s9_development"
    draft_sha = sha256_file(spec / RECOVERY_ADDENDUM_FILENAME)
    with pytest.raises(AmendmentValidationError, match="draft"):
        require_competitor_development_amendment(
            addendum_path=RECOVERY_ADDENDUM_FILENAME,
            addendum_sha256=draft_sha,
            spec_dir=spec,
            development_dir=dev,
            run_id="s9d-test",
            lock=True,
        )
    assert not dev.exists(), "a refused run must not write the v1 lock"
    with pytest.raises(AmendmentValidationError, match="draft"):
        require_recovery_addendum(
            v1_sha256=V1_SHA,
            addendum_path=RECOVERY_ADDENDUM_FILENAME,
            addendum_sha256=draft_sha,
            spec_dir=spec,
        )
    # The repository holds approved v1 (task 18) and, once Saul approved it on
    # 2026-12-06, approved superseding v2 (task 19).
    assert sorted(p.name for p in SPEC_DIR.glob("amendment_recovery*.json")) in (
        [RECOVERY_ADDENDUM_FILENAME],
        [RECOVERY_ADDENDUM_FILENAME, "amendment_recovery_v2.json"],
    )
    v2_draft = SPEC_DIR / "amendment_recovery_v2.json"
    if v2_draft.exists():
        data = json.loads(v2_draft.read_text(encoding="utf-8"))
        assert data["status"] == "approved"
        assert data["approved_by"] == "Saul" and data["approval_date"] == "2026-12-06"
        assert data["active"] is True


@pytest.mark.criteria("1.12", "1.13", "1.14")
def test_approved_addendum_is_accepted_and_missing_hash_or_file_refused(tmp_path):
    spec, path = _spec_with_approved(tmp_path)
    sha = sha256_file(path)
    addendum = require_recovery_addendum(
        v1_sha256=V1_SHA,
        addendum_path=path.name,
        addendum_sha256=sha,
        spec_dir=spec,
    )
    assert addendum.sha256 == sha and addendum.version == 1

    with pytest.raises(AmendmentMissingError, match="path and SHA-256"):
        require_recovery_addendum(
            v1_sha256=V1_SHA, addendum_path=path.name, addendum_sha256=None, spec_dir=spec
        )
    with pytest.raises(AmendmentMissingError, match="missing"):
        require_recovery_addendum(
            v1_sha256=V1_SHA,
            addendum_path="amendment_recovery_v2.json",
            addendum_sha256=sha,
            spec_dir=spec,
        )
    with pytest.raises(AmendmentMutationError, match="SHA-256 differs"):
        require_recovery_addendum(
            v1_sha256=V1_SHA,
            addendum_path=path.name,
            addendum_sha256="f" * 64,
            spec_dir=spec,
        )


@pytest.mark.criteria("1.13", "1.14")
def test_mutated_or_wrong_parent_addendum_is_refused(tmp_path):
    spec, path = _spec_with_approved(tmp_path)
    original = sha256_file(path)
    mutated = json.loads(path.read_text(encoding="utf-8"))
    mutated["analysis_version"] = "s9-v1-edited"
    _write_json(path, mutated)
    with pytest.raises(AmendmentMutationError, match="SHA-256 differs"):
        require_recovery_addendum(
            v1_sha256=V1_SHA, addendum_path=path.name, addendum_sha256=original, spec_dir=spec
        )

    wrong_parent = _approved_dict()
    wrong_parent["parent_amendment_sha256"] = "0" * 64
    _write_json(path, wrong_parent)
    with pytest.raises(AmendmentMutationError, match="parent_amendment_sha256"):
        require_recovery_addendum(
            v1_sha256=V1_SHA,
            addendum_path=path.name,
            addendum_sha256=sha256_file(path),
            spec_dir=spec,
        )


@pytest.mark.criteria("1.12", "1.13")
@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["competitor_methods"].pop(), "canonical order"),
        (lambda d: d["families"]["S9_RECOVERY_RUNTIME"]["ordered_pairs"].pop(), "ordered_pairs"),
        (lambda d: d["families"].pop("S9_RECOVERY_RUNTIME"), "exactly"),
        (lambda d: d["recovery_config_sha256"].update({_CONFIG_PATHS[0]: None}), "SHA-256|hex"),
        (lambda d: d.update(supplement_statement="replaces v1"), "supplements"),
        (lambda d: d["parameter_selection"].update(development_seed_subset="1300-1329"), "1300-1309"),
        (lambda d: d["competitor_methods"][0]["parameters"].update(k=1), "no tunable"),
        (lambda d: d["competitor_methods"][2].pop("parameter_selection_grid"), "grid"),
        (lambda d: d.update(excluded_competitor_classes=[]), "Ramjattan"),
        (lambda d: d.update(active=False), "active"),
        (lambda d: d.update(approved_by="Someone"), "approved_by"),
    ],
)
def test_incomplete_or_wrong_addendum_is_refused(mutate, message):
    data = _approved_dict()
    mutate(data)
    with pytest.raises(AmendmentValidationError, match=message):
        validate_recovery_addendum(data, v1_sha256=V1_SHA)


@pytest.mark.criteria("1.13", "1.14")
def test_supersession_chain_requires_terminal_member_and_exact_prior(tmp_path):
    spec, first = _spec_with_approved(tmp_path)
    first_sha = sha256_file(first)
    second = _write_addendum(spec, _approved_dict(2, prior=first), version=2)
    second_sha = sha256_file(second)

    # The prior file is untouched and is now non-terminal.
    assert sha256_file(first) == first_sha
    with pytest.raises(AmendmentValidationError, match="not the terminal"):
        require_recovery_addendum(
            v1_sha256=V1_SHA, addendum_path=first.name, addendum_sha256=first_sha, spec_dir=spec
        )
    active = require_recovery_addendum(
        v1_sha256=V1_SHA, addendum_path=second.name, addendum_sha256=second_sha, spec_dir=spec
    )
    assert active.version == 2

    # A superseding file that names a different prior hash breaks the chain.
    broken = _approved_dict(2, prior=first)
    broken["supersedes_sha256"] = "9" * 64
    _write_json(second, broken)
    with pytest.raises(AmendmentMutationError, match="exact prior addendum"):
        require_recovery_addendum(
            v1_sha256=V1_SHA,
            addendum_path=second.name,
            addendum_sha256=sha256_file(second),
            spec_dir=spec,
        )

    # A superseding draft is never a chain member; the approved first stays terminal.
    draft = _approved_dict(2, prior=first)
    draft["status"] = "draft"
    _write_json(second, draft)
    assert (
        require_recovery_addendum(
            v1_sha256=V1_SHA, addendum_path=first.name, addendum_sha256=first_sha, spec_dir=spec
        ).sha256
        == first_sha
    )


@pytest.mark.criteria("1.14")
def test_mixed_addenda_are_refused(tmp_path):
    spec, first = _spec_with_approved(tmp_path)
    second = _write_addendum(spec, _approved_dict(2, prior=first), version=2)
    refs = [
        (first.name, sha256_file(first)),
        (second.name, sha256_file(second)),
    ]
    with pytest.raises(AmendmentValidationError, match="mixes recovery addenda"):
        assert_single_addendum(refs)
    with pytest.raises(AmendmentValidationError, match="mixes recovery addenda"):
        require_competitor_development_amendment(
            addendum_path=second.name,
            addendum_sha256=sha256_file(second),
            addendum_refs=[refs[0]],
            spec_dir=spec,
            development_dir=tmp_path / "dev",
        )
    assert not (tmp_path / "dev").exists()
    with pytest.raises(AmendmentMissingError):
        assert_single_addendum([])


@pytest.mark.criteria("1.14", "13.10")
def test_historical_v1_only_development_remains_valid_without_addendum(tmp_path):
    spec = _copy_v1(tmp_path)
    dev = tmp_path / "dev"
    amendment = require_development_amendment(
        spec_dir=spec, development_dir=dev, run_id="s9d-historical"
    )
    assert amendment.version == 1
    assert (dev / V1_LOCK_FILENAME).is_file()
    assert not config_requires_recovery_addendum(
        ["S9R_p020", "S9R_p030"],
        ["B1", "B2", "B3", "B4", "S9-Recovery-Main", "Proposed"],
    )
    assert not config_requires_recovery_addendum(
        ["S9D_CAND_500x10"], ["S9-V4-LS", "S9-B3-repair"]
    )
    # A competitor-inclusive config is never treated as historical.
    assert config_requires_recovery_addendum(["S9R_COMP_p030"], ["B1"])
    assert config_requires_recovery_addendum(
        ["S9R_p030"], ["S9-Recovery-Main", "S9-Recovery-CPSAT"]
    )
    assert config_requires_recovery_addendum(["S9R_p030"], [ROLLING_GRID_METHOD_IDS[0]])
    # Approving an addendum later does not change the v1 lock.
    path = _write_addendum(spec, _approved_dict())
    require_competitor_development_amendment(
        addendum_path=path.name,
        addendum_sha256=sha256_file(path),
        spec_dir=spec,
        development_dir=dev,
    )
    assert load_amendment_json(dev / V1_LOCK_FILENAME)["amendment_sha256"] == V1_SHA


@pytest.mark.criteria("11.18", "11.19", "11.26")
def test_competitor_config_ids_methods_and_hashes_are_checked_against_addendum(tmp_path):
    spec, path = _spec_with_approved(tmp_path)
    addendum = require_recovery_addendum(
        v1_sha256=V1_SHA,
        addendum_path=path.name,
        addendum_sha256=sha256_file(path),
        spec_dir=spec,
    )
    data = addendum.data
    dev_methods = ["B1", "B2", "B3", "B4", "Proposed", "S9D-Recovery-Main", *RECOVERY_DEV_COMPETITOR_IDS]
    assert (
        assert_recovery_config_matches_addendum(
            addendum,
            config_ids=["S9R_COMP_p020", "S9R_COMP_p030"],
            method_ids=dev_methods,
            config_path=_CONFIG_PATHS[0],
            config_sha256=data["recovery_config_sha256"][_CONFIG_PATHS[0]],
        )
        == "development"
    )
    assert (
        assert_recovery_config_matches_addendum(
            addendum,
            config_ids=["S9R_TUNE_p030"],
            method_ids=list(ROLLING_GRID_METHOD_IDS),
        )
        == "rolling_tuning"
    )
    final_methods = ["B1", "S9-Recovery-Main", *RECOVERY_FINAL_COMPETITOR_IDS]
    assert (
        assert_recovery_config_matches_addendum(
            addendum, config_ids=["S9R_FINAL_p030"], method_ids=final_methods
        )
        == "final"
    )

    def refused(**kwargs):
        with pytest.raises(AmendmentError):
            assert_recovery_config_matches_addendum(addendum, **kwargs)

    # Final id or grid id inside a competitor development config.
    refused(config_ids=["S9R_COMP_p030"], method_ids=[*dev_methods, "S9-Recovery-CPSAT"])
    refused(config_ids=["S9R_COMP_p030"], method_ids=[*dev_methods, ROLLING_GRID_METHOD_IDS[0]])
    # Tuning config must be exactly the nine grid ids.
    refused(config_ids=["S9R_TUNE_p030"], method_ids=[*ROLLING_GRID_METHOD_IDS, "B1"])
    refused(config_ids=["S9R_TUNE_p030"], method_ids=list(ROLLING_GRID_METHOD_IDS[:8]))
    # Final configs reject development-only ids and need every final competitor.
    refused(config_ids=["S9R_FINAL_p030"], method_ids=[*final_methods, "S9D-Recovery-Main"])
    refused(config_ids=["S9R_FINAL_p030"], method_ids=["B1", "S9-Recovery-Main"])
    # Historical v1-only ids cannot carry competitors.
    refused(config_ids=["S9R_p030"], method_ids=["S9-Recovery-CPSAT"])
    # Mixed groups and a config hash that differs from the recorded one.
    refused(config_ids=["S9R_COMP_p030", "S9R_FINAL_p030"], method_ids=final_methods)
    with pytest.raises(AmendmentMutationError, match="SHA-256 differs"):
        assert_recovery_config_matches_addendum(
            addendum,
            config_ids=["S9R_COMP_p030"],
            method_ids=dev_methods,
            config_path=_CONFIG_PATHS[0],
            config_sha256="e" * 64,
        )


@pytest.mark.criteria("11.26")
def test_protected_runs_reject_every_development_only_id():
    assert_no_development_only_ids(["B1", "S9-Recovery-Main", *RECOVERY_FINAL_COMPETITOR_IDS])
    for method_id in (*RECOVERY_DEV_COMPETITOR_IDS, *ROLLING_GRID_METHOD_IDS, "S9D-Recovery-Main"):
        with pytest.raises(AmendmentError, match="development-only"):
            assert_no_development_only_ids(["B1", method_id])


@pytest.mark.criteria("11.19", "11.26")
def test_development_selection_record_binding_detects_change(tmp_path):
    data = _approved_dict()
    assert assert_development_selection_matches(data)
    changed = json.loads(json.dumps(data))
    changed["development_selection_record"]["sha256"] = "1" * 64
    with pytest.raises(AmendmentMutationError, match="selection record changed"):
        assert_development_selection_matches(changed)
    record = data["development_selection_record"]["static_target"]
    assert assert_development_selection_matches(
        data, registry_static_targets={"S9D-Recovery-CPSAT": record}
    )
    with pytest.raises(AmendmentMutationError, match="recorded development static target"):
        assert_development_selection_matches(
            data, registry_static_targets={"S9D-Recovery-CPSAT": "s9_pending_freeze:match"}
        )


@pytest.mark.criteria("11.19")
def test_full_development_requires_complete_matching_rolling_selection(tmp_path):
    data = _approved_dict()
    selection = tmp_path / ROLLING_SELECTION_FILENAME
    with pytest.raises(AmendmentMissingError, match="only S9R_TUNE_p030"):
        assert_rolling_selection_ready(data, selection_path=selection)

    record = data["development_selection_record"]
    artifact = {
        "selected_h_minutes": 60,
        "selected_delta_minutes": 30,
        "grid_runs": [],
        "tuning_config_id": "S9R_TUNE_p030",
        "tuning_config_sha256": "a" * 64,
        "selection_metric": "mean_per_seed_recovery_rate",
        "tie_break": ["lower mean runtime_s", "smaller H", "smaller Delta"],
        "grid_eligibility": {},
        "selected_constants_sha256": rolling_constants_sha256(60, 30),
        "development_selection_record_path": record["path"],
        "development_selection_record_sha256": record["sha256"],
        "utc_timestamp": "2026-12-06T00:00:00+00:00",
        "development_report_path": "rolling_selection_report.md",
    }
    _write_json(selection, artifact)
    constants = {"SELECTED_H_MINUTES": 60, "SELECTED_DELTA_MINUTES": 30}
    assert assert_rolling_selection_ready(
        data, selection_path=selection, module_constants=constants
    )["selected_h_minutes"] == 60

    # Without module constants the match cannot be proven, so it fails closed.
    with pytest.raises(AmendmentMutationError, match="module constants"):
        assert_rolling_selection_ready(data, selection_path=selection)
    with pytest.raises(AmendmentMutationError, match="module constants"):
        assert_rolling_selection_ready(
            data,
            selection_path=selection,
            module_constants={"SELECTED_H_MINUTES": 30, "SELECTED_DELTA_MINUTES": 30},
        )
    incomplete = dict(artifact)
    incomplete.pop("utc_timestamp")
    _write_json(selection, incomplete)
    with pytest.raises(AmendmentValidationError, match="utc_timestamp"):
        assert_rolling_selection_ready(data, selection_path=selection, module_constants=constants)
    bad_hash = dict(artifact, selected_constants_sha256="0" * 64)
    _write_json(selection, bad_hash)
    with pytest.raises(AmendmentMutationError, match="selected_constants_sha256"):
        assert_rolling_selection_ready(data, selection_path=selection, module_constants=constants)


@pytest.mark.criteria("1.15", "2.10")
def test_no_seed_1400_or_above_and_only_one_approved_addendum_exists():
    assert json.loads(DRAFT_PATH.read_text(encoding="utf-8"))["status"] == "approved"
    # Approved v2 (2026-12-06) supersedes v1; v2 is the terminal addendum.
    recovery_v2 = SPEC_DIR / "amendment_recovery_v2.json"
    if recovery_v2.exists():
        assert json.loads(recovery_v2.read_text(encoding="utf-8"))["status"] == "approved"
    # Approved study v2 (task 22, 2026-12-06) exists.  Any freeze record must
    # name it by hash; the record itself is checked in the test above.
    v2_path = SPEC_DIR / AMENDMENT_V2_FILENAME
    assert json.loads(v2_path.read_text(encoding="utf-8"))["status"] == "approved"
    freeze = s9_paths.RESULTS_V4_DIR / "freeze_record.json"
    if freeze.exists():
        record = json.loads(freeze.read_text(encoding="utf-8"))
        assert record["amendment_freeze_sha256"] == amendment_sha256(v2_path)


# ---------------------------------------------------------------------------
# Task 18: the real recovery addendum is approved only with complete hashes
# ---------------------------------------------------------------------------
from evaluation.s9.amendment_guard import (  # noqa: E402
    RECOVERY_ADDENDUM_FILENAME,
    amendment_sha256,
    assert_recovery_config_matches_addendum,
    config_requires_recovery_addendum,
    require_recovery_addendum,
)
from evaluation.s9.config import (  # noqa: E402
    ROLLING_GRID_METHOD_IDS,
    S9R_COMPETITOR_DEV_CONFIG_IDS,
    S9R_COMPETITOR_FINAL_CONFIG_IDS,
    S9R_COMPETITOR_TUNING_CONFIG_IDS,
    load_s9_config,
)


_TERMINAL_ADDENDUM_PATH = SPEC_DIR / "amendment_recovery_v2.json"


def _real_addendum():
    v1 = load_v1()
    addendum = require_recovery_addendum(
        v1_sha256=v1.sha256,
        addendum_path=_TERMINAL_ADDENDUM_PATH.name,
        addendum_sha256=amendment_sha256(_TERMINAL_ADDENDUM_PATH),
    )
    return v1, addendum


@pytest.mark.criteria("1.11", "1.12", "1.13", "1.15")
def test_real_addendum_is_approved_and_every_hash_id_and_path_is_complete():
    v1, addendum = _real_addendum()
    data = addendum.data
    assert data["status"] == "approved" and data["active"] is True
    assert data["approved_by"] == "Saul" and data["approval_date"]
    assert data["parent_amendment_sha256"] == v1.sha256
    assert data["amendment_version"] == 2 and data["supersedes_path"]
    # Every config id, path and hash is present and matches the file on disk.
    paths = data["recovery_config_paths"]
    assert set(paths) == {"development", "rolling_tuning", "final"}
    assert set(data["recovery_config_sha256"]) == set(paths.values())
    for rel, digest in data["recovery_config_sha256"].items():
        assert len(digest) == 64 and sha256_file(ROOT / rel) == digest
    assert tuple(data["recovery_config_ids"]["development"]) == S9R_COMPETITOR_DEV_CONFIG_IDS
    assert tuple(data["recovery_config_ids"]["rolling_tuning"]) == S9R_COMPETITOR_TUNING_CONFIG_IDS
    assert tuple(data["recovery_config_ids"]["final"]) == S9R_COMPETITOR_FINAL_CONFIG_IDS
    # The ids declared in each config file equal the addendum's id group.
    for group, rel in paths.items():
        loaded = load_s9_config(ROOT / rel, enforce_method_roles=True)
        assert tuple(loaded.config_ids) == tuple(data["recovery_config_ids"][group])
        assert_recovery_config_matches_addendum(
            addendum,
            config_ids=loaded.config_ids,
            method_ids=loaded.methods,
            config_path=str(loaded.path),
            config_sha256=loaded.config_sha256,
        )
    # Bound artifacts, selection record and parent config.
    assert sha256_file(ROOT / data["mechanism_spec_path"]) == data["mechanism_spec_sha256"]
    assert sha256_file(ROOT / data["source_register_path"]) == data["source_register_sha256"]
    record = data["development_selection_record"]
    assert sha256_file(ROOT / record["path"]) == record["sha256"]
    for entry in data["competitor_methods"]:
        assert entry["development_selection_record_sha256"] == record["sha256"]
        assert entry["method_role"] == "mechanism_competitor"
    cpsat = next(e for e in data["competitor_methods"] if e["mechanism_class"] == "CPSAT")
    assert sha256_file(ROOT / cpsat["parameters"]["parent_config_path"]) == cpsat["parameters"]["parent_config_sha256"]
    # Development/final map, exact ordered pair lists, nine grid ids.
    assert data["development_to_final_id_map"]["S9D-Recovery-Rolling"] == "S9-Recovery-Rolling"
    pairs = [["S9-Recovery-Main", f"S9-Recovery-{n}"] for n in ("LQ-Greedy", "CPSAT", "Rolling")]
    assert data["families"]["S9_RECOVERY_MECHANISM"]["ordered_pairs"] == pairs
    assert data["families"]["S9_RECOVERY_RUNTIME"]["ordered_pairs"] == pairs
    assert tuple(data["parameter_selection"]["rolling_grid_method_ids"]) == ROLLING_GRID_METHOD_IDS
    assert data["parameter_selection"]["pre_selection_allowed_config_ids"] == ["S9R_TUNE_p030"]
    assert {e["class"] for e in data["excluded_competitor_classes"]} == {"Ramjattan"}


@pytest.mark.criteria("1.13", "1.15")
def test_real_addendum_is_immutable_and_gates_the_competitor_configs():
    v1, addendum = _real_addendum()
    digest = addendum.sha256
    # Any edit to the approved file, or a wrong named hash, is refused.
    with pytest.raises(AmendmentMutationError):
        require_recovery_addendum(
            v1_sha256=v1.sha256, addendum_path=_TERMINAL_ADDENDUM_PATH.name,
            addendum_sha256="0" * 64,
        )
    assert digest == amendment_sha256(_TERMINAL_ADDENDUM_PATH)
    # Historical v1-only config ids never need the addendum; competitor ids do.
    assert not config_requires_recovery_addendum(["S9R_p020", "S9R_p030"], ["B1", "S9-Recovery-Main"])
    assert config_requires_recovery_addendum(["S9R_TUNE_p030"], list(ROLLING_GRID_METHOD_IDS))
    # A config's file hash differing from the addendum's is a mutation.
    tune = load_s9_config(S9_CONFIG_DIR / "s9_recovery_rolling_tuning.toml", enforce_method_roles=True)
    with pytest.raises(AmendmentMutationError):
        assert_recovery_config_matches_addendum(
            addendum, config_ids=tune.config_ids, method_ids=tune.methods,
            config_path=str(tune.path), config_sha256="f" * 64,
        )
    # The tuning config may name only grid ids; the final config no S9D id.
    with pytest.raises(AmendmentError):
        assert_recovery_config_matches_addendum(
            addendum, config_ids=tune.config_ids, method_ids=["S9D-Recovery-Rolling"],
        )
    final = load_s9_config(S9_CONFIG_DIR / "s9_recovery_final.toml", enforce_method_roles=True)
    with pytest.raises(AmendmentError):
        assert_recovery_config_matches_addendum(
            addendum, config_ids=final.config_ids, method_ids=[*final.methods, "S9D-Recovery-CPSAT"],
        )


@pytest.mark.criteria("2.10", "11.19")
def test_rolling_selection_artifact_matches_module_constants(tmp_path):
    # Task 19 wrote rolling_selection.json and the module constants.
    import engine.methods.s9_recovery_competitors as comp
    from evaluation.s9.amendment_guard import (
        ROLLING_SELECTION_FILENAME,
        assert_rolling_selection_ready,
        rolling_constants_sha256,
    )

    _, addendum = _real_addendum()
    constants = {
        "SELECTED_H_MINUTES": comp.SELECTED_H_MINUTES,
        "SELECTED_DELTA_MINUTES": comp.SELECTED_DELTA_MINUTES,
    }
    artifact = assert_rolling_selection_ready(addendum, module_constants=constants)
    assert (artifact["selected_h_minutes"], artifact["selected_delta_minutes"]) == (120, 30)
    with pytest.raises(AmendmentMutationError):
        assert_rolling_selection_ready(
            addendum,
            module_constants={"SELECTED_H_MINUTES": None, "SELECTED_DELTA_MINUTES": None},
        )
    with pytest.raises(AmendmentMissingError):
        assert_rolling_selection_ready(
            addendum,
            selection_path=tmp_path / ROLLING_SELECTION_FILENAME,
            module_constants=constants,
        )
    # The hash is canonical, depends on both values, and rejects unselected ones.
    assert rolling_constants_sha256(60, 30) != rolling_constants_sha256(30, 60)
    assert len(rolling_constants_sha256(60, 30)) == 64
    runs = s9_paths.S9_DEVELOPMENT_DIR / "runs"
    assert not any("TUNE" in p.name or "COMP" in p.name for p in runs.iterdir())
