"""Frozen-digest baseline and path-scoped R5 freeze/access tests (task 3)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from evaluation.s9 import paths as s9_paths
from evaluation.s9.amendment_guard import (
    AMENDMENT_V2_FILENAME,
    SPEC_DIR,
    compute_freeze_fingerprint,
    load_v1,
    sha256_file,
)
from evaluation.s9.config import (
    CONFIRMATORY_SEEDS,
    RECOVERY_SEEDS,
    S9_CONFIG_DIR,
)
from evaluation.s9.freeze_guard import (
    DirtyFreezeStateError,
    PostAccessChangeError,
    assert_clean_for_freeze,
    assert_post_access_unchanged,
    dirty_freeze_entries,
    git_head_commit,
    register_seed_access,
    verify_frozen_code,
    write_freeze_record,
)
from evaluation.s9.frozen_guard import (
    EXCLUDED_FROZEN_PATHS,
    FROZEN_DIGESTS_PATH,
    FrozenDigestError,
    collect_frozen_digests,
    frozen_relative_paths,
    load_frozen_digests,
    verify_digest_mapping,
    verify_frozen_digests,
    write_frozen_digests,
)

ROOT = Path(__file__).resolve().parents[2]
V1_PATH = SPEC_DIR / "amendment.json"
STATS_HASH = sha256_file(S9_CONFIG_DIR / "stats.toml")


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
        "config_hashes": {"evaluation/configs/s9/s9_development_diagnostics.toml": "a" * 64},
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
        "config_hashes": {"config.toml": "a" * 64},
        "method_code_hashes": {"method.py": "b" * 64},
        "analysis_script_hashes": {"analysis.py": "c" * 64},
        "exact_grid": ["50x5", "100x10", "200x20", "250x25", "300x30"],
        "primary_family": {"family_id": "S9_PRIMARY_STATIC", "n_tests": 2},
        "success_rule": {"mean": "strictly_positive", "holm_p": 0.05},
        "recovery_plan": {"config_ids": ["S9R_p020", "S9R_p030"]},
        "first_confirmatory_access_date": "2026-12-03",
    }
    payload.update(overrides)
    return payload


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")


def _commit_all(repo: Path, message: str = "fixture") -> str:
    _git(repo, "add", ".")
    _git(
        repo,
        "-c",
        "user.name=S9 Test",
        "-c",
        "user.email=s9@example.invalid",
        "commit",
        "-q",
        "-m",
        message,
    )
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _make_temp_spec(repo: Path) -> Path:
    spec = repo / ".kiro" / "specs" / "s9-static-formation-recovery-v4"
    spec.mkdir(parents=True, exist_ok=True)
    shutil.copy2(V1_PATH, spec / "amendment.json")
    return spec


# ---------------------------------------------------------------------------
# Frozen digest baseline
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.1", "1.10")
def test_frozen_digests_exist_and_exclude_registry():
    assert FROZEN_DIGESTS_PATH.is_file()
    manifest = load_frozen_digests()
    files = manifest["files"]

    assert manifest["algorithm"] == "sha256"
    assert manifest["file_count"] == len(files)
    assert manifest["file_count"] == len(frozen_relative_paths())
    assert "engine/methods/registry.py" not in files
    assert set(EXCLUDED_FROZEN_PATHS) == {"engine/methods/registry.py"}
    assert "evaluation/simulator.py" in files
    assert "evaluation/PROTOCOL_v3.md" in files
    assert ".kiro/specs/s2-research-engine/requirements.md" in files
    assert "engine/methods/proposed_static.py" in files
    assert "engine/methods/b3_repair.py" in files
    assert "evaluation/configs/baseline.toml" in files
    assert "evaluation/results/e1_agg.csv" in files
    assert not any(path.startswith("evaluation/s9/") for path in files)
    assert not any(path.startswith("evaluation/s9_development/") for path in files)
    assert not any(path.startswith("evaluation/results_v4/") for path in files)
    assert not any(path.startswith("evaluation/configs/s9/") for path in files)
    assert not any(path.startswith("tests/s9/") for path in files)
    # Task 13's R11.13 dispatch adapter is the one permitted frozen-file
    # change.  Every other frozen digest must still match the baseline.
    assert verify_frozen_digests(allowed_changed=("evaluation/simulator.py",))


@pytest.mark.criteria("1.10")
def test_frozen_digest_mutation_extra_file_and_registry_are_refused(tmp_path):
    manifest = load_frozen_digests()
    files = dict(manifest["files"])

    victim = next(iter(files))
    mutated = dict(files)
    mutated[victim] = "0" * 64
    with pytest.raises(FrozenDigestError, match="digest changed"):
        verify_digest_mapping(mutated, repo_root=ROOT)

    extra = dict(files)
    extra["engine/not_a_frozen_file.py"] = "1" * 64
    with pytest.raises(FrozenDigestError, match="file set changed"):
        verify_digest_mapping(extra, repo_root=ROOT)

    with_registry = dict(files)
    with_registry["engine/methods/registry.py"] = "2" * 64
    with pytest.raises(FrozenDigestError, match="registry|golden fixture"):
        verify_digest_mapping(with_registry, repo_root=ROOT)


@pytest.mark.criteria("1.10")
def test_frozen_digest_only_simulator_adapter_can_be_allowed():
    manifest = load_frozen_digests()
    with pytest.raises(FrozenDigestError, match="only the R11.13 Simulator"):
        verify_digest_mapping(
            manifest["files"],
            repo_root=ROOT,
            allowed_changed=("engine/evaluator.py",),
        )
    with pytest.raises(FrozenDigestError, match="protocol_approval"):
        verify_digest_mapping(
            manifest["files"],
            repo_root=ROOT,
            approved_protocol_changes=("engine/evaluator.py",),
        )
    # The R11.13 adapter is accepted explicitly, without a protocol change.
    assert verify_digest_mapping(
        manifest["files"],
        repo_root=ROOT,
        allowed_changed=("evaluation/simulator.py",),
    )


@pytest.mark.criteria("1.10")
def test_frozen_digest_only_simulator_adapter_differs_from_baseline():
    """Task 13 may change only the Simulator's dispatch adapter."""
    manifest = load_frozen_digests()
    current = collect_frozen_digests(ROOT)
    changed = [
        relative
        for relative, expected in sorted(manifest["files"].items())
        if current.get(relative) != expected
    ]
    assert changed == ["evaluation/simulator.py"]


@pytest.mark.criteria("1.10")
def test_frozen_digest_baseline_can_be_rebuilt_outside_repo(tmp_path):
    target = tmp_path / "frozen_digests.json"
    written = write_frozen_digests(target, repo_root=ROOT)
    assert written == target
    rebuilt = load_frozen_digests(target)
    assert rebuilt["file_count"] == len(collect_frozen_digests(ROOT))
    assert rebuilt["files"] == collect_frozen_digests(ROOT)
    assert verify_frozen_digests(target, repo_root=ROOT)


# ---------------------------------------------------------------------------
# Path-scoped clean-commit guard
# ---------------------------------------------------------------------------
@pytest.mark.criteria("5.7", "13.10")
def test_clean_freeze_guard_scopes_untracked_paths(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "engine").mkdir()
    (repo / "evaluation").mkdir()
    (repo / "tests").mkdir()
    (repo / "docs" / "paper").mkdir(parents=True)
    _make_temp_spec(repo)
    (repo / "engine" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (repo / "evaluation" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (repo / "tests" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (repo / "docs" / "paper" / "p.md").write_text("paper\n", encoding="utf-8")
    _commit_all(repo)

    # Ignored S9 output roots and unrelated untracked docs are allowed.
    (repo / "evaluation" / "s9_development" / "runs" / "r1").mkdir(parents=True)
    (repo / "evaluation" / "s9_development" / "runs" / "r1" / "raw.csv").write_text(
        "x\n", encoding="utf-8"
    )
    (repo / "evaluation" / "results_v4" / "runs" / "r2").mkdir(parents=True)
    (repo / "evaluation" / "results_v4" / "runs" / "r2" / "raw.csv").write_text(
        "x\n", encoding="utf-8"
    )
    (repo / "docs" / "handoff").mkdir()
    (repo / "docs" / "handoff" / "note.md").write_text("note\n", encoding="utf-8")
    assert assert_clean_for_freeze(repo)
    assert dirty_freeze_entries(repo) == ()

    # Any S9-relevant untracked file is rejected.
    (repo / "engine" / "s9_new.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(DirtyFreezeStateError, match="untracked S9 path"):
        assert_clean_for_freeze(repo)
    (repo / "engine" / "s9_new.py").unlink()

    (repo / ".kiro" / "specs" / "s9-static-formation-recovery-v4" / "extra.md").write_text(
        "x\n", encoding="utf-8"
    )
    with pytest.raises(DirtyFreezeStateError, match="untracked S9 path"):
        assert_clean_for_freeze(repo)
    (repo / ".kiro" / "specs" / "s9-static-formation-recovery-v4" / "extra.md").unlink()

    # Any tracked modification anywhere is rejected, even outside S9 paths.
    (repo / "docs" / "paper" / "p.md").write_text("edited\n", encoding="utf-8")
    with pytest.raises(DirtyFreezeStateError, match="tracked"):
        assert_clean_for_freeze(repo)


@pytest.mark.criteria("5.7")
def test_clean_freeze_guard_rejects_symlink_escape_from_output_root(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "engine").mkdir()
    (repo / "evaluation").mkdir()
    (repo / "tests").mkdir()
    _make_temp_spec(repo)
    (repo / "engine" / "a.py").write_text("a = 1\n", encoding="utf-8")
    _commit_all(repo)

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "payload.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "evaluation" / "s9_development").mkdir(parents=True)
    (repo / "evaluation" / "s9_development" / "escape").symlink_to(
        outside, target_is_directory=True
    )
    with pytest.raises(DirtyFreezeStateError, match="untracked S9 path"):
        assert_clean_for_freeze(repo)


@pytest.mark.criteria("5.7", "13.10")
def test_freeze_record_requires_clean_tree_and_is_not_self_hashed(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    spec = _make_temp_spec(repo)
    (repo / "engine").mkdir()
    (repo / "evaluation").mkdir()
    (repo / "tests").mkdir()
    (repo / "engine" / "method.py").write_text("method = 1\n", encoding="utf-8")
    (repo / "evaluation" / "analysis.py").write_text("analysis = 1\n", encoding="utf-8")
    (repo / "evaluation" / "config.toml").write_text("x = 1\n", encoding="utf-8")
    v1 = load_v1(spec_dir=spec)
    v2_path = spec / AMENDMENT_V2_FILENAME
    _write_json(v2_path, _valid_v2(v1.sha256))
    commit = _commit_all(repo)

    method_hash = sha256_file(repo / "engine" / "method.py")
    analysis_hash = sha256_file(repo / "evaluation" / "analysis.py")
    config_hash = sha256_file(repo / "evaluation" / "config.toml")
    results = repo / "evaluation" / "results_v4"

    freeze_path = write_freeze_record(
        selected_method_id="S9-V4-LS",
        pseudocode_version="s9-v4-ls-v1",
        config_hashes={"evaluation/config.toml": config_hash},
        method_code_hashes={"engine/method.py": method_hash},
        analysis_script_hashes={"evaluation/analysis.py": analysis_hash},
        exact_grid=["50x5", "100x10", "200x20", "250x25", "300x30"],
        primary_family={"family_id": "S9_PRIMARY_STATIC", "n_tests": 2},
        success_rule={"mean": "strictly_positive", "holm_p": 0.05},
        recovery_plan={"config_ids": ["S9R_p020", "S9R_p030"]},
        spec_dir=spec,
        results_dir=results,
        repo_root=repo,
    )
    assert freeze_path == results / "freeze_record.json"
    record = json.loads(freeze_path.read_text(encoding="utf-8"))
    assert record["code_git_commit"] == commit
    assert record["amendment_freeze_sha256"] == sha256_file(v2_path)
    assert "freeze_record_sha256" not in record
    assert "freeze_hash" not in record
    assert verify_frozen_code(record, repo_root=repo)

    # A tracked edit after the freeze is caught by both the clean guard and
    # the frozen-code hash verification.
    (repo / "engine" / "method.py").write_text("method = 2\n", encoding="utf-8")
    with pytest.raises(DirtyFreezeStateError, match="tracked"):
        assert_clean_for_freeze(repo)
    with pytest.raises(PostAccessChangeError, match="post-freeze edit"):
        verify_frozen_code(record, repo_root=repo)


@pytest.mark.criteria("5.7")
def test_dirty_freeze_state_refuses_freeze_record_write(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    spec = _make_temp_spec(repo)
    (repo / "engine").mkdir()
    (repo / "evaluation").mkdir()
    (repo / "tests").mkdir()
    (repo / "engine" / "method.py").write_text("method = 1\n", encoding="utf-8")
    v1 = load_v1(spec_dir=spec)
    _write_json(spec / AMENDMENT_V2_FILENAME, _valid_v2(v1.sha256))
    _commit_all(repo)
    (repo / "engine" / "untracked_s9.py").write_text("x\n", encoding="utf-8")

    results = repo / "evaluation" / "results_v4"
    with pytest.raises(DirtyFreezeStateError):
        write_freeze_record(
            selected_method_id="S9-V4-LS",
            pseudocode_version="s9-v4-ls-v1",
            config_hashes={"evaluation/config.toml": "a" * 64},
            method_code_hashes={"engine/method.py": "b" * 64},
            analysis_script_hashes={"evaluation/analysis.py": "c" * 64},
            exact_grid=[],
            primary_family={},
            success_rule={},
            recovery_plan={},
            spec_dir=spec,
            results_dir=results,
            repo_root=repo,
        )
    assert not (results / "freeze_record.json").exists()


# ---------------------------------------------------------------------------
# Post-access hash refusal
# ---------------------------------------------------------------------------
@pytest.mark.criteria("2.7", "13.10")
def test_post_access_refuses_freeze_code_v2_and_seed_range_changes(tmp_path):
    results = tmp_path / "results_v4"
    results.mkdir()
    method = tmp_path / "method.py"
    config = tmp_path / "config.toml"
    analysis = tmp_path / "analysis.py"
    method.write_text("method = 1\n", encoding="utf-8")
    config.write_text("x = 1\n", encoding="utf-8")
    analysis.write_text("analysis = 1\n", encoding="utf-8")

    v1 = load_v1()
    v2 = _valid_v2(v1.sha256)
    v2_path = tmp_path / "amendment_freeze.json"
    _write_json(v2_path, v2)
    v2_sha = sha256_file(v2_path)

    freeze = _valid_freeze(
        v2_sha,
        config_hashes={str(config): sha256_file(config)},
        method_code_hashes={str(method): sha256_file(method)},
        analysis_script_hashes={str(analysis): sha256_file(analysis)},
    )
    freeze_path = _write_json(results / "freeze_record.json", freeze)
    access_path = results / "confirmatory_access.json"

    register_seed_access(
        role="confirmatory",
        seeds=CONFIRMATORY_SEEDS,
        results_dir=results,
        freeze_record_path=freeze_path,
        access_path=access_path,
    )
    assert access_path.is_file()
    # A same-freeze, same-range resume is allowed.
    assert assert_post_access_unchanged(
        role="confirmatory",
        seeds=CONFIRMATORY_SEEDS,
        results_dir=results,
        freeze_record_path=freeze_path,
        access_path=access_path,
        v2_path=v2_path,
        repo_root=tmp_path,
    )
    register_seed_access(
        role="confirmatory",
        seeds=CONFIRMATORY_SEEDS,
        results_dir=results,
        freeze_record_path=freeze_path,
        access_path=access_path,
    )

    # A method/config/analysis edit after access is refused.
    method.write_text("method = 2\n", encoding="utf-8")
    with pytest.raises(PostAccessChangeError, match="post-freeze edit"):
        assert_post_access_unchanged(
            role="confirmatory",
            seeds=CONFIRMATORY_SEEDS,
            results_dir=results,
            freeze_record_path=freeze_path,
            access_path=access_path,
            v2_path=v2_path,
            repo_root=tmp_path,
        )
    method.write_text("method = 1\n", encoding="utf-8")

    # A v2 edit is refused against the freeze record's v2 hash.
    edited_v2 = dict(v2)
    edited_v2["analysis_note"] = "post-freeze edit"
    _write_json(v2_path, edited_v2)
    with pytest.raises(PostAccessChangeError, match="v2 amendment"):
        assert_post_access_unchanged(
            role="confirmatory",
            seeds=CONFIRMATORY_SEEDS,
            results_dir=results,
            freeze_record_path=freeze_path,
            access_path=access_path,
            v2_path=v2_path,
            repo_root=tmp_path,
        )
    _write_json(v2_path, v2)

    # A changed seed-range record is refused even when the freeze is intact.
    access = json.loads(access_path.read_text(encoding="utf-8"))
    access["accesses"]["confirmatory"]["seed_set_sha256"] = "0" * 64
    _write_json(access_path, access)
    with pytest.raises(PostAccessChangeError, match="seed range"):
        assert_post_access_unchanged(
            role="confirmatory",
            seeds=CONFIRMATORY_SEEDS,
            results_dir=results,
            freeze_record_path=freeze_path,
            access_path=access_path,
            v2_path=v2_path,
            repo_root=tmp_path,
        )


@pytest.mark.criteria("2.9")
def test_recovery_access_is_separate_and_exact(tmp_path):
    results = tmp_path / "results_v4"
    results.mkdir()
    freeze = _valid_freeze("d" * 64)
    freeze_path = _write_json(results / "freeze_record.json", freeze)
    access_path = results / "confirmatory_access.json"

    payload = register_seed_access(
        role="recovery",
        seeds=RECOVERY_SEEDS,
        results_dir=results,
        freeze_record_path=freeze_path,
        access_path=access_path,
    )
    assert payload["accesses"]["recovery"]["seed_range"] == [1500, 1699]
    assert payload["accesses"]["recovery"]["seed_count"] == 200
    assert "confirmatory" not in payload["accesses"]

    with pytest.raises(Exception, match="exact recovery list"):
        register_seed_access(
            role="recovery",
            seeds=CONFIRMATORY_SEEDS,
            results_dir=results,
            freeze_record_path=freeze_path,
            access_path=access_path,
        )


@pytest.mark.criteria("2.7", "13.10")
def test_freeze_record_change_after_access_is_refused(tmp_path):
    results = tmp_path / "results_v4"
    results.mkdir()
    v1 = load_v1()
    v2_path = _write_json(tmp_path / "amendment_freeze.json", _valid_v2(v1.sha256))
    freeze_path = _write_json(
        results / "freeze_record.json", _valid_freeze(sha256_file(v2_path))
    )
    access_path = results / "confirmatory_access.json"
    register_seed_access(
        role="confirmatory",
        seeds=CONFIRMATORY_SEEDS,
        results_dir=results,
        freeze_record_path=freeze_path,
        access_path=access_path,
    )

    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze["notes"] = "edited after access"
    _write_json(freeze_path, freeze)
    with pytest.raises(PostAccessChangeError, match="freeze record changed"):
        assert_post_access_unchanged(
            role="confirmatory",
            seeds=CONFIRMATORY_SEEDS,
            results_dir=results,
            freeze_record_path=freeze_path,
            access_path=access_path,
            repo_root=tmp_path,
        )


# ---------------------------------------------------------------------------
# Final confirmatory guard requires the active recovery addendum (task 16)
# ---------------------------------------------------------------------------
from evaluation.s9.amendment_guard import (  # noqa: E402
    RECOVERY_ADDENDUM_FILENAME,
    AmendmentError,
    AmendmentMissingError,
    AmendmentValidationError,
    assert_no_development_only_ids,
    recovery_addendum_filename,
    require_confirmatory_amendment,
)

_DRAFT = SPEC_DIR / RECOVERY_ADDENDUM_FILENAME
_CFG_PATHS = (
    "evaluation/configs/s9/s9_development_recovery_competitors.toml",
    "evaluation/configs/s9/s9_recovery_rolling_tuning.toml",
    "evaluation/configs/s9/s9_recovery_final.toml",
)


def _approved_addendum(version: int = 1, prior: Path | None = None) -> dict:
    data = json.loads(_DRAFT.read_text(encoding="utf-8"))
    data.update(
        status="approved",
        approved_by="Saul",
        approval_date="2026-12-06",
        active=True,
        amendment_version=version,
    )
    data["recovery_config_sha256"] = {
        path: f"{index + 1:x}" * 64 for index, path in enumerate(_CFG_PATHS)
    }
    if prior is not None:
        data["supersedes_path"] = f".kiro/specs/x/{prior.name}"
        data["supersedes_sha256"] = sha256_file(prior)
    return data


def _final_spec(tmp_path: Path, *, name_addendum: bool = True, version: int = 1):
    """v1 + approved addendum + v2 naming it + freeze record, all in tmp."""
    spec = tmp_path / "spec"
    spec.mkdir(parents=True)
    shutil.copy2(V1_PATH, spec / "amendment.json")
    results = tmp_path / "results_v4"
    v1 = load_v1(spec_dir=spec)
    first = _write_json(spec / recovery_addendum_filename(1), _approved_addendum())
    addendum = first
    if version == 2:
        addendum = _write_json(
            spec / recovery_addendum_filename(2), _approved_addendum(2, prior=first)
        )
    overrides: dict = {}
    if name_addendum:
        overrides = {
            "active_recovery_addendum_path": f".kiro/specs/x/{addendum.name}",
            "active_recovery_addendum_sha256": sha256_file(addendum),
        }
    v2_path = _write_json(spec / AMENDMENT_V2_FILENAME, _valid_v2(v1.sha256, **overrides))
    _write_json(results / "freeze_record.json", _valid_freeze(sha256_file(v2_path)))
    return spec, results, first, addendum


@pytest.mark.criteria("1.14", "13.10")
def test_final_run_requires_v1_active_addendum_v2_and_freeze(tmp_path):
    spec, results, _, addendum = _final_spec(tmp_path)
    bundle = require_confirmatory_amendment(spec_dir=spec, results_dir=results)
    assert bundle.recovery_addendum is not None
    assert bundle.recovery_addendum_sha256 == sha256_file(addendum)
    assert bundle.recovery_addendum.path.name == RECOVERY_ADDENDUM_FILENAME

    # The same chain without the freeze record is still refused.
    (results / "freeze_record.json").unlink()
    with pytest.raises(Exception, match="freeze record is missing"):
        require_confirmatory_amendment(spec_dir=spec, results_dir=results)


@pytest.mark.criteria("1.14")
def test_final_run_refuses_when_v2_does_not_name_the_addendum(tmp_path):
    spec, results, _, _ = _final_spec(tmp_path, name_addendum=False)
    with pytest.raises(AmendmentMissingError, match="active recovery addendum"):
        require_confirmatory_amendment(spec_dir=spec, results_dir=results)


@pytest.mark.criteria("1.14")
def test_final_run_refuses_draft_missing_mutated_and_non_terminal_addendum(tmp_path):
    # Draft: the named file is not approved.
    spec, results, first, _ = _final_spec(tmp_path / "draft")
    draft = json.loads(first.read_text(encoding="utf-8"))
    draft["status"] = "draft"
    _write_json(first, draft)
    v1 = load_v1(spec_dir=spec)
    _write_json(
        spec / AMENDMENT_V2_FILENAME,
        _valid_v2(
            v1.sha256,
            active_recovery_addendum_path=f".kiro/specs/x/{first.name}",
            active_recovery_addendum_sha256=sha256_file(first),
        ),
    )
    with pytest.raises(AmendmentValidationError, match="draft"):
        require_confirmatory_amendment(spec_dir=spec, results_dir=results)

    # Missing file.
    spec, results, first, _ = _final_spec(tmp_path / "missing")
    first.unlink()
    with pytest.raises(AmendmentMissingError, match="recovery addendum is missing"):
        require_confirmatory_amendment(spec_dir=spec, results_dir=results)

    # Mutated after v2 named it.
    spec, results, first, _ = _final_spec(tmp_path / "mutated")
    mutated = json.loads(first.read_text(encoding="utf-8"))
    mutated["analysis_version"] = "edited"
    _write_json(first, mutated)
    with pytest.raises(AmendmentError, match="SHA-256 differs"):
        require_confirmatory_amendment(spec_dir=spec, results_dir=results)

    # v2 names the superseded (non-terminal) addendum.
    spec, results, first, _ = _final_spec(tmp_path / "stale", version=2)
    v1 = load_v1(spec_dir=spec)
    _write_json(
        spec / AMENDMENT_V2_FILENAME,
        _valid_v2(
            v1.sha256,
            active_recovery_addendum_path=f".kiro/specs/x/{first.name}",
            active_recovery_addendum_sha256=sha256_file(first),
        ),
    )
    with pytest.raises(AmendmentValidationError, match="not the terminal"):
        require_confirmatory_amendment(spec_dir=spec, results_dir=results)


@pytest.mark.criteria("1.14")
def test_final_run_refuses_a_run_that_names_a_different_addendum(tmp_path):
    spec, results, first, addendum = _final_spec(tmp_path, version=2)
    # v2 names the terminal v2 addendum; the run claims the superseded one.
    with pytest.raises(AmendmentValidationError, match="mixes recovery addenda"):
        require_confirmatory_amendment(
            spec_dir=spec,
            results_dir=results,
            recovery_addendum_refs=[(first.name, sha256_file(first))],
        )
    # Naming the active addendum itself is accepted.
    bundle = require_confirmatory_amendment(
        spec_dir=spec,
        results_dir=results,
        recovery_addendum_refs=[(addendum.name, sha256_file(addendum))],
    )
    assert bundle.recovery_addendum.version == 2


@pytest.mark.criteria("11.26")
def test_final_configs_reject_development_only_ids():
    assert_no_development_only_ids(["B1", "S9-Recovery-Main", "S9-Recovery-Rolling"])
    for method_id in ("S9D-Recovery-Main", "S9D-Recovery-Rolling-H30-D15"):
        with pytest.raises(AmendmentError, match="development-only"):
            assert_no_development_only_ids(["B1", method_id])


# ---------------------------------------------------------------------------
# Task 20: the freeze binds the competitor module hash
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.19", "11.26", "13.9")
def test_freeze_binds_competitor_module_hash_when_v2_names_competitors(tmp_path):
    from evaluation.s9.freeze_guard import (
        COMPETITOR_MODULE_PATH,
        FreezeGuardError,
        PostAccessChangeError,
        assert_competitor_module_bound,
        v2_names_competitors,
    )

    repo = tmp_path / "repo"
    module = repo / COMPETITOR_MODULE_PATH
    module.parent.mkdir(parents=True)
    module.write_text("VALUE = 1\n", encoding="utf-8")
    other = repo / "engine" / "methods" / "s9_v4_local_search.py"
    other.write_text("X = 1\n", encoding="utf-8")
    config = repo / "config.toml"
    config.write_text("a = 1\n", encoding="utf-8")
    analysis = repo / "analysis.py"
    analysis.write_text("pass\n", encoding="utf-8")
    digest = sha256_file(module)

    assert v2_names_competitors({"competitor_method_code_hashes": {"S9-Recovery-CPSAT": {}}})
    assert v2_names_competitors({"competitor_methods": [{"final_method_id": "x"}]})
    assert not v2_names_competitors({"selected_method_id": "S9-V4-LS"})

    assert assert_competitor_module_bound({COMPETITOR_MODULE_PATH: digest}, repo_root=repo)
    with pytest.raises(FreezeGuardError, match="must bind"):
        assert_competitor_module_bound(
            {"engine/methods/s9_v4_local_search.py": sha256_file(other)}, repo_root=repo
        )
    with pytest.raises(FreezeGuardError, match="differs"):
        assert_competitor_module_bound({COMPETITOR_MODULE_PATH: "0" * 64}, repo_root=repo)

    record = {
        "config_hashes": {"config.toml": sha256_file(config)},
        "method_code_hashes": {"engine/methods/s9_v4_local_search.py": sha256_file(other)},
        "analysis_script_hashes": {"analysis.py": sha256_file(analysis)},
    }
    v2 = {"competitor_method_code_hashes": {"S9-Recovery-CPSAT": {COMPETITOR_MODULE_PATH: digest}}}
    # Without competitors in v2 the record verifies as before.
    assert verify_frozen_code(record, repo_root=repo)
    # With competitors in v2, a record that omits the module is refused.
    with pytest.raises(PostAccessChangeError, match="must bind"):
        verify_frozen_code(record, repo_root=repo, v2_data=v2)
    record["method_code_hashes"][COMPETITOR_MODULE_PATH] = digest
    assert verify_frozen_code(record, repo_root=repo, v2_data=v2)
    # An edit to the competitor module after the freeze is detected.
    module.write_text("VALUE = 2\n", encoding="utf-8")
    with pytest.raises(PostAccessChangeError):
        verify_frozen_code(record, repo_root=repo, v2_data=v2)


@pytest.mark.criteria("2.7", "13.10")
def test_runner_passes_v2_to_verify_frozen_code_before_seed_access(tmp_path, monkeypatch):
    """Task 23 wiring: the protected-run guard binds the competitor module via v2."""
    from types import SimpleNamespace

    from evaluation.s9 import freeze_guard, runner

    calls: list[str] = []
    seen: dict[str, object] = {}

    def fake_verify(record, *, repo_root, v2_data=None):
        calls.append("verify_frozen_code")
        seen["v2_data"] = v2_data
        return True

    def fake_register(**kwargs):
        calls.append("register_seed_access")
        return {"accesses": {}}

    def fake_post(**kwargs):
        calls.append("assert_post_access_unchanged")
        return True

    monkeypatch.setattr(freeze_guard, "verify_frozen_code", fake_verify)
    monkeypatch.setattr(freeze_guard, "register_seed_access", fake_register)
    monkeypatch.setattr(freeze_guard, "assert_post_access_unchanged", fake_post)
    v2_data = {"competitor_method_code_hashes": {"S9-Recovery-CPSAT": {}}}
    bundle = SimpleNamespace(
        freeze_record={"x": 1},
        freeze_record_path=tmp_path / "freeze_record.json",
        v2=SimpleNamespace(data=v2_data, path=tmp_path / "v2.json"),
    )
    runner.enforce_protected_access(
        bundle, seed_role="confirmatory", seeds=range(1400, 1500), results_dir=tmp_path
    )
    assert calls == [
        "verify_frozen_code",
        "register_seed_access",
        "assert_post_access_unchanged",
    ]
    assert seen["v2_data"] is v2_data
