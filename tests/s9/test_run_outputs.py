"""S9 run isolation, append-only outputs, resume, and complete-run tests.

Run directories are unique, run.json is the only mutable status file, a CSV is
written before its Manifest, a run is complete only after every result file
has a Manifest, and a same-freeze resume is a new run id that never borrows
rows from the earlier run.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from evaluation.runner import _config_from, _scenario_from
from evaluation.s9 import paths as s9_paths
from evaluation.s9.runner import (
    EXIT_FAILURES,
    EXIT_OK,
    S9_AGG_COLUMNS,
    S9_RAW_COLUMNS,
    B5SolveRecord,
    ManifestCompletenessError,
    RunResumeError,
    S9CellRun,
    S9RunSpec,
    assert_no_seed_stitching,
    assert_run_complete,
    assert_single_run_rows,
    claim_allowed,
    create_resumed_context,
    create_run_context,
    generate_run_id,
    is_run_complete,
    load_run_json,
    run_cells,
    validate_same_freeze_resume,
    verify_manifest_completeness,
)

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "evaluation" / "configs" / "baseline.toml"


def _tiny_scenario(name: str = "s9_run_fixture"):
    raw = tomllib.loads(BASELINE.read_text(encoding="utf-8"))
    scenario = dict(raw["scenario"])
    scenario.update(
        {
            "name": name,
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


def _spec(
    run_id: str,
    *,
    seed_role: str = "development",
    config_ids: tuple[str, ...] = ("S9D_STATIC_500x10",),
    method_ids: tuple[str, ...] = ("B1",),
    freeze_record_sha256: str = "",
    resume_of: str | None = None,
) -> S9RunSpec:
    family = (
        "S9_DEVELOPMENT"
        if seed_role == "development"
        else "S9_PRIMARY_STATIC"
        if seed_role == "confirmatory"
        else "S9_RECOVERY_PRIMARY"
    )
    evidence = (
        "development-only"
        if seed_role == "development"
        else "confirmatory"
        if seed_role == "confirmatory"
        else "exploratory"
    )
    return S9RunSpec(
        run_id=run_id,
        run_type="diagnostic" if seed_role == "development" else "confirmatory",
        experiment="S9D" if seed_role == "development" else "S9C",
        config_ids=config_ids,
        method_ids=method_ids,
        method_roles={method_id: "baseline" for method_id in method_ids},
        seed_role=seed_role,
        family_id=family,
        seeds=tuple(range(1300, 1330))
        if seed_role == "development"
        else tuple(range(1400, 1500)),
        amendment_sha256="a" * 64,
        amendment_ancestor_sha256="a" * 64,
        evidence_status=evidence,
        freeze_record_sha256=freeze_record_sha256,
        resume_of=resume_of,
    )


def _context(
    tmp_path: Path,
    run_id: str,
    *,
    seed_role: str = "development",
    config_ids: tuple[str, ...] = ("S9D_STATIC_500x10",),
    method_ids: tuple[str, ...] = ("B1",),
    freeze_record_sha256: str = "",
    resume_of: str | None = None,
):
    spec = _spec(
        run_id,
        seed_role=seed_role,
        config_ids=config_ids,
        method_ids=method_ids,
        freeze_record_sha256=freeze_record_sha256,
        resume_of=resume_of,
    )
    role = "diagnostic" if seed_role == "development" else "confirmatory_static"
    return create_run_context(
        spec,
        role=role,
        amendment={"amendment_version": 1, "status": "approved"},
        output_root=tmp_path,
        in_process=True,
    )


def _cell(
    config_id: str = "S9D_STATIC_500x10",
    methods: tuple[str, ...] = ("B1",),
    seeds: tuple[int, ...] = (1300,),
    simulate: bool = False,
) -> S9CellRun:
    return S9CellRun(
        config_id=config_id,
        scenario=_tiny_scenario(),
        config=_engine_config(),
        methods=methods,
        seeds=seeds,
        simulate=simulate,
        sim_params=None,
    )


# ---------------------------------------------------------------------------
# Unique run directories and append-only outputs
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.7", "2.7")
def test_run_directories_are_unique_and_never_overwritten(tmp_path):
    first = _context(tmp_path, "same-run")
    assert first.run_dir is not None and first.run_dir.is_dir()
    with pytest.raises(s9_paths.S9PathError, match="already exists"):
        _context(tmp_path, "same-run")
    assert generate_run_id("s9d") != generate_run_id("s9d")


@pytest.mark.criteria("1.7", "13.9")
def test_csv_then_manifest_and_no_result_overwrite(tmp_path):
    context = _context(tmp_path, "append-only")
    rows = [
        {
            column: (1300 if column == "seed" else "x")
            for column in S9_RAW_COLUMNS
        }
    ]
    path = context.write_result_csv(
        "static/s9d_static_raw.csv", rows, S9_RAW_COLUMNS
    )
    assert path.is_file()
    assert path.with_name("s9d_static_raw.manifest.json").is_file()
    with pytest.raises(s9_paths.S9PathError, match="overwrite"):
        context.write_result_csv(
            "static/s9d_static_raw.csv", rows, S9_RAW_COLUMNS
        )


@pytest.mark.criteria("1.7", "13.9")
def test_complete_run_requires_every_manifest_and_claims(tmp_path):
    context = _context(tmp_path, "complete-run")
    context.write_result_csv(
        "static/s9d_static_raw.csv",
        [{column: "" for column in S9_RAW_COLUMNS}],
        S9_RAW_COLUMNS,
    )
    context.flush_failures()
    outcome = context.complete(
        required_files=("static/s9d_static_raw.csv", "failures.csv")
    )
    assert outcome.status == "complete"
    assert outcome.exit_code == EXIT_OK
    assert is_run_complete(context.run_dir)
    payload = assert_run_complete(
        context.run_dir, required_files=("static/s9d_static_raw.csv",)
    )
    assert payload["run_id"] == "complete-run"
    assert claim_allowed(context.run_dir)["status"] == "complete"

    manifest = context.run_dir / "static" / "s9d_static_raw.manifest.json"
    manifest.unlink()
    assert not is_run_complete(context.run_dir)
    with pytest.raises(ManifestCompletenessError):
        assert_run_complete(
            context.run_dir, required_files=("static/s9d_static_raw.csv",)
        )
    with pytest.raises(ManifestCompletenessError):
        claim_allowed(context.run_dir)


@pytest.mark.criteria("13.9")
def test_missing_required_output_keeps_run_incomplete(tmp_path):
    context = _context(tmp_path, "incomplete-run")
    context.flush_failures()
    with pytest.raises(ManifestCompletenessError):
        context.complete(required_files=("static/s9d_static_raw.csv",))
    payload = load_run_json(context.run_dir)
    assert payload["status"] == "incomplete"
    assert payload["exit_code"] == 7


@pytest.mark.criteria("13.7")
def test_completed_run_with_failure_rows_exits_eight_but_stays_complete(tmp_path):
    context = _context(tmp_path, "failure-exit")
    context.write_result_csv(
        "static/s9d_static_raw.csv",
        [{column: "" for column in S9_RAW_COLUMNS}],
        S9_RAW_COLUMNS,
    )
    context.failures.add(
        experiment="S9D",
        config_id="S9D_STATIC_500x10",
        method="B5",
        seed=1300,
        failure_type="solver_failed",
        description="failed solve",
    )
    outcome = context.complete(
        required_files=("static/s9d_static_raw.csv", "failures.csv")
    )
    assert outcome.status == "complete"
    assert outcome.exit_code == EXIT_FAILURES == 8
    assert load_run_json(context.run_dir)["status"] == "complete"


# ---------------------------------------------------------------------------
# Same-freeze resume and no stitching
# ---------------------------------------------------------------------------
@pytest.mark.criteria("2.7", "13.9")
def test_same_freeze_resume_requires_new_run_id_and_same_seeds(tmp_path):
    first = _context(
        tmp_path,
        "confirm-run-a",
        seed_role="confirmatory",
        config_ids=("S9C_STATIC_500x10",),
        freeze_record_sha256="f" * 64,
    )
    first.write_result_csv(
        "static/s9c_static_raw.csv",
        [{column: "" for column in S9_RAW_COLUMNS}],
        S9_RAW_COLUMNS,
    )
    first.complete(required_files=("static/s9c_static_raw.csv",))

    with pytest.raises(RunResumeError, match="new run_id"):
        validate_same_freeze_resume(
            first.run_dir,
            new_run_id="confirm-run-a",
            freeze_record_sha256="f" * 64,
            seeds=tuple(range(1400, 1500)),
            seed_role="confirmatory",
        )
    with pytest.raises(RunResumeError, match="freeze hash"):
        validate_same_freeze_resume(
            first.run_dir,
            new_run_id="confirm-run-b",
            freeze_record_sha256="0" * 64,
            seeds=tuple(range(1400, 1500)),
            seed_role="confirmatory",
        )
    with pytest.raises(RunResumeError, match="seed"):
        validate_same_freeze_resume(
            first.run_dir,
            new_run_id="confirm-run-b",
            freeze_record_sha256="f" * 64,
            seeds=tuple(range(1400, 1499)),
            seed_role="confirmatory",
        )

    resumed = create_resumed_context(
        first.run_dir,
        _spec(
            "confirm-run-b",
            seed_role="confirmatory",
            config_ids=("S9C_STATIC_500x10",),
            freeze_record_sha256="f" * 64,
        ),
        role="confirmatory_static",
        amendment={"amendment_version": 2, "status": "approved"},
        output_root=tmp_path,
        in_process=True,
    )
    assert resumed.run_dir != first.run_dir
    assert resumed.spec.resume_of == "confirm-run-a"
    assert not list(resumed.run_dir.rglob("*.csv"))
    assert load_run_json(resumed.run_dir)["resume_of"] == "confirm-run-a"


@pytest.mark.criteria("2.7", "13.9")
def test_rows_from_two_runs_cannot_be_stitched():
    rows_a = [{"run_id": "a", "seed": 1400}]
    rows_b = [{"run_id": "b", "seed": 1401}]
    assert assert_single_run_rows(rows_a) == "a"
    with pytest.raises(Exception, match="multiple run ids"):
        assert_single_run_rows(rows_a + rows_b)
    with pytest.raises(Exception, match="multiple run ids"):
        assert_no_seed_stitching(rows_a, rows_b)


# ---------------------------------------------------------------------------
# End-to-end small-cell runner behavior
# ---------------------------------------------------------------------------
@pytest.mark.criteria("10.1", "10.2", "13.9")
def test_small_static_run_writes_raw_aggregate_manifests_and_completes(tmp_path):
    context = _context(tmp_path, "small-static", method_ids=("B1", "B3-repair"))
    rows = run_cells(
        context,
        [_cell(methods=("B1", "B3-repair"), seeds=(1300, 1301))],
        write_outputs=True,
    )
    assert len(rows) == 4
    assert {row["method"] for row in rows} == {"B1", "B3-repair"}
    assert all(row["run_id"] == "small-static" for row in rows)
    assert all(row["n_edges"] == row["n_edges"] for row in rows)
    assert all("candidate_moves_evaluated" in row for row in rows)
    outcome = context.complete(
        required_files=(
            "static/s9d_static_raw.csv",
            "static/s9d_static_agg.csv",
            "failures.csv",
        )
    )
    assert outcome.status == "complete"
    raw_manifest = json.loads(
        (context.run_dir / "static" / "s9d_static_raw.manifest.json").read_text()
    )
    assert raw_manifest["run_id"] == "small-static"
    assert raw_manifest["seed_role"] == "development"
    assert raw_manifest["method_code_sha256"]
    assert raw_manifest["source_csv"] == []
    assert raw_manifest["derivation_lineage"]["derivation"]
    assert verify_manifest_completeness(context.run_dir) == []


@pytest.mark.criteria("8.1", "8.3", "13.7")
def test_exact_run_uses_one_b5_solve_and_blank_raw_gaps(tmp_path, monkeypatch):
    calls: list[int] = []
    real_b5_worker = __import__(
        "evaluation.s9.runner", fromlist=["b5_worker"]
    ).b5_worker

    def counting_b5_worker(payload):
        calls.append(int(payload["seed"]))
        return real_b5_worker(payload)

    monkeypatch.setattr("evaluation.s9.runner.b5_worker", counting_b5_worker)
    context = _context(
        tmp_path,
        "exact-one-solve",
        config_ids=("S9D_EXACT_50x5",),
        method_ids=("B5", "B1"),
    )
    rows = run_cells(
        context,
        [
            _cell(
                config_id="S9D_EXACT_50x5",
                methods=("B5", "B1"),
                seeds=(1300,),
            )
        ],
        write_outputs=True,
    )
    assert calls == [1300]
    b5_rows = [row for row in rows if row["method"] == "B5"]
    assert len(b5_rows) == 1
    b5_row = b5_rows[0]
    assert b5_row["formation_gap"] != b5_row["formation_gap"]  # NaN/blank
    assert b5_row["quality_gap"] != b5_row["quality_gap"]
    assert b5_row["formation_gap_undefined"] is True
    assert b5_row["quality_gap_undefined"] is True
    assert b5_row["search_stop_reason"] == "completed_no_improvement"
    # B5 has one solve-time record, not a second heuristic exact reference.
    assert len(context.b5_records) == 1
    assert context.b5_records[("S9D_EXACT_50x5", 1300)].is_exact


@pytest.mark.criteria("13.7")
def test_solver_failed_record_is_excluded_from_raw_rows(tmp_path, monkeypatch):
    def failed_b5(payload):
        return B5SolveRecord(
            config_id=str(payload["config_id"]),
            seed=int(payload["seed"]),
            status="INFEASIBLE",
            label="failed",
        )

    monkeypatch.setattr("evaluation.s9.runner.b5_worker", failed_b5)
    context = _context(
        tmp_path,
        "exact-failed",
        config_ids=("S9D_EXACT_50x5",),
        method_ids=("B5", "B1"),
    )
    rows = run_cells(
        context,
        [
            _cell(
                config_id="S9D_EXACT_50x5",
                methods=("B5", "B1"),
                seeds=(1300,),
            )
        ],
        write_outputs=True,
    )
    assert [row["method"] for row in rows] == ["B1"]
    assert context.failures.rows[0]["failure_type"] == "solver_failed"
    assert context.failures.consecutive_excluded == 0
    # The status event CSV, not its Manifest, carries the solve-time event.
    import csv

    with (context.run_dir / "exact" / "s9d_exact_status_events.csv").open(
        newline=""
    ) as handle:
        events = list(csv.DictReader(handle))
    assert len(events) == 1
    assert events[0]["event_type"] == "solver_failed"
    assert events[0]["solver_status"] == "INFEASIBLE"
from evaluation.s9 import diagnostics_report as s9_report
from evaluation.s9 import test_gates
from evaluation.s9.config import S9_CONFIG_DIR, load_s9_config
from evaluation.s9.runner import TestGateError as S9TestGateError
import os
import pandas as pd


# ---------------------------------------------------------------------------
# Task 8: deterministic audit collection and missing-input refusal
# ---------------------------------------------------------------------------
@pytest.mark.criteria("4.2", "4.3", "4.4", "4.5")
def test_fixed_instance_diagnostic_identities_and_source_audits():
    collected = s9_report.collect_diagnostic_runs(
        cells=[_cell()],
        config_ids=("S9D_STATIC_500x10",),
        seeds=(1300, 1301),
        include_debug=True,
    )
    assert set(collected.identities["method"]) == set(
        s9_report.IDENTITY_METHODS
    )
    assert len(collected.identities) == 6
    assert collected.identities["check_passed"].all()
    assert (
        collected.identities["arm_raw_sha256"]
        == collected.identities["reference_raw_sha256"]
    ).all()
    assert not collected.source_fills.empty
    assert not collected.source_game_summary.empty
    assert not collected.source_moves_debug.empty
    assert set(collected.source_fills["config_id"]) == {
        "S9D_STATIC_500x10"
    }
    # Every collected arm reconciled its fill rows and source counters.
    for run in collected.runs:
        assert run["counters"]["kept_moves"] >= 0
        assert run["counters"]["attempted_fills"] == (
            run["counters"]["successful_fills"]
            + run["counters"]["failed_fills"]
        )


@pytest.mark.criteria("1.8", "4.6", "13.5")
def test_missing_diagnostic_files_are_refused(tmp_path):
    with pytest.raises(s9_report.MissingDiagnosticInputError):
        s9_report.load_run_raw(tmp_path, kind="static", required=True)
    with pytest.raises(s9_report.MissingDiagnosticInputError):
        s9_report.generate_diagnostic_report(
            tmp_path,
            config=S9_CONFIG_DIR / "s9_development_diagnostics.toml",
            development_root=tmp_path,
        )
    assert s9_report.load_run_raw(
        tmp_path, kind="exact", required=False
    ).empty


@pytest.mark.criteria("4.6", "4.8", "4.10", "12.1")
def test_diagnostic_report_writes_r4_tables_manifests_and_log(tmp_path):
    config = load_s9_config(
        S9_CONFIG_DIR / "s9_development_diagnostics.toml",
        enforce_method_roles=False,
    )
    run_dir = tmp_path / "runs" / "r4-fixture"
    (run_dir / "static").mkdir(parents=True)
    (run_dir / "reports").mkdir(parents=True)
    rows = []
    for config_id in s9_report.PRIMARY_CONFIG_IDS:
        for method in s9_report.COMPLETENESS_METHODS:
            rows.append(
                {
                    "config_id": config_id,
                    "method": method,
                    "seed": 1300,
                    "formation_rate": 0.4,
                    "formed_count": 4.0,
                    "quality": 1.0,
                    "runtime_s": 0.01,
                    "runtime_total_s": 0.02,
                    "graph_build_s": 0.01,
                    "peak_rss_mb": 1.0,
                    "n_edges": 100,
                    "kept_moves": 0,
                    "viol_ineligible": 0,
                    "viol_over_capacity": 0,
                    "viol_overlap": 0,
                    "viol_duplicate": 0,
                }
            )
    pd.DataFrame(rows).to_csv(
        run_dir / "static" / "s9d_static_raw.csv", index=False
    )

    result = s9_report.generate_diagnostic_report(
        run_dir,
        config=config,
        expected_seeds=(1300,),
        development_root=tmp_path,
        log=True,
        include_debug=True,
    )
    assert result.diagnostic_complete
    assert result.all_zero.status == "measured"
    required = (
        "static/s9d_diagnostic_completeness.csv",
        "static/s9d_source_fills.csv",
        "static/s9d_source_game_summary.csv",
        "static/s9d_source_moves_debug.csv",
        "static/s9d_source_effects.csv",
        "static/s9d_source_interactions.csv",
        "static/s9d_identity_checks.csv",
        "static/s9d_runtime_summary.csv",
        "static/s9d_runtime_paired.csv",
        "reports/source_attribution_report.md",
    )
    for relative in required:
        path = run_dir / relative
        assert path.is_file(), relative
        if relative.endswith(".csv"):
            assert path.with_name(
                path.stem + ".manifest.json"
            ).is_file(), relative
    report = (run_dir / "reports" / "source_attribution_report.md").read_text(
        encoding="utf-8"
    )
    assert "development-only" in report
    assert "No candidate" in report
    assert "Exact headroom is undefined" in report
    log_rows = pd.read_csv(
        tmp_path / "development_log.csv"
    ).to_dict("records")
    assert len(log_rows) == 28
    assert {row["method_id"] for row in log_rows} == set(
        s9_report.COMPLETENESS_METHODS
    )
    assert all(
        row["outcome"] == "complete" for row in log_rows
    )

    # Re-running the log support does not duplicate identical rows.
    s9_report.initialize_development_log(
        tmp_path / "development_log.csv",
        run_id="r4-fixture",
        config_ids=s9_report.PRIMARY_CONFIG_IDS,
        methods=s9_report.COMPLETENESS_METHODS,
        seed_range=(1300, 1329),
        result_file=str(result.paths["reports/source_attribution_report.md"]),
        source_file_inspected="static/s9d_static_raw.csv",
        outcome="complete",
    )
    assert len(
        pd.read_csv(tmp_path / "development_log.csv")
    ) == 28


# ---------------------------------------------------------------------------
# Task 8: stage-specific test gates and missing-file refusal
# ---------------------------------------------------------------------------
@pytest.mark.criteria("13.1", "13.5")
def test_gate_stage_selection_matches_design():
    config = S9_CONFIG_DIR / "s9_development_diagnostics.toml"
    core = set(test_gates.S9_CORE_TESTS)
    v3 = set(test_gates.V3_TEST_SUITE)

    diagnostic = test_gates.select_tests("diagnostic", config)
    assert set(diagnostic) == v3 | core
    assert "tests/s9/test_candidate.py" not in diagnostic
    assert "tests/s9/test_simulator_adapter.py" not in diagnostic
    assert "tests/s9/test_recovery_analysis.py" not in diagnostic

    candidate = test_gates.select_tests("candidate", config)
    assert set(candidate) == v3 | core | {"tests/s9/test_candidate.py"}

    recovery = test_gates.select_tests("recovery")
    assert set(recovery) == v3 | core | {
        "tests/s9/test_simulator_adapter.py",
        "tests/s9/test_replay_frozen.py",
        "tests/s9/test_recovery_analysis.py",
        "tests/s9/test_recovery_competitors.py",
    }
    for competitor_config in (
        "s9_development_recovery_competitors.toml",
        "s9_recovery_rolling_tuning.toml",
        "s9_recovery_final.toml",
    ):
        selected = test_gates.select_tests(
            "development", S9_CONFIG_DIR / competitor_config
        )
        assert "tests/s9/test_recovery_competitors.py" in selected
    recovery_candidate = test_gates.select_tests(
        "recovery", selection_path="candidate"
    )
    assert "tests/s9/test_candidate.py" in recovery_candidate

    confirmatory = test_gates.select_tests("confirmatory_static")
    assert set(confirmatory) == v3 | core | {
        "tests/s9/test_simulator_adapter.py"
    }
    confirmatory_candidate = test_gates.select_tests(
        "confirmatory_exact", selection_path="candidate"
    )
    assert set(confirmatory_candidate) == v3 | core | {
        "tests/s9/test_simulator_adapter.py",
        "tests/s9/test_candidate.py",
    }


@pytest.mark.criteria("13.1", "13.5")
def test_gate_missing_files_and_bypass_refusal(tmp_path):
    config = S9_CONFIG_DIR / "s9_development_diagnostics.toml"
    with pytest.raises(S9TestGateError, match="missing"):
        test_gates.run_test_gate(
            "diagnostic", config, tests_root=tmp_path
        )
    with pytest.raises(S9TestGateError, match="missing"):
        test_gates.run_startup_gate(
            "diagnostic", config, tests_root=tmp_path
        )
    with pytest.raises(TypeError):
        test_gates.run_test_gate(
            "diagnostic", config, skip_tests=True
        )
    with pytest.raises(TypeError):
        test_gates.run_startup_gate(
            "diagnostic", config, force=True
        )


def _materialize_test_paths(root, paths):
    for relative in paths:
        path = root / relative
        if relative.endswith(".py"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        else:
            path.mkdir(parents=True, exist_ok=True)


@pytest.mark.criteria("13.1", "13.5")
def test_gate_uses_pytest_main_solver_profile_and_no_cache(monkeypatch, tmp_path):
    config = S9_CONFIG_DIR / "s9_development_diagnostics.toml"
    selection = test_gates.select_tests("diagnostic", config)
    _materialize_test_paths(tmp_path, selection)
    captured = {}

    def fake_pytest_main(args, plugins=None):
        captured["args"] = list(args)
        captured["profile"] = os.environ.get("HYPOTHESIS_PROFILE")
        captured["plugins"] = plugins
        return 0

    monkeypatch.setattr(test_gates.pytest, "main", fake_pytest_main)
    before_profile = os.environ.get("HYPOTHESIS_PROFILE")
    result = test_gates.run_test_gate(
        "diagnostic", config, tests_root=tmp_path
    )
    assert result.ok
    assert result.exit_code == 0
    assert captured["profile"] == "solver"
    args = captured["args"]
    assert "-p" in args and "no:cacheprovider" in args
    assert "-W" in args and "error" in args
    assert not any(
        flag in args for flag in ("--skip-tests", "--force", "--no-gate")
    )
    assert captured["plugins"]
    assert os.environ.get("HYPOTHESIS_PROFILE") == before_profile


@pytest.mark.criteria("13.1", "13.5")
def test_gate_rejects_skips_even_when_pytest_returns_zero(
    monkeypatch, tmp_path
):
    config = S9_CONFIG_DIR / "s9_development_diagnostics.toml"
    selection = test_gates.select_tests("diagnostic", config)
    _materialize_test_paths(tmp_path, selection)

    class Skipped:
        nodeid = "tests/s9/test_sources.py::test_skipped"
        when = "call"
        skipped = True
        failed = False

    def fake_pytest_main(args, plugins=None):
        for plugin in plugins or []:
            plugin.pytest_runtest_logreport(Skipped())
        return 0

    monkeypatch.setattr(test_gates.pytest, "main", fake_pytest_main)
    result = test_gates.run_test_gate(
        "diagnostic", config, tests_root=tmp_path
    )
    assert not result.ok
    assert result.exit_code == 3
    assert result.skipped == (
        "tests/s9/test_sources.py::test_skipped",
    )
    with pytest.raises(S9TestGateError, match="skipped"):
        test_gates.run_startup_gate(
            "diagnostic", config, tests_root=tmp_path
        )# ---------------------------------------------------------------------------
# Task 18: competitor configs, solver events, and the runner addendum path
# ---------------------------------------------------------------------------
import csv  # noqa: E402
import dataclasses  # noqa: E402
import shutil  # noqa: E402

from evaluation.runner import _sim_from  # noqa: E402
from evaluation.s9 import runner as s9_runner  # noqa: E402
from evaluation.s9.amendment_guard import (  # noqa: E402
    RECOVERY_ADDENDUM_FILENAME,
    RECOVERY_ADDENDUM_PATH,
    ROLLING_SELECTION_FILENAME,
    SPEC_DIR,
    AmendmentError,
    AmendmentMissingError,
    AmendmentMutationError,
    AmendmentValidationError,
    rolling_constants_sha256,
)
from evaluation.s9.config import (  # noqa: E402
    ROLLING_GRID_METHOD_IDS,
    sha256_file,
)
from evaluation.s9.runner import (  # noqa: E402
    SolverTraceMissingError,
    S9WorkerResult,
    _required_outputs_for,
    dynamic_rule_for,
    method_role_for,
    resolve_cells,
    run_s9_config,
)

DEV_CONFIG = S9_CONFIG_DIR / "s9_development_recovery_competitors.toml"
TUNE_CONFIG = S9_CONFIG_DIR / "s9_recovery_rolling_tuning.toml"
FINAL_CONFIG = S9_CONFIG_DIR / "s9_recovery_final.toml"
COMPETITOR_DEV_IDS = (
    "S9D-Recovery-LQ-Greedy",
    "S9D-Recovery-CPSAT",
    "S9D-Recovery-Rolling-H60-D15",
)


def _recovery_cell(methods, seeds=(1300,), config_id="S9R_COMP_p030"):
    raw = tomllib.loads(BASELINE.read_text(encoding="utf-8"))
    sim_table = dict(raw.get("sim", {}))
    sim_table.update(
        arrival_rate_per_min=0.0063,
        horizon_min=180.0,
        cancel_prob=0.3,
        cancel_time_dist="uniform",
        correlation_rho=0.0,
    )
    cell = _cell(config_id=config_id, methods=tuple(methods), seeds=tuple(seeds), simulate=True)
    return dataclasses.replace(cell, sim_params=_sim_from(sim_table))


def _competitor_context(tmp_path, run_id, methods, config_id="S9R_COMP_p030"):
    spec = dataclasses.replace(
        _spec(run_id, config_ids=(config_id,), method_ids=tuple(methods)),
        method_roles={m: method_role_for(m) for m in methods},
    )
    return create_run_context(
        spec,
        role="development",
        amendment={"amendment_version": 1, "status": "approved"},
        output_root=tmp_path,
        in_process=True,
    )


def _read_events(context):
    path = context.run_dir / "recovery" / "s9r_recovery_solver_events.csv"
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.criteria("11.18", "11.26")
def test_canonical_competitor_config_ids_and_the_three_config_files():
    from evaluation.s9.config import (
        CANONICAL_CONFIG_IDS,
        S9R_COMPETITOR_CONFIG_IDS,
        S9R_COMPETITOR_FINAL_CONFIG_IDS,
        S9R_COMPETITOR_TUNING_CONFIG_IDS,
        validate_config_id,
        validate_seed_role,
    )

    assert set(S9R_COMPETITOR_CONFIG_IDS) <= CANONICAL_CONFIG_IDS
    assert {"S9R_p020", "S9R_p030"} <= CANONICAL_CONFIG_IDS  # historical ids stay
    for config_id in S9R_COMPETITOR_CONFIG_IDS:
        assert validate_config_id(config_id) == config_id
    assert validate_seed_role("S9R_COMP_p030", [1300]) == "development"
    assert validate_seed_role("S9R_TUNE_p030", [1300]) == "development"
    assert validate_seed_role("S9R_FINAL_p030", [1500]) == "recovery"
    with pytest.raises(Exception):
        validate_seed_role("S9R_FINAL_p030", [1300])

    dev = load_s9_config(DEV_CONFIG, enforce_method_roles=True)
    tune = load_s9_config(TUNE_CONFIG, enforce_method_roles=True)
    final = load_s9_config(FINAL_CONFIG, enforce_method_roles=True)
    assert dev.config_ids == ("S9R_COMP_p020", "S9R_COMP_p030")
    assert tune.config_ids == tuple(S9R_COMPETITOR_TUNING_CONFIG_IDS)
    assert final.config_ids == tuple(S9R_COMPETITOR_FINAL_CONFIG_IDS)
    assert (dev.seed_role, tune.seed_role, final.seed_role) == (
        "development", "development", "recovery",
    )
    assert dev.seeds == tuple(range(1300, 1330))
    assert tune.seeds == tuple(range(1300, 1310))
    assert final.seeds == tuple(range(1500, 1700))
    # The tuning config holds exactly the nine grid ids and nothing else.
    assert tune.methods == tuple(ROLLING_GRID_METHOD_IDS)
    # Development ids vs final ids; no grid id outside tuning; no pending alias
    # in development; no S9D id in the protected final config.
    assert all(m.startswith(("S9D-Recovery-", "B", "Proposed")) for m in dev.methods)
    assert not set(dev.methods) & set(ROLLING_GRID_METHOD_IDS)
    assert "S9D-Recovery-Rolling" in dev.methods and "S9-Recovery-Rolling" not in dev.methods
    assert all(not m.startswith("S9D-") for m in final.methods)
    assert {"S9-Recovery-LQ-Greedy", "S9-Recovery-CPSAT", "S9-Recovery-Rolling"} <= set(final.methods)
    assert not set(final.methods) & set(ROLLING_GRID_METHOD_IDS)
    # The historical config is untouched and has no competitor.
    historical = load_s9_config(S9_CONFIG_DIR / "s9_recovery.toml", enforce_method_roles=True)
    assert historical.config_ids == ("S9R_p020", "S9R_p030")
    assert not any("Recovery-LQ" in m or "CPSAT" in m or "Rolling" in m for m in historical.methods)
    for config in (dev, tune):
        assert max(config.seeds) < 1400


@pytest.mark.criteria("11.26", "13.1")
def test_roles_dynamic_rules_and_cells_for_competitor_configs():
    dev = load_s9_config(DEV_CONFIG, enforce_method_roles=True)
    tune = load_s9_config(TUNE_CONFIG, enforce_method_roles=True)
    final = load_s9_config(FINAL_CONFIG, enforce_method_roles=True)
    for method in COMPETITOR_DEV_IDS + ("S9-Recovery-CPSAT", "S9D-Recovery-Rolling"):
        assert method_role_for(method) == "mechanism_competitor"
    for method in tune.methods:
        assert method_role_for(method) == "mechanism_competitor"
        assert dynamic_rule_for(method) == "rolling_cpsat"
    assert dynamic_rule_for("S9-Recovery-LQ-Greedy") == "LQ_greedy"
    assert dynamic_rule_for("S9D-Recovery-LQ-Greedy") == "LQ_greedy"
    assert dynamic_rule_for("S9-Recovery-CPSAT") == "CPSAT_global"
    assert dynamic_rule_for("S9-Recovery-Rolling") == "rolling_cpsat"
    # S9D- main/control/variant rows keep the dynamic rule and role of their
    # final counterparts.
    for suffix in ("Main", "no_recovery", "no_arrival_repair", "NER", "GR", "BLR"):
        assert dynamic_rule_for(f"S9D-Recovery-{suffix}") == dynamic_rule_for(
            f"S9-Recovery-{suffix}"
        )
        assert method_role_for(f"S9D-Recovery-{suffix}") == method_role_for(
            f"S9-Recovery-{suffix}"
        )
    assert dynamic_rule_for("B3") == "B3" and dynamic_rule_for("B5") == "not_applicable"
    for config, role in ((dev, "development"), (tune, "development"), (final, "recovery")):
        cells = resolve_cells(config, run_type=role)
        assert all(cell.simulate and cell.sim_params is not None for cell in cells)
    assert {c.config_id: c.sim_params.cancel_prob for c in resolve_cells(dev, run_type="development")} == {
        "S9R_COMP_p020": 0.2,
        "S9R_COMP_p030": 0.3,
    }
    (tune_cell,) = resolve_cells(tune, run_type="development")
    assert tune_cell.seeds == tuple(range(1300, 1310)) and tune_cell.sim_params.cancel_prob == 0.3
    # Competitor development runs publish the full recovery output set,
    # including the solver-event file, even though experiment is S9D.
    spec = dataclasses.replace(
        _spec("req", config_ids=("S9R_COMP_p030",), method_ids=COMPETITOR_DEV_IDS)
    )
    required = _required_outputs_for(spec)
    assert "recovery/s9r_recovery_solver_events.csv" in required
    assert "recovery/s9r_recovery_raw.csv" in required
    assert not any(name.startswith("static/") for name in required)


@pytest.mark.criteria("11.23", "13.7")
def test_competitor_run_writes_solver_events_roles_labels_and_blank_bounds(tmp_path):
    methods = ("S9D-Recovery-Main", *COMPETITOR_DEV_IDS)
    context = _competitor_context(tmp_path, "comp-run", methods)
    rows = run_cells(
        context,
        [_recovery_cell(methods, seeds=(1300, 1301))],
        method_roles=context.spec.method_roles,
        write_outputs=True,
    )
    by_method = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)
    assert set(by_method) == set(methods)
    for method, group in by_method.items():
        assert {r["family_id"] for r in group} == {"S9_DEVELOPMENT"}
        assert {r["run_id"] for r in group} == {"comp-run"}
    assert {r["dynamic_rule"] for r in by_method["S9D-Recovery-Main"]} == {"Proposed"}
    assert {r["dynamic_rule"] for r in by_method["S9D-Recovery-LQ-Greedy"]} == {"LQ_greedy"}
    assert {r["dynamic_rule"] for r in by_method["S9D-Recovery-CPSAT"]} == {"CPSAT_global"}
    assert {r["dynamic_rule"] for r in by_method["S9D-Recovery-Rolling-H60-D15"]} == {"rolling_cpsat"}
    for method in COMPETITOR_DEV_IDS:
        assert {r["method_role"] for r in by_method[method]} == {"mechanism_competitor"}
        assert all(r["solver_bound"] in ("", None) for r in by_method[method])
        assert all(r["event_replay_mismatch"] is False or r["event_replay_mismatch"] == "False"
                   for r in by_method[method])
    # LQ-Greedy has no solver channel: blank status fields.
    assert all(r["solver_status"] in ("", None) and r["exact_label"] in ("", None)
               for r in by_method["S9D-Recovery-LQ-Greedy"])
    events = _read_events(context)
    assert events and all(
        e["method"] in {"S9D-Recovery-CPSAT", "S9D-Recovery-Rolling-H60-D15"} for e in events
    )
    assert all(e["run_id"] == "comp-run" and e["config_id"] == "S9R_COMP_p030" for e in events)
    assert {e["reason"] for e in events} <= {
        "optimal_applied", "feasible_non_exact_applied", "no_solve_attempted",
        "solver_failed_post_direct_retained",
    }
    # Integer fields stay integers; every solver replication has a trace; the
    # raw status is exactly the multi-solve aggregation of its own trace.
    for event in events:
        if event["reason"] != "no_solve_attempted":
            assert "." not in event["event_index"] and "." not in event["event_time_s"]
    for method in ("S9D-Recovery-CPSAT", "S9D-Recovery-Rolling-H60-D15"):
        for row in by_method[method]:
            trace = [e for e in events if e["method"] == method and int(e["seed"]) == int(row["seed"])]
            assert trace, f"no trace for {method}/{row['seed']}"
            reasons = {e["reason"] for e in trace}
            if reasons == {"no_solve_attempted"}:
                assert row["solver_status"] in ("", None)
                assert row["exact_label"] == "not_applicable"
            elif reasons == {"optimal_applied"}:
                assert (row["solver_status"], row["exact_label"]) == ("OPTIMAL", "exact")
            else:
                assert (row["solver_status"], row["exact_label"]) == ("FEASIBLE", "non_exact")
    for e in events:
        if e["method"].endswith("H60-D15") and e["reason"] != "no_solve_attempted":
            assert (e["H"], e["Delta"]) == ("60", "15")
        if e["method"].endswith("CPSAT"):
            assert e["H"] == "" and e["Delta"] == ""
    assert context.failures.rows == []


@pytest.mark.criteria("11.23")
def test_run_without_a_solver_competitor_has_a_header_only_event_file(tmp_path):
    methods = ("S9D-Recovery-LQ-Greedy",)
    context = _competitor_context(tmp_path, "lq-only", methods)
    run_cells(
        context, [_recovery_cell(methods)], method_roles=context.spec.method_roles,
        write_outputs=True,
    )
    assert _read_events(context) == []
    header = (context.run_dir / "recovery" / "s9r_recovery_solver_events.csv").read_text().splitlines()[0]
    assert header == ",".join(s9_runner.S9_RECOVERY_SOLVER_EVENT_COLUMNS)
    assert (context.run_dir / "recovery" / "s9r_recovery_solver_events.manifest.json").is_file()


@pytest.mark.criteria("13.7")
def test_solver_failed_is_reported_excluded_and_not_a_d38_failure(tmp_path, monkeypatch):
    """An INFEASIBLE solve (for example from the fixed-holder rule) is reported
    in the trace and failures, excludes the replication, and is never hidden."""
    import engine.methods.s9_recovery_competitors as comp

    original = comp._solve_two_stage

    def infeasible(b5, solver, info, S):
        _raw, real_info = original(b5, solver, info, S)
        return (), {**real_info, "label": "failed", "status": "INFEASIBLE", "bound": None}

    monkeypatch.setattr(comp, "_solve_two_stage", infeasible)
    methods = ("S9D-Recovery-CPSAT",)
    context = _competitor_context(tmp_path, "failed-solve", methods)
    cell = _recovery_cell(methods, seeds=(1301,))
    rows = run_cells(
        context, [cell], method_roles=context.spec.method_roles, write_outputs=True
    )
    assert rows == []  # no raw row is published
    failed = [f for f in context.failures.rows if f["failure_type"] == "solver_failed"]
    assert len(failed) == 1 and failed[0]["method"] == "S9D-Recovery-CPSAT"
    assert "INFEASIBLE" in failed[0]["description"] or "failed" in failed[0]["description"]
    assert context.failures.consecutive_excluded == 0  # D38 untouched
    events = _read_events(context)
    assert any(e["reason"] == "solver_failed_post_direct_retained"
               and e["solver_status"] == "INFEASIBLE" and e["applied"] == "False"
               for e in events)


@pytest.mark.criteria("13.7")
def test_timeout_and_worker_error_write_markers_and_count_for_d38(tmp_path, monkeypatch):
    methods = ("S9D-Recovery-CPSAT", "S9D-Recovery-LQ-Greedy")
    context = _competitor_context(tmp_path, "markers", methods)
    outcomes = iter(
        [
            s9_runner._WorkerOutcome(failure_type="timeout", description="slow"),
            s9_runner._WorkerOutcome(failure_type="error", description="boom"),
            s9_runner._WorkerOutcome(failure_type="timeout", description="slow"),
        ]
    )
    monkeypatch.setattr(
        s9_runner, "run_dynamic_worker", lambda *a, **k: next(outcomes)
    )
    cell = _recovery_cell(methods, seeds=(1300, 1301))
    from evaluation.s9.runner import run_heuristic_replication

    for method, seed in (("S9D-Recovery-CPSAT", 1300), ("S9D-Recovery-CPSAT", 1301),
                         ("S9D-Recovery-LQ-Greedy", 1300)):
        assert run_heuristic_replication(
            context, cell, method, seed, method_role="mechanism_competitor",
            resolved_method_id="S9-V4-LS",
        ) is None
    markers = context.solver_event_rows
    assert [(m["method"], m["seed"], m["reason"]) for m in markers] == [
        ("S9D-Recovery-CPSAT", 1300, "timeout"),
        ("S9D-Recovery-CPSAT", 1301, "worker_error"),
    ]  # LQ-Greedy has no solver channel, so no marker
    assert all(m["applied"] is False and m["event_index"] is None for m in markers)
    assert context.failures.consecutive_excluded == 3


@pytest.mark.criteria("13.7", "11.26")
def test_replication_without_a_solver_trace_prevents_publication(tmp_path, monkeypatch):
    methods = ("S9D-Recovery-CPSAT",)
    context = _competitor_context(tmp_path, "no-trace", methods)
    real = s9_runner.dynamic_worker

    def strip(payload):
        result = real(payload)
        return dataclasses.replace(result, solver_trace=())

    monkeypatch.setattr(s9_runner, "dynamic_worker", strip)
    with pytest.raises(SolverTraceMissingError):
        run_cells(
            context, [_recovery_cell(methods)], method_roles=context.spec.method_roles,
            write_outputs=True,
        )
    assert context.status == "incomplete"
    assert not (context.run_dir / "recovery" / "s9r_recovery_raw.csv").exists()


# -- runner addendum path ----------------------------------------------------
def _spec_dir_with_addendum(tmp_path, *, approved=True, mutate=None):
    """Tmp spec dir: real v1 + the real addendum content, approved on demand,
    with the recorded hash of every competitor config file recomputed."""
    spec = tmp_path / "spec"
    spec.mkdir()
    shutil.copy2(SPEC_DIR / "amendment.json", spec / "amendment.json")
    data = json.loads(RECOVERY_ADDENDUM_PATH.read_text(encoding="utf-8"))
    if approved:
        data.update(
            status="approved", approved_by="Saul", approval_date="2026-12-05", active=True
        )
    else:  # revert the (approved) real file to its pre-approval draft state
        data.update(status="draft", approved_by=None, approval_date=None, active=False)
    data["recovery_config_sha256"] = {
        path: sha256_file(ROOT / path) for path in data["recovery_config_sha256"]
    }
    if mutate is not None:
        mutate(data)
    path = spec / RECOVERY_ADDENDUM_FILENAME
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return spec, path, sha256_file(path)


def _run(config, tmp_path, spec, addendum, digest, **kwargs):
    return run_s9_config(
        config,
        run_type="development",
        run_id="guard-run",
        startup_gate=lambda: True,
        spec_dir=spec,
        development_root=tmp_path / "dev",
        confirmatory_root=tmp_path / "results_v4",
        output_root=tmp_path / "out",
        in_process=True,
        recovery_addendum_path=addendum,
        recovery_addendum_sha256=digest,
        **kwargs,
    )


def _no_writes(tmp_path):
    return not (tmp_path / "out").exists() and not (tmp_path / "dev").exists()


@pytest.mark.criteria("1.14", "11.18")
def test_runner_refuses_draft_missing_unnamed_and_mutated_addenda_before_any_write(tmp_path):
    spec, path, digest = _spec_dir_with_addendum(tmp_path, approved=False)
    with pytest.raises(AmendmentValidationError, match="not 'approved'"):
        _run(TUNE_CONFIG, tmp_path, spec, path.name, digest)
    assert _no_writes(tmp_path)
    (tmp_path / "ok").mkdir()
    approved_spec, approved_path, approved_digest = _spec_dir_with_addendum(
        tmp_path / "ok", approved=True
    )
    with pytest.raises(AmendmentMissingError):
        _run(TUNE_CONFIG, tmp_path, approved_spec, None, None)  # names no addendum
    with pytest.raises(AmendmentMutationError):
        _run(TUNE_CONFIG, tmp_path, approved_spec, approved_path.name, "0" * 64)
    assert _no_writes(tmp_path)
    # A competitor config is refused when its recorded hash differs.
    def wrong_hash(data):
        data["recovery_config_sha256"][
            "evaluation/configs/s9/s9_recovery_rolling_tuning.toml"
        ] = "e" * 64

    (tmp_path / "bad").mkdir()
    bad_spec, bad_path, bad_digest = _spec_dir_with_addendum(
        tmp_path / "bad", approved=True, mutate=wrong_hash
    )
    with pytest.raises(AmendmentMutationError, match="config SHA-256"):
        _run(TUNE_CONFIG, tmp_path, bad_spec, bad_path.name, bad_digest)
    assert _no_writes(tmp_path)


@pytest.mark.criteria("2.10", "11.19", "13.10")
def test_only_the_tuning_config_runs_before_rolling_selection(tmp_path, monkeypatch):
    spec, path, digest = _spec_dir_with_addendum(tmp_path)
    calls = []

    def capture(context, cells, **kwargs):
        calls.append(cells)
        return []

    monkeypatch.setattr(s9_runner, "run_cells", capture)
    # The development competitor config needs rolling_selection.json.
    with pytest.raises(AmendmentMissingError, match="rolling_selection.json is missing"):
        _run(DEV_CONFIG, tmp_path, spec, path.name, digest)
    assert calls == [] and _no_writes(tmp_path)
    # Before task 19 the module constants were unset, so even an artifact
    # could not satisfy the guard (fail closed). Task 19 set them.
    import engine.methods.s9_recovery_competitors as comp

    assert (comp.SELECTED_H_MINUTES, comp.SELECTED_DELTA_MINUTES) == (120, 30)
    # The tuning config passes every guard and reaches run_cells with exactly
    # the nine grid ids on seeds 1300-1309 at p=0.30.
    outcome = _run(TUNE_CONFIG, tmp_path, spec, path.name, digest)
    assert len(calls) == 1
    (cell,) = calls[0]
    assert cell.config_id == "S9R_TUNE_p030"
    assert cell.methods == tuple(ROLLING_GRID_METHOD_IDS)
    assert cell.seeds == tuple(range(1300, 1310)) and max(cell.seeds) < 1400
    assert cell.sim_params.cancel_prob == 0.3
    assert outcome.run_id == "guard-run"


@pytest.mark.criteria("2.10", "11.19")
def test_full_development_runs_after_a_matching_rolling_selection(tmp_path, monkeypatch):
    import engine.methods.s9_recovery_competitors as comp

    spec, path, digest = _spec_dir_with_addendum(tmp_path)
    addendum = json.loads(path.read_text())
    selection = addendum["parameter_selection"]
    record = addendum["development_selection_record"]
    dev_root = tmp_path / "dev"
    dev_root.mkdir()
    artifact = {
        "selected_h_minutes": 60,
        "selected_delta_minutes": 30,
        "grid_runs": [],
        "tuning_config_id": selection["tuning_config_id"],
        "tuning_config_sha256": sha256_file(TUNE_CONFIG),
        "selection_metric": selection["selection_metric"],
        "tie_break": selection["tie_break"],
        "grid_eligibility": {},
        "selected_constants_sha256": rolling_constants_sha256(60, 30),
        "development_selection_record_path": record["path"],
        "development_selection_record_sha256": record["sha256"],
        "utc_timestamp": "2026-12-06T00:00:00Z",
        "development_report_path": "rolling_selection_report.md",
    }
    selection_file = dev_root / ROLLING_SELECTION_FILENAME
    selection_file.write_text(json.dumps(artifact), encoding="utf-8")
    calls = []
    monkeypatch.setattr(s9_runner, "run_cells", lambda context, cells, **k: calls.append(cells) or [])
    # Artifact exists but the module constants are still None: refused.
    monkeypatch.setattr(comp, "SELECTED_H_MINUTES", None)
    monkeypatch.setattr(comp, "SELECTED_DELTA_MINUTES", None)
    with pytest.raises(AmendmentMutationError, match="module constants"):
        _run(DEV_CONFIG, tmp_path, spec, path.name, digest)
    assert calls == []
    monkeypatch.setattr(comp, "SELECTED_H_MINUTES", 60)
    monkeypatch.setattr(comp, "SELECTED_DELTA_MINUTES", 30)
    _run(DEV_CONFIG, tmp_path, spec, path.name, digest)
    assert len(calls) == 1
    assert [c.config_id for c in calls[0]] == ["S9R_COMP_p020", "S9R_COMP_p030"]
    assert all(c.seeds == tuple(range(1300, 1330)) for c in calls[0])


@pytest.mark.criteria("11.19", "13.10")
def test_tuning_config_may_use_only_seeds_1300_to_1309():
    from evaluation.s9.amendment_guard import assert_config_matches_amendment
    from evaluation.s9.seed_guard import SeedRoleError, validate_config_seed_list

    tune = load_s9_config(TUNE_CONFIG, enforce_method_roles=True)
    assert validate_config_seed_list(tune, role="development") == tuple(range(1300, 1310))
    for bad in (tuple(range(1300, 1330)), tuple(range(1301, 1311)), tuple(range(1400, 1410))):
        broken = {"seeds": bad, "seed_role": "development", "config_ids": tune.config_ids}
        with pytest.raises((SeedRoleError, Exception)):
            validate_config_seed_list(broken, role="development")
        with pytest.raises(AmendmentError):
            assert_config_matches_amendment(
                broken, json.loads((SPEC_DIR / "amendment.json").read_text()),
                role="development",
            )
    # The full development list is unchanged for every other development id.
    full = {"seeds": tuple(range(1300, 1330)), "seed_role": "development",
            "config_ids": ("S9R_COMP_p030",)}
    assert validate_config_seed_list(full, role="development") == tuple(range(1300, 1330))
    with pytest.raises(Exception):
        validate_config_seed_list(
            {**full, "seeds": tuple(range(1300, 1310))}, role="development"
        )


@pytest.mark.criteria("1.14")
def test_cli_forwards_the_addendum_path_and_hash(monkeypatch):
    seen = {}

    def fake(config, **kwargs):
        seen.update(kwargs)
        return s9_runner.S9RunOutcome(
            run_id="x", run_dir=None, status="incomplete", exit_code=0
        )

    monkeypatch.setattr(s9_runner, "run_s9_config", fake)
    code = s9_runner.main(
        [
            "--config", str(TUNE_CONFIG),
            "--run-type", "development",
            "--recovery-addendum-path", "amendment_recovery.json",
            "--recovery-addendum-sha256", "a" * 64,
        ]
    )
    assert code == 0
    assert seen["recovery_addendum_path"] == "amendment_recovery.json"
    assert seen["recovery_addendum_sha256"] == "a" * 64


@pytest.mark.criteria("2.10", "11.19")
def test_method_filter_runs_one_grid_id_and_refuses_bad_filters(tmp_path, monkeypatch):
    from evaluation.s9.config import S9ConfigError
    spec, path, digest = _spec_dir_with_addendum(tmp_path)
    calls = []

    def capture(context, cells, **kwargs):
        calls.append(cells)
        return []

    monkeypatch.setattr(s9_runner, "run_cells", capture)
    one = ROLLING_GRID_METHOD_IDS[3]
    _run(TUNE_CONFIG, tmp_path, spec, path.name, digest, method_filter=[one])
    (cell,) = calls[0]
    assert cell.methods == (one,)
    assert cell.seeds == tuple(range(1300, 1310))
    # Bad filters are refused before any write.
    for bad in ([], ["S9D-Recovery-Rolling-H1-D1"], [one, one]):
        with pytest.raises(S9ConfigError):
            _run(TUNE_CONFIG, tmp_path, spec, path.name, digest, method_filter=bad)
    assert len(calls) == 1
# ---------------------------------------------------------------------------
# Task 20: cross-process determinism of claims, reports and code hashes
# ---------------------------------------------------------------------------
import subprocess  # noqa: E402
import sys  # noqa: E402

_REPORT_PROBE = r"""
import json, tempfile
from pathlib import Path
from evaluation.s9 import claims, runner
from tests.s9.test_schemas_manifests import (
    RESULTS_V3, _holm_row, _make_run, _runtime_raw, _stats_row,
)

ids = ("B1", "S9D-Recovery-Main", "S9D-Recovery-CPSAT", "S9-Recovery-Rolling")
raw = _runtime_raw()
summary = claims.build_runtime_summary(
    raw, run_id="r", evidence_status="development-only", n_planned={"S9R_COMP_p030": 6})
report = claims.build_paired_counter_report(
    raw, [("S9D-Recovery-Main", "S9D-Recovery-CPSAT")], run_id="r",
    evidence_status="development-only", metrics=("runtime_s", "runtime_total_s", "kept_moves"))
sens = claims.build_sensitivity_register(RESULTS_V3)
with tempfile.TemporaryDirectory() as tmp:
    run_dir = _make_run(Path(tmp))
    src = claims.load_claim_source(run_dir, "reports/s9r_recovery_mechanism_stats.csv")
    claim = claims.build_pair_claim(
        src, _stats_row("mechanism"), _holm_row("mechanism"), kind="mechanism",
        paper_location="t", evidence_status="development-only")
print(json.dumps({
    "hashes": runner.method_code_sha256_map(ids),
    "competitor_hashes": runner.competitor_method_code_hashes(ids),
    "summary": summary.to_dict("records"),
    "report": report.to_dict("records"),
    "sensitivity": sens.to_dict("records"),
    "claim": claim,
    "scalability": claims.scalability_statement(RESULTS_V3),
}, sort_keys=True, default=str))
"""


@pytest.mark.criteria("7.2", "12.1", "12.4", "13.9")
def test_claims_reports_and_code_hashes_are_cross_process_deterministic():
    import os

    root = Path(__file__).resolve().parents[2]
    outputs = []
    for hash_seed in ("1", "2", "3"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["HYPOTHESIS_PROFILE"] = "solver"
        completed = subprocess.run(
            [sys.executable, "-c", _REPORT_PROBE],
            cwd=root, env=env, check=True, capture_output=True, text=True,
        )
        outputs.append(json.loads(completed.stdout))
    assert outputs[0] == outputs[1] == outputs[2]
    assert outputs[0]["report"][0]["interval_method"] == "BCa"
