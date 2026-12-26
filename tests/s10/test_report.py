"""S10 task 12: tables, figures, report generator and package manifest.

Covers R3.9, R3.11, R4.7 to R4.9, R5.4, R5.13, R5.16, R5.17, R6.20, R6.22, R7.6, R7.7, R8.11, R8.13, R9.18,
R11.11, R12.13, R13.7, R14.6, R14.8, R16.10, R18.7 to R18.11, R19.6, R19.7, R21.9 to R21.11.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from evaluation.s10 import constants as C
from evaluation.s10.analysis import analyze
from evaluation.s10.analysis.common import Plan
from evaluation.s10.analysis.figures import factor_figure
from evaluation.s10.analysis.package import LEFT_TO_SAUL, build_package_manifest
from evaluation.s10.analysis.report import REQUIRED_TABLES, ReportInputError, build_report, render_table
from evaluation.s10.analysis.tables import (
    FACTOR_BY_CELL,
    build_arrivals_cancellations,
    build_counters,
    build_eligibility_network,
    build_factor_tables,
    build_overlaps,
    build_rolling_status,
    factor_slug,
)
from evaluation.s10.guards.freeze import s10_file_hashes
from evaluation.s10.observer import COUNTER_DEFINITIONS
from tests.s10.helpers.ledger import FAST_CFG, fake_final_run
from tests.s10.helpers.raw_tables import make_raw_table, small_plan

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

#: every requirement the report must state (task 12 list).
REPORT_REQUIREMENTS = (
    "3.9", "3.11", "4.7", "4.8", "4.9", "5.4", "5.13", "5.16", "5.17", "6.20", "6.22", "7.6", "7.7", "8.11",
    "8.13", "9.18", "11.11", "12.13", "13.7", "13.8", "14.6", "14.8", "16.10", "19.6", "19.7", "21.9", "21.10", "21.11",
)


@pytest.fixture(scope="module")
def final_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("report_run")
    run_dir, results_root = fake_final_run(root)
    return run_dir, results_root, root


def _v2() -> dict:
    return {
        "approval_date": "2026-12-10",
        "analysis_script_sha256": s10_file_hashes()["analysis"],
        "extension_seeds_by_cell": {"S10_BASE": [1900, 1901], "S10_TAU075": [], "S10_GAM050": []},
        "q_by_cell": {"S10_TAU075": 0.5, "S10_GAM050": 0.0},
    }


# -- tables and figures ---------------------------------------------------------------------


def test_factor_map_equals_the_loaded_cells():
    from evaluation.s10.config import load_cells

    assert {c.config_id: c.factor for c in load_cells("pilot")} == dict(FACTOR_BY_CELL)
    assert set(FACTOR_BY_CELL) == set(C.CELL_IDS)


@pytest.mark.criteria("S10-R18.7", "S10-R18.8", "S10-R9.18", "S10-R3.9", "S10-R5.16")
def test_a_fixture_run_writes_every_table_and_one_figure_per_factor_with_manifests(final_run):
    run_dir, _, _ = final_run
    names = {p.name for p in (run_dir / "analysis").glob("*.csv")}
    for expected in (
        "s10_counters.csv", "s10_eligibility_network.csv", "s10_arrivals_cancellations.csv", "s10_overlaps.csv",
        "s10_rolling_solver_status.csv", "s10_factor_tau.csv", "s10_factor_gamma.csv", "s10_reliability.csv",
        "s10_summary.csv", "s10_family_stats.csv", "s10_family_holm_check.csv", "s10_change_from_baseline.csv",
        "s10_failures_table.csv", "s10_reading_rules.csv", "s10_timing.csv",
    ):
        assert expected in names, expected
    for csv in (run_dir / "analysis").glob("*.csv"):
        assert csv.with_suffix(".manifest.json").is_file(), csv.name
    pngs = sorted((run_dir / "figures").glob("*.png"))
    assert {p.name for p in pngs} == {"s10_factor_tau.png", "s10_factor_gamma.png"}
    for png in pngs:
        assert png.read_bytes().startswith(PNG_MAGIC)
        manifest = json.loads(png.with_suffix(".manifest.json").read_text())
        assert "figures.py" in manifest["figure_script"] and manifest["evidence_label"] == "descriptive"
        assert manifest["source_csv"] and manifest["run_id"] == run_dir.name


def test_counters_table_has_one_row_per_counter_with_units_and_not_applicable_status():
    plan = small_plan(cells=("S10_BASE",), methods=(C.METHOD_LR, C.METHOD_B1))
    raw, _ = make_raw_table(plan, p_missing=0.0, extension_seeds=())
    raw["cx_events_handled"] = 2
    raw.loc[raw["method"] == C.METHOD_B1, "cx_multi_game_records"] = "not_applicable"
    raw["cx_gamma_sel_cancel"] = "not_published"
    table = build_counters(raw, plan)
    assert len(table) == 2 * len(COUNTER_DEFINITIONS)
    row = table[(table["method"] == C.METHOD_LR) & (table["counter"] == "cx_events_handled")].iloc[0]
    assert row["total"] == 2 * len(plan.planned_seeds) and row["unit"] == COUNTER_DEFINITIONS["cx_events_handled"]["unit"] and row["status"] == "total"
    na = table[(table["method"] == C.METHOD_B1) & (table["counter"] == "cx_multi_game_records")].iloc[0]
    assert pd.isna(na["total"]) and na["status"] == "not applicable"
    assert (table[table["counter"] == "cx_gamma_sel_cancel"]["status"] == "not published").all()
    assert bool(table[table["counter"] == "cx_excl_readded"]["must_be_zero"].iloc[0])


def test_descriptor_tables_equal_direct_computation():
    plan = small_plan(cells=("S10_BASE", "S10_PL_UNIFORM"), methods=(C.METHOD_LR, C.METHOD_B1))
    raw, _ = make_raw_table(plan, p_missing=0.0, extension_seeds=())
    seeds = list(plan.planned_seeds)
    edges = {("S10_BASE", s): 100 + s % 7 for s in seeds} | {("S10_PL_UNIFORM", s): 80 + s % 5 for s in seeds}
    raw["eligible_edges_initial"] = [edges[(c, int(s))] for c, s in zip(raw["config_id"], raw["seed"])]
    raw["same_pitch_overlap_pairs"] = [int(s) % 4 for s in raw["seed"]]
    raw["expected_arrivals"] = 10.0
    raw["realised_arrivals"] = [float(int(s) % 3 + 9) for s in raw["seed"]]
    raw["rolling_solves_optimal"] = 2
    raw["rolling_solves_feasible"] = 1
    raw["rolling_solves_failed"] = 0
    elig = build_eligibility_network(raw, plan, FAST_CFG).set_index("config_id")
    expected_diff = sum(edges[("S10_PL_UNIFORM", s)] - edges[("S10_BASE", s)] for s in seeds) / len(seeds)
    assert elig.loc["S10_PL_UNIFORM", "mean_diff_vs_baseline"] == pytest.approx(expected_diff)
    assert elig.loc["S10_PL_UNIFORM", "n_paired"] == len(seeds) and elig.loc["S10_BASE", "ci_undefined_reason"] == "Baseline_Cell"
    assert elig.loc["S10_PL_UNIFORM", "ci_low"] <= expected_diff <= elig.loc["S10_PL_UNIFORM", "ci_high"]
    over = build_overlaps(raw, plan).set_index("config_id")
    assert over.loc["S10_BASE", "max_same_pitch_overlap_pairs"] == max(s % 4 for s in seeds)
    assert over.loc["S10_BASE", "mean_same_pitch_overlap_pairs"] == pytest.approx(sum(s % 4 for s in seeds) / len(seeds))
    arr = build_arrivals_cancellations(raw, plan, cancel_probs={"S10_BASE": 0.3}, initial_players={"S10_BASE": 500}).set_index("config_id")
    assert arr.loc["S10_BASE", "mean_arrivals_per_initial_player"] == pytest.approx(arr.loc["S10_BASE", "mean_realised_arrivals"] / 500)
    assert arr.loc["S10_BASE", "cancel_prob"] == 0.3
    roll = build_rolling_status(raw, plan)  # these plans have no Rolling method
    assert roll.empty
    plan_r = small_plan(cells=("S10_BASE",), methods=(C.METHOD_LR, C.METHOD_ROLLING))
    raw_r, _ = make_raw_table(plan_r, p_missing=0.0, extension_seeds=())
    raw_r["rolling_solves_optimal"], raw_r["rolling_solves_feasible"], raw_r["rolling_solves_failed"] = 2, 1, 0
    roll = build_rolling_status(raw_r, plan_r)
    assert roll.iloc[0]["solves_optimal"] == 2 * len(plan_r.planned_seeds) and roll.iloc[0]["solves_total"] == 3 * len(plan_r.planned_seeds)


def test_factor_tables_group_cells_by_factor_and_figures_are_png(final_run):
    run_dir, _, _ = final_run
    change = pd.read_csv(run_dir / "analysis" / "s10_change_from_baseline.csv")
    tables = build_factor_tables(change, small_plan())
    assert set(tables) == {"tau", "gamma"}
    assert set(tables["tau"]["config_id"]) == {"S10_TAU075"} and tables["tau"]["factor"].eq("tau").all()
    assert factor_slug("cancellation pattern") == "cancellation_pattern"
    assert factor_figure(tables["tau"], "tau").startswith(PNG_MAGIC)


# -- report ---------------------------------------------------------------------------------


@pytest.mark.criteria("S10-R13.7", "S10-R19.6", "S10-R19.7", "S10-R21.9", "S10-R21.11", "S10-R16.10")
def test_report_has_every_required_statement_with_a_source_and_row_filter(final_run):
    run_dir, _, _ = final_run
    text, statements = build_report(run_dir, v2=_v2(), v1={"approval_date": "2026-12-09"}, freeze_record={"code_git_commit": "abc123"}, v1_commit="def456")
    assert {s.requirement for s in statements} >= set(REPORT_REQUIREMENTS)
    for s in statements:
        assert s.source and s.row_filter
        assert f"{s.text} (R{s.requirement})" in text
    # every statement is followed by its source line
    blocks = re.findall(r"\(R[0-9.]+\)\n\nSource: `[^`]+`; row filter: [^\n]+\.\n", text)
    assert len(blocks) == len(statements)
    assert "synthetic San Francisco instances" in text and "exploratory" in text
    assert "abc123" in text and "def456" in text and "2026-12-09" in text and "2026-12-10" in text
    assert "168 Defined_Seeds out of 200" in text
    assert "no correction is applied across Cells" in text
    assert "not a tested finding" in text or "unverified" in text


@pytest.mark.criteria("S10-R16.10", "S10-R14.8", "S10-R6.22", "S10-R5.4")
def test_missing_inputs_are_marked_unverified_not_invented(final_run):
    run_dir, _, _ = final_run
    text, _ = build_report(run_dir)
    assert text.count("unverified") >= 5
    assert "S10_Amendment_V2" in text and "the freeze record" in text and "stream_build_timing.csv" in text


def test_report_reads_diagnostic_and_stream_timing_when_supplied(final_run, tmp_path):
    run_dir, _, _ = final_run
    diag = tmp_path / "diag"
    (diag / "diagnostic").mkdir(parents=True)
    pd.DataFrame([{"reading": "consistent", "text": "Global-CP emptied 3 games."}]).to_csv(diag / "diagnostic" / "diag_statement.csv", index=False)
    stream = tmp_path / "stream.csv"
    pd.DataFrame(
        [{"config_id": "S10_AR_PEAK", "arrival_mode": "peak_hour", "stream_builder": "peak", "seed": s, "stream_build_s": 0.01 * (s + 1)} for s in range(4)]
    ).to_csv(stream, index=False)
    text, _ = build_report(run_dir, diagnostic_dir=diag, stream_timing_csv=stream)
    assert "Global-CP emptied 3 games." in text and "consistent" in text and "mean_stream_build_s" in text


@pytest.mark.criteria("S10-R19.6", "S10-R12.13")
def test_shortfalls_and_extension_cells_come_from_the_tables_and_v2(final_run):
    run_dir, _, _ = final_run
    rel = pd.read_csv(run_dir / "analysis" / "s10_reliability.csv")
    n_short = int((~rel["gate_passed"].astype(bool)).sum())
    text, _ = build_report(run_dir, v2=_v2())
    assert f"{n_short} Cell and method combinations fall short" in text
    assert "2 Cells have no Extension_Seeds" in text and "S10_TAU075 (q = 0.5)" in text


def test_report_refuses_when_a_required_table_is_missing(final_run, tmp_path):
    run_dir, _, _ = final_run
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(run_dir, copy)
    (copy / "analysis" / REQUIRED_TABLES[0]).unlink()
    with pytest.raises(ReportInputError):
        build_report(copy)


def test_render_table_handles_blank_and_empty():
    assert "(none)" in render_table(pd.DataFrame(columns=["a", "b"]))
    assert render_table(pd.DataFrame([{"a": 1.0, "b": None, "c": "x|y"}])).splitlines()[2] == "| 1 |  | x\\|y |"


# -- full pipeline: ledger, report, package -------------------------------------------------------


@pytest.mark.criteria("S10-R18.9", "S10-R18.10", "S10-R18.11", "S10-R19.5")
def test_run_report_writes_ledger_report_and_package_manifest(final_run, tmp_path):
    run_dir, results_root, _ = final_run
    written = analyze.run_report(
        run_dir, v2=_v2(), repo_root=C.REPO_ROOT, development_root=results_root / "dev", results_root=results_root, today="2026-12-11",
    )
    names = {p.name for p in written}
    assert names == {"claims_ledger.csv", "s10_report.md", "package_manifest.json"}
    assert (run_dir / "reports" / "claims_ledger.manifest.json").is_file()
    ledger = pd.read_csv(run_dir / "reports" / "claims_ledger.csv")
    assert len(ledger) > 100 and ledger["run_id"].eq(run_dir.name).all()
    package = json.loads((results_root / "package_manifest.json").read_text())
    assert package["licence"] == LEFT_TO_SAUL and package["publication_place"] == LEFT_TO_SAUL
    assert package["package_versions"] and package["python_version"]
    assert any(k.endswith("evaluation/s10/runner.py") or k.endswith("s10/runner.py") for k in package["code"])
    assert any(k.endswith("analysis/report.py") for k in package["table_and_figure_scripts"])
    assert set(package["raw_per_seed_csv"]) and all(k.endswith("_raw.csv") for k in package["raw_per_seed_csv"])
    assert set(package["seed_lists"]) >= {"smoke", "pilot", "final", "repro", "extension"}
    with pytest.raises(Exception):  # the ledger and report are never overwritten
        analyze.run_report(run_dir, v2=_v2(), development_root=results_root / "dev", results_root=results_root, write_package=False)


def test_package_manifest_without_a_run_lists_code_and_configs():
    manifest = build_package_manifest(C.REPO_ROOT)
    assert manifest["code"] and manifest["configs"] and manifest["analysis_scripts"] and manifest["raw_per_seed_csv"] == {}
