"""S10 task 12: the claims ledger (R13, R18.9, R18.10, R19.5, R12.11, R16.12, R20.7) and Property 25."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation.s10.analysis.claims import (
    LEDGER_COLUMNS,
    Claim,
    ClaimRefused,
    build_ledger,
    check_text,
    claims_from_tables,
    make_row,
    write_ledger,
)
from evaluation.s10.outputs import EVIDENCE_LABELS, ManifestContext, OutputWriter
from tests.s10.helpers.ledger import (
    SCRIPT_IN_V2,
    SCRIPT_NOT_IN_V2,
    TEXTS,
    V2_SCRIPTS,
    base_claim,
    fake_final_run,
    make_run_folder,
)

SETTINGS = settings(max_examples=100, deadline=None, derandomize=True)
RUN_TYPES = ("smoke", "pilot", "diagnostic", "repro", "final")


@pytest.fixture(scope="module")
def run_folders(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("ledger_runs")
    return {rt: make_run_folder(root, run_type=rt, run_id=f"run-{rt}") for rt in RUN_TYPES}


def _expected_label(run_type: str, in_v2: bool, reliable) -> str:
    if run_type in ("smoke", "pilot", "diagnostic"):
        return "development"
    if run_type == "repro":
        return "reproduction check"
    if not in_v2:
        return "post hoc"
    return "exploratory, reliable comparison" if reliable is True else "exploratory"


# Feature: s10-robustness-v5, Property 25: Claims ledger labels and fields
@pytest.mark.criteria("S10-R13.1", "S10-R13.2", "S10-R13.3", "S10-R13.6", "S10-R16.12", "S10-R18.9", "S10-R18.10", "S10-R19.5")
@SETTINGS
@given(
    run_type=st.sampled_from(RUN_TYPES),
    in_v2=st.booleans(),
    reliable=st.sampled_from([True, False, None]),
    derived=st.booleans(),
    has_num_den=st.booleans(),
    text=st.sampled_from(TEXTS),
    has_filter=st.booleans(),
    presented_final=st.booleans(),
)
def test_property_25_ledger_labels_and_fields(run_folders, run_type, in_v2, reliable, derived, has_num_den, text, has_filter, presented_final):
    claim = base_claim(
        run_folders[run_type],
        run_type,
        script=(SCRIPT_IN_V2 if in_v2 else SCRIPT_NOT_IN_V2) if run_type == "final" else "",
        reliable=reliable,
        claim_type="derived" if derived else "measured",
        numerator=3 if (derived and has_num_den) else None,
        denominator=4 if (derived and has_num_den) else None,
        text=text[0],
        row_filter="config_id == 'S10_BASE'" if has_filter else "",
        presented_as="final_cell_result" if presented_final else "",
    )
    should_refuse = (
        not text[1]
        or (derived and not has_num_den)
        or not has_filter
        or (presented_final and run_type != "final")
    )
    if should_refuse:
        with pytest.raises(ClaimRefused):
            make_row(claim, run_folders[run_type], v2_scripts=V2_SCRIPTS, today="2026-12-11")
        return
    row = make_row(claim, run_folders[run_type], v2_scripts=V2_SCRIPTS, today="2026-12-11")
    assert tuple(row) == LEDGER_COLUMNS
    assert row["evidence_label"] == _expected_label(run_type, in_v2, reliable)
    assert row["evidence_label"] in EVIDENCE_LABELS
    assert row["run_id"] == f"run-{run_type}" and row["row_filter"] and row["source_manifest"].endswith(".manifest.json")
    if derived:
        assert row["numerator"] == 3 and row["denominator"] == 4 and row["claim_type"] == "derived"
    if row["evidence_label"] == "post hoc":
        assert row["added_date"] == "2026-12-11"


def test_a_final_number_needs_its_script_and_the_v2_script_list(tmp_path):
    run = make_run_folder(tmp_path)
    with pytest.raises(ClaimRefused, match="R16.12"):
        make_row(base_claim(run, script=""), run, v2_scripts=V2_SCRIPTS)
    with pytest.raises(ClaimRefused, match="R16.12"):
        make_row(base_claim(run), run, v2_scripts=None)


@pytest.mark.criteria("S10-R18.4", "S10-R19.5")
def test_rows_with_an_incomplete_run_or_manifest_are_refused(tmp_path):
    ok = make_run_folder(tmp_path / "a")
    assert make_row(base_claim(ok), ok, v2_scripts=V2_SCRIPTS)["run_id"] == "s10f-ledger-test"
    running = make_run_folder(tmp_path / "b", status="running")
    with pytest.raises(ClaimRefused, match="not complete"):
        make_row(base_claim(running), running, v2_scripts=V2_SCRIPTS)
    no_manifest = make_run_folder(tmp_path / "c", manifest=False)
    with pytest.raises(ClaimRefused, match="no Manifest"):
        make_row(base_claim(no_manifest), no_manifest, v2_scripts=V2_SCRIPTS)
    other = make_run_folder(tmp_path / "d", manifest_run_id="another-run")
    with pytest.raises(ClaimRefused, match="another-run"):
        make_row(base_claim(other), other, v2_scripts=V2_SCRIPTS)
    outside = tmp_path / "elsewhere.csv"
    outside.write_text("x\n1\n")
    with pytest.raises(ClaimRefused, match="not inside the run folder"):
        make_row(base_claim(ok, source_csv=outside), ok, v2_scripts=V2_SCRIPTS)
    with pytest.raises(ClaimRefused, match="does not exist"):
        make_row(base_claim(ok, source_csv=ok / "analysis" / "missing.csv"), ok, v2_scripts=V2_SCRIPTS)


@pytest.mark.criteria("S10-R13.2", "S10-R20.7", "S10-R15.6")
def test_development_and_reproduction_runs_are_labelled_and_never_final_evidence(tmp_path):
    for run_type, label in (("smoke", "development"), ("pilot", "development"), ("diagnostic", "development"), ("repro", "reproduction check")):
        run = make_run_folder(tmp_path / run_type, run_type=run_type, run_id=f"r-{run_type}")
        assert make_row(base_claim(run, run_type), run, v2_scripts=V2_SCRIPTS)["evidence_label"] == label
        with pytest.raises(ClaimRefused, match="R20.7"):
            make_row(base_claim(run, run_type, presented_as="final_cell_result"), run, v2_scripts=V2_SCRIPTS)


@pytest.mark.criteria("S10-R13.1", "S10-R13.3", "S10-R12.1", "S10-R16.12")
def test_final_labels(tmp_path):
    run = make_run_folder(tmp_path)
    assert make_row(base_claim(run), run, v2_scripts=V2_SCRIPTS)["evidence_label"] == "exploratory"
    reliable = make_row(base_claim(run, reliable=True), run, v2_scripts=V2_SCRIPTS)
    assert reliable["evidence_label"] == "exploratory, reliable comparison" and reliable["reliability_flag"] == "reliable comparison"
    not_reliable = make_row(base_claim(run, reliable=False), run, v2_scripts=V2_SCRIPTS)
    assert not_reliable["evidence_label"] == "exploratory" and not_reliable["reliability_flag"] == "not a reliable comparison"
    post = make_row(base_claim(run, script=SCRIPT_NOT_IN_V2), run, v2_scripts=V2_SCRIPTS, today="2026-12-12")
    assert post["evidence_label"] == "post hoc" and post["added_date"] == "2026-12-12"
    assert make_row(base_claim(run, descriptive=True), run, v2_scripts=V2_SCRIPTS)["evidence_label"] == "descriptive"


@pytest.mark.criteria("S10-R13.4", "S10-R13.5", "S10-R13.6", "S10-R12.11")
def test_text_rules():
    for text, accepted in TEXTS:
        assert (check_text(text) == []) is accepted, text
    assert any("R13.6" in p for p in check_text("LR is better"))
    assert any("R13.5" in p for p in check_text("no effect of tau"))
    assert any("R12.11" in p for p in check_text("more seeds repair the shortfall"))
    assert any("R13.4" in p for p in check_text("this changes the v4 claim"))
    # a descriptive comparison with v4 values is allowed (R21.10)
    assert check_text("LR in S10_BASE has recovery 0.48; the v4 value was 0.477 on other seeds") == []


@pytest.mark.criteria("S10-R13.8", "S10-R18.10")
def test_order_change_and_derived_rows(tmp_path):
    run = make_run_folder(tmp_path)
    with pytest.raises(ClaimRefused, match="R13.8"):
        make_row(base_claim(run, claim_type="order_change"), run, v2_scripts=V2_SCRIPTS)
    ok = base_claim(run, claim_type="order_change", descriptive=True, formula="paired differences with BCa intervals, s10_change_from_baseline.csv")
    assert make_row(ok, run, v2_scripts=V2_SCRIPTS)["evidence_label"] == "descriptive"
    with pytest.raises(ClaimRefused, match="R18.10"):
        make_row(base_claim(run, claim_type="derived", numerator=3), run, v2_scripts=V2_SCRIPTS)
    row = make_row(base_claim(run, claim_type="derived", numerator=0, denominator=5, value=0.0), run, v2_scripts=V2_SCRIPTS)
    assert row["numerator"] == 0 and row["denominator"] == 5


def test_build_ledger_collects_refusals_and_rejects_duplicate_ids(tmp_path):
    run = make_run_folder(tmp_path)
    good = base_claim(run, claim_id="a")
    bad = base_claim(run, claim_id="b", text="LR is better")
    dup = base_claim(run, claim_id="a")
    rows, refused = build_ledger([good, bad, dup], run, v2_scripts=V2_SCRIPTS, strict=False)
    assert [r["claim_id"] for r in rows] == ["a"] and {r.claim_id for r in refused} == {"b", "a"}
    with pytest.raises(ClaimRefused):
        build_ledger([good, bad], run, v2_scripts=V2_SCRIPTS, strict=True)


@pytest.mark.criteria("S10-R18.7", "S10-R18.9", "S10-R18.10", "S10-R19.5")
def test_ledger_from_a_fixture_run_resolves_every_row_and_has_a_manifest(tmp_path):
    run_dir, results_root = fake_final_run(tmp_path)
    claims = claims_from_tables(run_dir)
    assert len(claims) > 100
    rows, refused = build_ledger(claims, run_dir, v2_scripts=V2_SCRIPTS, strict=True)
    assert not refused and len(rows) == len(claims)
    assert {r["evidence_label"] for r in rows} <= EVIDENCE_LABELS
    for r in rows:
        assert Path(r["source_csv"]).is_file() and Path(r["source_manifest"]).is_file() and r["row_filter"] and r["run_id"] == run_dir.name
        if r["claim_type"] == "derived":
            assert r["numerator"] not in ("", None) and r["denominator"] not in ("", None)
    assert any(r["claim_type"] == "derived" for r in rows)
    writer = OutputWriter(run_dir, ManifestContext(run_id=run_dir.name, run_type="final"), development_root=tmp_path / "dev", results_root=results_root)
    path = write_ledger(writer, rows)
    assert path.with_suffix(".manifest.json").is_file()
    assert tuple(pd.read_csv(path).columns) == LEDGER_COLUMNS
    # a script missing from V2 turns every row of that table into post hoc
    rows2, _ = build_ledger(claims, run_dir, v2_scripts=("evaluation/s10/analysis/other.py",), strict=False)
    assert {r["evidence_label"] for r in rows2} == {"post hoc"}


def test_ledger_refuses_a_table_whose_manifest_is_missing(tmp_path):
    run_dir, _ = fake_final_run(tmp_path)
    (run_dir / "analysis" / "s10_summary.manifest.json").unlink()
    rows, refused = build_ledger(claims_from_tables(run_dir), run_dir, v2_scripts=V2_SCRIPTS, strict=False)
    assert refused and all("s10_summary" in r.claim_id for r in refused)
    assert all("s10_summary" not in r["claim_id"] for r in rows)
