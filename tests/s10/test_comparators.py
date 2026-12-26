"""S10 task 11: identity comparator and reproduction comparator (R9.14, R9.15, R9.19, R9.20, R20.2, R20.6; Property 27).

The comparators work on CSV text, so the tests build small frames of text cells. The reproduction tests also
read the frozen v4 file (a published result, read-only).
"""
from __future__ import annotations

import json

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation.s10 import constants as C
from evaluation.s10.analysis import identity as ident
from evaluation.s10.analysis import repro_compare as repro
from evaluation.s10.analysis._cmp import cells_equal
from evaluation.s10.outputs import RAW_COLUMNS
from evaluation.s9.schemas import S9_RAW_COLUMNS, S9_RECOVERY_SOLVER_EVENT_COLUMNS

CELL = "CELL_X"
ROLLING = C.METHOD_ROLLING
CORE = tuple(C.CORE_METHOD_SET)


def _raw(keys, *, flag: str, overrides=None) -> pd.DataFrame:
    """Raw frame (text) with one row per ``(method, seed)`` key; every cell ``0`` unless overridden."""
    rows = []
    for method, seed in keys:
        row = {c: "0" for c in RAW_COLUMNS}
        row.update({"config_id": CELL, "method": method, "seed": str(seed), "instrumentation": flag})
        row.update((overrides or {}).get((method, seed), {}))
        rows.append(row)
    return pd.DataFrame(rows, columns=list(RAW_COLUMNS), dtype=str)


def _trace(keys_status: dict) -> pd.DataFrame:
    rows = []
    for (method, seed), statuses in keys_status.items():
        for i, status in enumerate(statuses):
            row = {c: "" for c in S9_RECOVERY_SOLVER_EVENT_COLUMNS}
            row.update(
                {"config_id": CELL, "method": method, "seed": str(seed), "event_index": str(i),
                 "solver_status": status, "solve_runtime_s": "0.1", "run_id": "x"}
            )
            rows.append(row)
    return pd.DataFrame(rows, columns=list(S9_RECOVERY_SOLVER_EVENT_COLUMNS), dtype=str)


KEYS = [(m, s) for m in (*CORE, ROLLING) for s in (1300, 1301)]


# ----------------------------------------------------------------------------- identity
@pytest.mark.criteria("S10-R9.14", "S10-R9.15")
def test_identical_runs_pass_and_ignored_columns_do_not_count():
    a = _raw(KEYS, flag="on")
    ignored = {k: {"runtime_s": "9", "wallclock_utc": "t", "run_id": "other", "cx_events_handled": "5",
                   "shadow_status": "off", "replication_wall_s": "3"} for k in KEYS}
    b = _raw(KEYS, flag="off", overrides=ignored)
    res = ident.compare_identity(a, b, _trace({(ROLLING, 1300): ["OPTIMAL"]}), _trace({(ROLLING, 1300): ["OPTIMAL"]}))
    assert res.verdict == "pass" and res.blocking_reasons == []
    assert all(r["equal"] for r in res.rows) and len(res.rows) == len(KEYS)
    assert res.summary["n_columns_compared"] == len([c for c in RAW_COLUMNS if c not in set(ident.EXCLUDED_COLUMNS)])


@pytest.mark.criteria("S10-R9.15")
def test_a_core_method_difference_blocks_the_freeze():
    a = _raw(KEYS, flag="on")
    b = _raw(KEYS, flag="off", overrides={(C.METHOD_LR, 1301): {"lost_games": "7"}})
    res = ident.compare_identity(a, b)
    assert res.verdict == "blocked"
    bad = [r for r in res.rows if not r["equal"]]
    assert [(r["method"], r["seed"], r["differing_columns"]) for r in bad] == [(C.METHOD_LR, 1301, "lost_games")]
    assert bad[0]["blocks_freeze"] is True and bad[0]["traces_identical"] == "not_applicable"


@pytest.mark.criteria("S10-R9.15")
def test_a_core_row_in_one_run_only_blocks():
    a = _raw(KEYS, flag="on")
    b = _raw([k for k in KEYS if k != (C.METHOD_B1, 1300)], flag="off")
    res = ident.compare_identity(a, b)
    assert res.verdict == "blocked"
    assert [r["differing_columns"] for r in res.rows if not r["equal"]] == ["row_in_run_a_only"]


@pytest.mark.criteria("S10-R9.19", "S10-R9.20")
def test_rolling_difference_blocks_only_when_the_traces_are_identical():
    a = _raw(KEYS, flag="on")
    b = _raw(KEYS, flag="off", overrides={(ROLLING, 1300): {"formed_count": "3"}, (ROLLING, 1301): {"formed_count": "3"}})
    ta = _trace({(ROLLING, 1300): ["OPTIMAL", "FEASIBLE"], (ROLLING, 1301): ["OPTIMAL"]})
    tb = _trace({(ROLLING, 1300): ["OPTIMAL", "OPTIMAL"], (ROLLING, 1301): ["OPTIMAL"]})
    res = ident.compare_identity(a, b, ta, tb)
    by = {r["seed"]: r for r in res.rows if r["method"] == ROLLING}
    assert by[1300]["traces_identical"] == "no" and by[1300]["blocks_freeze"] is False
    assert by[1301]["traces_identical"] == "yes" and by[1301]["blocks_freeze"] is True
    assert res.verdict == "blocked"
    assert res.summary["n_rolling_different"] == 2
    assert res.summary["n_rolling_different_traces_differ"] == 1
    assert res.summary["n_rolling_different_traces_identical"] == 1
    # with only the differing-trace difference the freeze is not blocked
    res2 = ident.compare_identity(a, _raw(KEYS, flag="off", overrides={(ROLLING, 1300): {"formed_count": "3"}}), ta, tb)
    assert res2.verdict == "pass" and res2.summary["n_rolling_different"] == 1


@pytest.mark.criteria("S10-R9.14")
def test_flags_must_be_one_on_and_one_off_and_shadow_mismatch_blocks():
    a = _raw(KEYS, flag="on")
    assert ident.compare_identity(a, _raw(KEYS, flag="on")).verdict == "blocked"
    failures = pd.DataFrame({"failure_type": ["shadow_mismatch"]}, dtype=str)
    res = ident.compare_identity(a, _raw(KEYS, flag="off"), failures_a=failures)
    assert res.verdict == "blocked" and res.summary["shadow_mismatch_rows_run_a"] == 1


@pytest.mark.criteria("S10-R9.14")
def test_unknown_method_and_duplicate_rows_are_refused():
    with pytest.raises(ident.IdentityError):
        ident.compare_identity(_raw([("Mystery", 1)], flag="on"), _raw([("Mystery", 1)], flag="off"))
    with pytest.raises(ident.IdentityError):
        ident.compare_identity(_raw([(C.METHOD_B1, 1)] * 2, flag="on"), _raw([(C.METHOD_B1, 1)], flag="off"))


# Feature: s10-robustness-v5, Property 27 (identity side): the comparator agrees with direct computation
_COMPARED_SAMPLE = ("formed_count", "lost_games", "restored_games", "recovery_rate", "time_zero_raw_sha256", "n_edges")
_IGNORED_SAMPLE = ("runtime_s", "run_id", "cx_events_handled", "shadow_status", "peak_rss_mb")


@pytest.mark.criteria("S10-R9.14", "S10-R9.15", "S10-R9.19", "S10-R9.20")
@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    st.data(),
    st.sets(st.tuples(st.sampled_from((*CORE, ROLLING)), st.integers(1, 4)), min_size=1, max_size=10),
)
def test_identity_comparator_equals_direct_computation(data, keys):
    keys = sorted(keys)
    over, traces_a, traces_b = {}, {}, {}
    for key in keys:
        cols = data.draw(st.sets(st.sampled_from(_COMPARED_SAMPLE + _IGNORED_SAMPLE), max_size=3))
        over[key] = {c: "1" for c in cols if c in RAW_COLUMNS}
        if key[0] == ROLLING:
            traces_a[key] = ["OPTIMAL"]
            traces_b[key] = [data.draw(st.sampled_from(["OPTIMAL", "FEASIBLE"]))]
    res = ident.compare_identity(
        _raw(keys, flag="on"), _raw(keys, flag="off", overrides=over), _trace(traces_a), _trace(traces_b)
    )
    expect_block = False
    for key, row in zip(keys, res.rows):
        diff = sorted(c for c in over[key] if c not in set(ident.EXCLUDED_COLUMNS))
        assert row["differing_columns"] == ";".join(c for c in RAW_COLUMNS if c in diff)
        assert row["equal"] == (not diff)
        if key[0] == ROLLING:
            same = traces_a[key] == traces_b[key]
            assert row["traces_identical"] == ("yes" if same else "no")
            expect_block |= bool(diff) and same
        else:
            expect_block |= bool(diff)
    assert (res.verdict == "blocked") == expect_block


@pytest.mark.criteria("S10-R9.14", "S10-R18.5")
def test_run_identity_writes_both_files_with_manifests(tmp_path):
    dev, res_root = tmp_path / "dev", tmp_path / "res"
    dirs = []
    for run_id, flag in (("pilot-a", "on"), ("pilot-b", "off")):
        d = dev / "runs" / run_id
        (d / "raw").mkdir(parents=True)
        frame = _raw(KEYS, flag=flag)
        frame["run_id"] = run_id
        frame.to_csv(d / "raw" / f"{CELL}_raw.csv", index=False)
        pd.DataFrame(columns=["run_id", "failure_type"]).to_csv(d / "failures.csv", index=False)
        tr = _trace({(ROLLING, 1300): ["OPTIMAL"]})
        tr["run_id"] = run_id
        tr.to_csv(d / "solver_events.csv", index=False)
        (d / "run.json").write_text(json.dumps({"run_id": run_id, "run_type": "pilot", "status": "complete",
                                                 "config_ids": [CELL], "seed_list_sha256": {CELL: "h"}}))
        dirs.append(d)
    out = ident.run_identity(dirs[0], dirs[1], development_root=dev, results_root=res_root, repo_root=tmp_path)
    assert out.verdict == "pass"
    for name in ("identity_comparison.csv", "identity_verdict.csv"):
        path = dirs[0] / "analysis" / name
        assert path.is_file()
        manifest = json.loads(path.with_suffix(".manifest.json").read_text())
        assert manifest["evidence_label"] == "development"
    header = (dirs[0] / "analysis" / "identity_comparison.csv").read_text().splitlines()[0]
    assert header == ",".join(ident.IDENTITY_COLUMNS)
    with pytest.raises(ident.IdentityError):
        ident.run_identity(dirs[0], dirs[0], development_root=dev, results_root=res_root, repo_root=tmp_path)


# ----------------------------------------------------------------------------- reproduction
V4_FILE = C.REPO_ROOT / repro.V4_RAW_REL


def _v4():
    return pd.read_csv(V4_FILE, dtype=str, keep_default_na=False)


def _as_s10(v4: pd.DataFrame) -> pd.DataFrame:
    """The v4 rows of the repro cell relabelled as an S10 repro run would label them."""
    part = v4[(v4["config_id"] == repro.V4_CONFIG_ID) & v4["method"].isin(CORE)
              & v4["seed"].isin([str(s) for s in range(1500, 1510)])].copy()
    part["experiment"], part["family_id"], part["run_id"] = "S10R", "S10_FAMILY_S9R_FINAL_p030", "s10-repro"
    part["runtime_s"], part["wallclock_utc"], part["peak_rss_mb"] = "99", "now", "1"
    return part


@pytest.mark.criteria("S10-R20.2")
def test_v4_rows_compared_with_themselves_show_no_difference_and_count_every_cell():
    v4 = _v4()
    mine = _as_s10(v4)
    assert len(mine) == 70
    res = repro.compare_repro(mine, v4)
    n_cols = len([c for c in S9_RAW_COLUMNS if c not in set(repro.EXCLUDED_COLUMNS)])
    assert res.verdict == "no_difference"
    assert res.summary["compared_cells"] == 70 * n_cols == len(res.rows)
    assert res.summary["matched_replications"] == 70 and res.summary["different_cells"] == 0


@pytest.mark.criteria("S10-R20.2", "S10-R20.6")
def test_a_changed_cell_a_missing_row_and_an_extra_row_are_reported():
    v4 = _v4()
    mine = _as_s10(v4).reset_index(drop=True)
    mine.loc[3, "recovery_rate"] = "0.123456"
    res = repro.compare_repro(mine, v4)
    assert res.verdict == "difference" and res.summary["different_cells"] == 1
    d = res.differences[0]
    assert d["column"] == "recovery_rate" and d["s10_value"] == "0.123456"
    short = repro.compare_repro(mine.iloc[1:], v4)
    assert short.summary["expected_rows_missing_in_s10"] == 1 and short.verdict == "difference"
    extra = mine.copy()
    extra.loc[0, "config_id"] = "OTHER"
    assert repro.compare_repro(extra, v4).summary["expected_rows_missing_in_s10"] == 1


@pytest.mark.criteria("S10-R20.2")
def test_excluded_labels_and_timing_do_not_count_but_other_columns_do():
    v4 = _v4()
    mine = _as_s10(v4).reset_index(drop=True)
    mine.loc[0, "method_code_sha256"] = "changed"
    mine.loc[1, "time_zero_raw_sha256"] = "changed"
    res = repro.compare_repro(mine, v4)
    assert sorted(d["column"] for d in res.differences) == ["method_code_sha256", "time_zero_raw_sha256"]


# Feature: s10-robustness-v5, Property 27: Reproduction comparison counts every compared cell
@pytest.mark.criteria("S10-R20.2")
@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    st.data(),
    st.sets(st.tuples(st.sampled_from(CORE), st.integers(1500, 1509)), min_size=1, max_size=12),
)
def test_repro_comparator_counts_every_compared_cell_and_every_difference(data, keys):
    keys = sorted(keys)
    perturb = {
        k: sorted(data.draw(st.sets(st.sampled_from(("formed_count", "lost_games", "quality", "run_id", "runtime_s", "n_edges")), max_size=3)))
        for k in keys
    }

    def frame(mutate: bool) -> pd.DataFrame:
        rows = []
        for key in keys:
            row = {c: "0" for c in S9_RAW_COLUMNS}
            row.update({"config_id": repro.V4_CONFIG_ID, "method": key[0], "seed": str(key[1])})
            if mutate:
                row.update({c: "9" for c in perturb[key]})
            rows.append(row)
        return pd.DataFrame(rows, columns=list(S9_RAW_COLUMNS), dtype=str)

    res = repro.compare_repro(frame(True), frame(False), methods=CORE, seeds=range(1500, 1510))
    n_cols = len([c for c in S9_RAW_COLUMNS if c not in set(repro.EXCLUDED_COLUMNS)])
    assert res.summary["compared_cells"] == len(keys) * n_cols == len(res.rows)
    expected = sum(1 for k in keys for c in perturb[k] if c not in set(repro.EXCLUDED_COLUMNS))
    assert res.summary["different_cells"] == expected
    assert res.summary["matched_replications"] == len(keys)


@pytest.mark.criteria("S10-R20.2", "S10-R20.3")
def test_run_repro_compare_writes_files_with_the_reproduction_label(tmp_path):
    dev, res_root = tmp_path / "dev", tmp_path / "res"
    d = dev / "runs" / "s10-repro"
    (d / "raw").mkdir(parents=True)
    mine = _as_s10(_v4())
    full = pd.DataFrame({c: mine[c] if c in mine.columns else "" for c in RAW_COLUMNS}, dtype=str)
    full.to_csv(d / "raw" / f"{repro.V4_CONFIG_ID}_raw.csv", index=False)
    pd.DataFrame(columns=["run_id"]).to_csv(d / "failures.csv", index=False)
    (d / "run.json").write_text(json.dumps({"run_id": "s10-repro", "run_type": "repro", "status": "complete",
                                             "config_ids": [repro.V4_CONFIG_ID], "seed_list_sha256": {}}))
    out = repro.run_repro_compare(d, development_root=dev, results_root=res_root, repo_root=tmp_path)
    assert out.verdict == "no_difference"
    path = d / "analysis" / "repro_comparison.csv"
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    assert manifest["evidence_label"] == "reproduction check"
    assert (d / "analysis" / "repro_verdict.csv").is_file()
    assert path.read_text().splitlines()[0] == ",".join(repro.REPRO_COLUMNS)


@pytest.mark.criteria("S10-R9.14")
def test_cell_equality_rules():
    assert cells_equal("1", "1.0") and cells_equal("", "nan") and cells_equal("nan", "nan") and cells_equal(None, "")
    assert not cells_equal("0.1", "0.10000001") and not cells_equal("a", "b") and not cells_equal("0", "")
