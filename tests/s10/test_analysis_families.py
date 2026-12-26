"""S10 task 9: reliability, summary, families, change from baseline, timing and failures tables.

Covers R2.12, R8.7, R8.12, R10.3 to R10.6, R11.1 to R11.12, R12.1 to R12.10, R12.16, R15.6, R16.11, R17.7
to R17.9 and R19.1. Properties 17, 19, 20, 21 and 23 run at 100 examples (design F8).
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation.s10 import constants as C
from evaluation.s10.analysis import analyze
from evaluation.s10.analysis.baseline_change import build_change_from_baseline
from evaluation.s10.analysis.common import (
    AnalysisError,
    IncompleteRunError,
    MixedRunError,
    Plan,
    RunTypeError,
    ScriptHashError,
    check_completeness,
    split_seed_blocks,
)
from evaluation.s10.analysis.families import build_all_families, cell_family_specs
from evaluation.s10.analysis.reliability import (
    assert_recovery_identity,
    build_method_order,
    build_reliability,
    build_summary,
)
from evaluation.s10.analysis.timing import build_failures_table, build_projection, build_slow_list, build_timing
from evaluation.stats import StatsConfig
from tests.s10.helpers.raw_tables import (
    EXTENSION_SEEDS,
    SMALL_SEEDS,
    failure_row,
    failures_for,
    make_raw_table,
    small_plan,
    write_fake_run,
)

#: Fast bootstrap for property tests. The frozen 9,999-resample setting is used in the v4 reproduction test.
FAST_CFG = StatsConfig(decimals=6, zero_method="wilcox", n_resamples=99, ci_method="BCa", rng_seed=20250602)
SETTINGS = settings(max_examples=100, deadline=None, derandomize=True)
PLAN = small_plan()


def _naive_defined(raw: pd.DataFrame, cell: str, method: str, seeds) -> set[int]:
    rows = raw[(raw["config_id"] == cell) & (raw["method"] == method) & raw["seed"].isin(list(seeds))]
    out = set()
    for r in rows.to_dict(orient="records"):
        if r["lost_games"] and r["lost_games"] > 0 and r["recovery_rate"] is not None and not pd.isna(r["recovery_rate"]):
            out.add(int(r["seed"]))
    return out


def _holm_reference(ps: list[float]) -> list[float]:
    """Textbook Holm step-down, written independently of statsmodels and of S9."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


# ---------------------------------------------------------------------------------------------
# Property 17
# ---------------------------------------------------------------------------------------------
@pytest.mark.criteria("S10-R12.1", "S10-R12.2", "S10-R12.5", "S10-R12.6", "S10-R12.9", "S10-R2.12")
@SETTINGS
@given(st.integers(0, 10**6), st.floats(0.0, 0.5), st.floats(0.0, 0.9))
def test_property_17_gate_ignores_extension_rows_and_counts_missing(seed, p_missing, p_zero):
    # Feature: s10-robustness-v5, Property 17: The 168-of-200 label ignores Extension_Seeds and counts missing rows
    raw, missing = make_raw_table(PLAN, rng_seed=seed, p_missing=p_missing, p_zero_loss=p_zero)
    fails = failures_for(missing)
    final, ext = split_seed_blocks(raw)
    assert len(ext) > 0 and set(final["seed"]) <= set(SMALL_SEEDS)
    rel = build_reliability(final, fails, PLAN)
    rel_without_ext = build_reliability(raw[~raw["seed"].isin(EXTENSION_SEEDS)], fails, PLAN)
    pd.testing.assert_frame_equal(rel.reset_index(drop=True), rel_without_ext.reset_index(drop=True))
    assert len(rel) == sum(len(PLAN.methods(c)) for c in PLAN.cells)  # every planned Cell and method kept
    gate = 25  # the S9 gate for 30 planned seeds; 168 for 200
    for r in rel.to_dict(orient="records"):
        defined = _naive_defined(final, r["config_id"], r["method"], SMALL_SEEDS)
        n_raw = int(((final["config_id"] == r["config_id"]) & (final["method"] == r["method"])).sum())
        assert r["n_planned"] == len(SMALL_SEEDS)
        assert r["n_raw"] == n_raw and r["n_missing"] == len(SMALL_SEEDS) - n_raw
        assert r["n_defined"] == len(defined)
        assert r["gate_passed"] == (len(defined) >= gate)
    stats, _ = build_all_families(final, rel, PLAN, FAST_CFG)
    for r in stats.to_dict(orient="records"):
        a = _naive_defined(final, r["config_id"], r["raw_method_pair"].split(" vs ")[0], SMALL_SEEDS)
        b = _naive_defined(final, r["config_id"], r["raw_method_pair"].split(" vs ")[1], SMALL_SEEDS)
        assert r["n"] == len(a & b)  # Paired_Defined_Seeds equals the naive count
        assert r["paired_defined_seeds"] == len(a & b)
        assert r["defined_seeds_main"] == len(a) and r["defined_seeds_comparator"] == len(b)
        assert r["reliable_comparison"] == (len(a) >= gate and len(b) >= gate)
        assert (r["evidence_label"] == "exploratory, reliable comparison") == r["reliable_comparison"]


@pytest.mark.criteria("S10-R12.1", "S10-R12.2")
def test_full_study_gate_is_168_of_200() -> None:
    plan = Plan(cells=("S10_BASE",), methods_by_cell={"S10_BASE": (C.METHOD_LR, C.METHOD_B1)})
    rows = []
    for method, n_defined in ((C.METHOD_LR, 168), (C.METHOD_B1, 167)):
        raw, _ = make_raw_table(
            Plan(cells=("S10_BASE",), planned_seeds=C.FINAL_SEEDS, methods_by_cell={"S10_BASE": (method,)}),
            p_missing=0.0,
            p_zero_loss=0.0,
        )
        raw = raw.copy()
        mask = raw["seed"].isin(C.FINAL_SEEDS)
        zero_seeds = set(list(C.FINAL_SEEDS)[n_defined:])
        z = mask & raw["seed"].isin(zero_seeds)
        raw.loc[z, ["lost_games", "restored_games", "recovery_rate", "recovery_rate_undefined"]] = [0, 0, None, True]
        rows.append(raw)
    raw = pd.concat(rows, ignore_index=True)
    final, _ = split_seed_blocks(raw)
    rel = build_reliability(final, pd.DataFrame(), plan).set_index("method")
    assert rel.loc[C.METHOD_LR, "n_defined"] == 168 and bool(rel.loc[C.METHOD_LR, "gate_passed"])
    assert rel.loc[C.METHOD_B1, "n_defined"] == 167 and not bool(rel.loc[C.METHOD_B1, "gate_passed"])
    assert (rel["min_required"] == 168).all() and (rel["n_planned"] == 200).all()


@pytest.mark.criteria("S10-R12.8", "S10-R12.5")
def test_method_without_lost_games_is_undefined_and_kept() -> None:
    raw, missing = make_raw_table(PLAN, rng_seed=5, p_missing=0.0)
    raw = raw.copy()
    sel = (raw["config_id"] == "S10_BASE") & (raw["method"] == C.METHOD_B1)
    raw.loc[sel, ["lost_games", "restored_games", "recovery_rate", "recovery_rate_undefined"]] = [0, 0, None, True]
    final, _ = split_seed_blocks(raw)
    rel = build_reliability(final, pd.DataFrame(), PLAN)
    summ = build_summary(final, pd.DataFrame(), PLAN, rel)
    row = summ[(summ["config_id"] == "S10_BASE") & (summ["method"] == C.METHOD_B1)].iloc[0]
    assert math.isnan(row["mean_per_seed_recovery"]) and row["total_lost_games"] == 0
    assert row["pooled_undefined_reason"] == "total_lost_games_zero"
    assert math.isnan(row["churn_per_restored_game"]) and row["churn_per_restored_game_undefined_reason"] == "no_restored_games"
    stats, _ = build_all_families(final, rel, PLAN, FAST_CFG)
    pair = stats[(stats["config_id"] == "S10_BASE") & (stats["raw_method_pair"] == f"{C.METHOD_LR} vs {C.METHOD_B1}")].iloc[0]
    assert pair["status"] == "insufficient data" and pair["paired_defined_seeds"] == 0
    assert pair["defined_seeds_comparator"] == 0 and pair["n_raw_comparator"] == len(SMALL_SEEDS)


# ---------------------------------------------------------------------------------------------
# Property 19
# ---------------------------------------------------------------------------------------------
@pytest.mark.criteria("S10-R11.1", "S10-R11.2", "S10-R11.4", "S10-R11.7")
@SETTINGS
@given(st.integers(0, 10**6), st.floats(0.0, 0.2), st.booleans())
def test_property_19_families_and_holm_stay_within_a_cell(seed, p_missing, ties):
    # Feature: s10-robustness-v5, Property 19: Families and Holm stay within a Cell and match the manual step-down
    raw, missing = make_raw_table(
        PLAN, rng_seed=seed, p_missing=p_missing, p_zero_loss=0.2, extra_methods=("S9-Recovery-CPSAT",), ties=ties
    )
    final, _ = split_seed_blocks(raw)
    rel = build_reliability(final, failures_for(missing), PLAN)
    stats, holm_check = build_all_families(final, rel, PLAN, FAST_CFG)
    for cell in PLAN.cells:
        sub = stats[stats["config_id"] == cell]
        expected_pairs = [f"{C.METHOD_LR} vs {m}" for m in PLAN.methods(cell) if m != C.METHOD_LR]
        assert list(sub["raw_method_pair"]) == expected_pairs  # exactly the pre-registered pairs, no extra method
        assert (sub["planned_tests"] == len(expected_pairs)).all()
        assert "S9-Recovery-CPSAT" not in " ".join(sub["raw_method_pair"])
        tested = sub[sub["status"] == "tested"]
        assert (sub["tested_pairs"] == len(tested)).all()
        p = [float(x) for x in tested["p_uncorrected"]]
        if p:  # Holm over this Cell's tested pairs only
            for got, want in zip((float(x) for x in tested["p_holm"]), _holm_reference(p)):
                assert abs(got - want) <= 1e-15
        hc = holm_check[holm_check["config_id"] == cell]
        assert bool(hc["check_passed"].all())
        for d in hc["abs_difference"].dropna():
            assert d <= 1e-15
    assert len(PLAN.cells) == stats["config_id"].nunique()


@pytest.mark.criteria("S10-R11.1", "S10-R11.2")
def test_family_sizes_seven_and_one() -> None:
    plan = Plan.final()
    for cell in plan.cells:
        specs = cell_family_specs(cell, plan)
        expected = 1 if cell in C.GAMMA_CELLS else 7
        assert len(specs) == expected
        assert all(s.method_a == C.METHOD_LR and s.metric == "recovery_rate" for s in specs)
        assert (specs[0].method_b == C.METHOD_SG) if cell in C.GAMMA_CELLS else True


@pytest.mark.criteria("S10-R11.6")
def test_no_difference_and_insufficient_labels() -> None:
    raw, missing = make_raw_table(PLAN, rng_seed=9, p_missing=0.0, p_zero_loss=0.0, ties=True)
    final, _ = split_seed_blocks(raw)
    rel = build_reliability(final, pd.DataFrame(), PLAN)
    stats, _ = build_all_families(final, rel, PLAN, FAST_CFG)
    assert set(stats["status"]) == {"no difference"}
    assert stats["p_holm"].isna().all() and stats["p_uncorrected"].isna().all()


# ---------------------------------------------------------------------------------------------
# Property 20
# ---------------------------------------------------------------------------------------------
@pytest.mark.criteria("S10-R10.3", "S10-R10.4", "S10-R10.5", "S10-R10.6", "S10-R11.12")
@SETTINGS
@given(st.integers(0, 10**6), st.floats(0.0, 0.4), st.floats(0.0, 0.9))
def test_property_20_aggregates_follow_their_definitions(seed, p_missing, p_zero):
    # Feature: s10-robustness-v5, Property 20: Aggregates follow their definitions
    raw, missing = make_raw_table(PLAN, rng_seed=seed, p_missing=p_missing, p_zero_loss=p_zero)
    final, _ = split_seed_blocks(raw)
    fails = failures_for(missing)
    rel = build_reliability(final, fails, PLAN)
    assert assert_recovery_identity(final) == int((final["lost_games"] > 0).sum())
    summ = build_summary(final, fails, PLAN, rel)
    for r in summ.to_dict(orient="records"):
        rows = final[(final["config_id"] == r["config_id"]) & (final["method"] == r["method"])]
        lost_rows = rows[rows["lost_games"] > 0]
        rates = [float(x) for x in lost_rows["recovery_rate"]]
        if rates:
            assert abs(r["mean_per_seed_recovery"] - sum(rates) / len(rates)) < 1e-12
        else:
            assert math.isnan(r["mean_per_seed_recovery"])
        lost, restored = float(rows["lost_games"].sum()), float(rows["restored_games"].sum())
        assert r["total_lost_games"] == lost and r["total_restored_games"] == restored
        complete = len(rows) == len(SMALL_SEEDS)
        if complete and lost > 0:
            assert abs(r["pooled_recovery"] - restored / lost) < 1e-12
        else:
            assert math.isnan(r["pooled_recovery"])  # undefined at zero lost or a missing Replication
        churn = float(rows["churn_total"].sum())
        if restored > 0:
            assert abs(r["churn_per_restored_game"] - churn / restored) < 1e-12
        else:
            assert math.isnan(r["churn_per_restored_game"])
        assert abs(r["runtime_s_max"] - rows["runtime_s"].max()) < 1e-12 if len(rows) else True
    order = build_method_order(summ, PLAN)
    for cell in PLAN.cells:
        sub = summ[summ["config_id"] == cell]
        ranked = sorted(
            zip(sub["method"], sub["mean_per_seed_recovery"]),
            key=lambda t: (1, 0.0, t[0]) if math.isnan(t[1]) else (0, -t[1], t[0]),
        )
        assert order[order["config_id"] == cell]["order"].iloc[0] == " > ".join(m for m, _ in ranked)
        assert sorted(sub["method_order_rank"]) == list(range(1, len(sub) + 1))


@pytest.mark.criteria("S10-R10.6")
def test_identity_checked_only_where_lost_games_positive() -> None:
    raw, _ = make_raw_table(PLAN, rng_seed=1, p_missing=0.0)
    bad = raw.copy()
    zero = bad["lost_games"] == 0
    bad.loc[zero, "recovery_rate"] = 0.75  # a rate on a zero-loss row is not checked (R10.6)
    assert assert_recovery_identity(bad) == int((bad["lost_games"] > 0).sum())
    pos = bad.index[bad["lost_games"] > 0][0]
    bad.loc[pos, "restored_games"] = bad.loc[pos, "restored_games"] + 1
    with pytest.raises(AnalysisError):
        assert_recovery_identity(bad)


# ---------------------------------------------------------------------------------------------
# Property 21
# ---------------------------------------------------------------------------------------------
@pytest.mark.criteria("S10-R11.8", "S10-R11.9", "S10-R11.10", "S10-R12.16")
@SETTINGS
@given(st.integers(0, 10**6), st.floats(0.0, 0.3))
def test_property_21_change_from_baseline_uses_final_seeds_only(seed, p_missing):
    # Feature: s10-robustness-v5, Property 21: Change-from-baseline uses Final_Seeds only
    raw, _ = make_raw_table(PLAN, rng_seed=seed, p_missing=p_missing, p_zero_loss=0.3)
    assert raw["seed"].max() >= 1900
    with_ext = build_change_from_baseline(raw, PLAN, FAST_CFG)  # the module drops rows outside the plan itself
    final, _ = split_seed_blocks(raw)
    pd.testing.assert_frame_equal(with_ext, build_change_from_baseline(final, PLAN, FAST_CFG))
    assert (with_ext["evidence_label"] == "descriptive").all() and (with_ext["p_correction"] == "uncorrected").all()
    assert set(with_ext["config_id"]) == set(PLAN.cells) - {PLAN.baseline}
    for r in with_ext.to_dict(orient="records"):
        cell, base = r["config_id"], PLAN.baseline
        if r["metric"] == "recovery_rate":
            a = _naive_defined(final, cell, r["method"], SMALL_SEEDS)
            b = _naive_defined(final, base, r["method"], SMALL_SEEDS)
            assert r["n_paired"] == len(a & b)
        else:
            sa = set(final[(final["config_id"] == cell) & (final["method"] == r["method"])]["seed"])
            sb = set(final[(final["config_id"] == base) & (final["method"] == r["method"])]["seed"])
            assert r["n_paired"] == len(sa & sb)
        assert r["n_planned"] == len(SMALL_SEEDS)


@pytest.mark.criteria("S10-R11.9")
def test_gamma_cell_rows_cover_lr_and_sg() -> None:
    raw, _ = make_raw_table(PLAN, rng_seed=4, p_missing=0.0)
    final, _ = split_seed_blocks(raw)
    change = build_change_from_baseline(final, PLAN, FAST_CFG)
    g = change[change["config_id"] == "S10_GAM050"]
    assert set(g["method"]) == {C.METHOD_LR, C.METHOD_SG} and set(g["comparison"]) == {"gamma_cell_vs_baseline"}
    assert set(g["metric"]) == {"recovery_rate", "churn_total", "runtime_s", "formation_rate_t0"}


# ---------------------------------------------------------------------------------------------
# Timing and failures
# ---------------------------------------------------------------------------------------------
@pytest.mark.criteria("S10-R8.7", "S10-R8.12", "S10-R8.9", "S10-R17.8", "S10-R17.9")
def test_timing_slow_list_projection_and_failures_table() -> None:
    raw, missing = make_raw_table(PLAN, rng_seed=2, p_missing=0.0)
    raw = raw.copy()
    raw.loc[raw.index[0], "runtime_s"] = 200.0
    timing = build_timing(raw, PLAN)
    first = raw.iloc[0]
    row = timing[(timing["config_id"] == first["config_id"]) & (timing["method"] == first["method"])].iloc[0]
    assert row["runtime_s_max"] == 200.0 and row["n_runtime_above_150s"] == 1
    assert len(timing) == sum(len(PLAN.methods(c)) for c in PLAN.cells)
    fails = pd.DataFrame.from_records(
        [
            failure_row("S10_BASE", C.METHOD_B1, 1700, "timeout"),
            failure_row("S10_BASE", C.METHOD_B2, 1701, "solver_failed"),
            failure_row("S10_BASE", C.METHOD_B2, 1950, "error"),
            failure_row("S10_BASE", C.METHOD_LR, 1702, "shadow_mismatch", excluded=False),
        ]
    )
    slow = build_slow_list(raw, fails)
    assert set(slow["kind"]) == {"runtime_above_threshold", "timeout"} and len(slow) == 2
    table = build_failures_table(fails)
    assert list(table["reason"]) == ["timeout", "solver_failed", "error", "shadow_mismatch"]  # solver_failed is listed (R17.9)
    assert list(table["seed_block"]) == ["final", "final", "extension", "final"]
    proj = build_projection(raw, pd.DataFrame(), PLAN, planned_seeds_by_cell={c: 200 for c in PLAN.cells})
    total = proj[proj["component"] == "TOTAL"].iloc[0]
    assert "estimate" in total["status"] and "shadow_pass_wall" in total["status"] and "test_gate" in total["status"]
    wall = proj[proj["component"] == "replication_wall"]
    expected = sum(
        raw[(raw["config_id"] == c) & (raw["method"] == m)]["replication_wall_s"].mean() * 200
        for c in PLAN.cells
        for m in PLAN.methods(c)
    )
    assert abs(wall["projected_mean_s"].sum() - expected) < 1e-6
    proj2 = build_projection(raw, pd.DataFrame(), PLAN, mean_shadow_wall_s=1.0, gate_time_s=10.0)
    assert (proj2["component"] == "shadow_pass_wall").sum() == 1 and proj2.loc[proj2["component"] == "test_gate", "status"].iloc[0] == "estimate"


# ---------------------------------------------------------------------------------------------
# Completeness, run ids, entry point (Property 23)
# ---------------------------------------------------------------------------------------------
def _run(tmp_path: Path, **kwargs) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    raw, missing = make_raw_table(PLAN, rng_seed=11, p_missing=0.1)
    fails = failures_for(missing)
    run_dir = write_fake_run(tmp_path, raw, fails, **kwargs)
    return run_dir, raw, fails


def _final(run_dir: Path, tmp_path: Path, **kwargs):
    return analyze.run_final(
        run_dir,
        v2=None,
        enforce_hashes=False,
        plan=PLAN,
        stats_cfg=FAST_CFG,
        development_root=tmp_path / "dev",
        results_root=tmp_path,
        cancel_probs={},
        **kwargs,
    )


@pytest.mark.criteria("S10-R19.1")
def test_completeness_refuses_a_replication_with_no_row_and_no_failure() -> None:
    raw, missing = make_raw_table(PLAN, rng_seed=12, p_missing=0.2)
    final, _ = split_seed_blocks(raw)
    counts = check_completeness(final, failures_for(missing), PLAN)
    assert counts["planned"] == sum(len(PLAN.methods(c)) for c in PLAN.cells) * len(SMALL_SEEDS)
    assert counts["failure_only"] == len(missing)
    with pytest.raises(IncompleteRunError):
        check_completeness(final, failures_for(missing[1:]), PLAN)
    # a shadow failure does not replace a missing Raw_Row
    shadow = pd.DataFrame.from_records([failure_row(*missing[0], "shadow_error", excluded=False)])
    with pytest.raises(IncompleteRunError):
        check_completeness(final, pd.concat([failures_for(missing[1:]), shadow]), PLAN)


@pytest.mark.criteria("S10-R19.1", "S10-R17.7", "S10-R15.6", "S10-R18.4")
def test_run_final_writes_tables_with_manifests(tmp_path: Path) -> None:
    run_dir, raw, fails = _run(tmp_path)
    written = _final(run_dir, tmp_path)
    names = {p.name for p in written}
    assert {
        "s10_reliability.csv",
        "s10_summary.csv",
        "s10_family_stats.csv",
        "s10_family_holm_check.csv",
        "s10_change_from_baseline.csv",
        "s10_timing.csv",
        "s10_failures_table.csv",
        "s10_completeness.csv",
    } <= names
    for path in written:
        assert path.parent == run_dir / "analysis" and path.with_suffix(".manifest.json").is_file()
    comp = pd.read_csv(run_dir / "analysis" / "s10_completeness.csv")
    assert (comp["n_unaccounted"] == 0).all()
    ft = pd.read_csv(run_dir / "analysis" / "s10_failures_table.csv")
    assert len(ft) == len(fails)
    rel = pd.read_csv(run_dir / "analysis" / "s10_reliability.csv")
    assert (rel["seed_block_rule"] == "final_200").all()


@pytest.mark.criteria("S10-R17.7", "S10-R15.6")
@SETTINGS
@given(st.integers(0, 10**6), st.sampled_from(["raw", "failures", "reference"]))
def test_property_23_no_analysis_combines_run_ids(seed, where):
    # Feature: s10-robustness-v5, Property 23: No analysis combines run ids
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        raw, missing = make_raw_table(PLAN, rng_seed=seed, p_missing=0.1)
        fails = failures_for(missing)
        reference = None
        if where == "raw":
            raw = raw.copy()
            raw.loc[raw.index[3], "run_id"] = "other-run"
        elif where == "failures":
            fails = pd.concat([fails, pd.DataFrame.from_records([failure_row("S10_BASE", C.METHOD_B1, 1700, run_id="other-run")])])
        else:
            from evaluation.s10.outputs import REFERENCE_STREAM_COLUMNS

            reference = pd.DataFrame([{**{c: None for c in REFERENCE_STREAM_COLUMNS}, "run_id": "other-run"}])
        run_dir = write_fake_run(tmp, raw, fails, reference=reference)
        with pytest.raises(MixedRunError):
            _final(run_dir, tmp)
        assert not (run_dir / "analysis").exists()  # refused before any write


@pytest.mark.criteria("S10-R15.6", "S10-R20.7")
def test_development_repro_diagnostic_and_incomplete_runs_are_refused(tmp_path: Path) -> None:
    for i, run_type in enumerate(("smoke", "pilot", "diagnostic", "repro")):
        raw, missing = make_raw_table(PLAN, rng_seed=1)
        d = write_fake_run(tmp_path / str(i), raw, failures_for(missing), run_type=run_type)
        with pytest.raises(RunTypeError):
            _final(d, tmp_path / str(i))
        assert not (d / "analysis").exists()
    raw, missing = make_raw_table(PLAN, rng_seed=1)
    d = write_fake_run(tmp_path / "inc", raw, failures_for(missing), status="incomplete")
    with pytest.raises(RunTypeError):
        _final(d, tmp_path / "inc")


@pytest.mark.criteria("S10-R19.1")
def test_run_final_refuses_a_missing_replication_before_writing(tmp_path: Path) -> None:
    raw, missing = make_raw_table(PLAN, rng_seed=3, p_missing=0.2)
    d = write_fake_run(tmp_path, raw, failures_for(missing[1:]))
    with pytest.raises(IncompleteRunError):
        _final(d, tmp_path)
    assert not (d / "analysis").exists()


@pytest.mark.criteria("S10-R19.1")
def test_run_final_refuses_a_stray_seed(tmp_path: Path) -> None:
    raw, missing = make_raw_table(PLAN, rng_seed=3)
    raw = raw.copy()
    raw.loc[raw.index[0], "seed"] = 1300  # a development seed in a final run
    d = write_fake_run(tmp_path, raw, failures_for(missing))
    with pytest.raises(AnalysisError):
        _final(d, tmp_path)


@pytest.mark.criteria("S10-R16.11")
def test_final_tables_need_the_analysis_hashes_recorded_in_v2(tmp_path: Path) -> None:
    from evaluation.s10.guards.freeze import s10_file_hashes

    run_dir, _, _ = _run(tmp_path)
    kwargs = dict(plan=PLAN, stats_cfg=FAST_CFG, development_root=tmp_path / "dev", results_root=tmp_path, cancel_probs={})
    with pytest.raises(ScriptHashError):
        analyze.run_final(run_dir, v2=None, **kwargs)
    with pytest.raises(ScriptHashError):
        analyze.run_final(run_dir, v2={}, **kwargs)
    current = s10_file_hashes()["analysis"]
    assert any(p.endswith("analysis/analyze.py") for p in current)
    wrong = {**current, next(iter(current)): "0" * 64}
    with pytest.raises(ScriptHashError):
        analyze.run_final(run_dir, v2={"analysis_script_sha256": wrong}, **kwargs)
    with pytest.raises(ScriptHashError):
        analyze.run_final(run_dir, v2={"analysis_script_sha256": {k: v for k, v in list(current.items())[1:]}}, **kwargs)
    assert not (run_dir / "analysis").exists()
    out = analyze.run_final(run_dir, v2={"analysis_script_sha256": current}, **kwargs)
    assert out and all(p.is_file() for p in out)


@pytest.mark.criteria("S10-R8.7")
def test_dev_timing_on_a_smoke_run(tmp_path: Path) -> None:
    plan = Plan(cells=PLAN.cells, planned_seeds=PLAN.planned_seeds, methods_by_cell=PLAN.methods_by_cell)
    raw, missing = make_raw_table(PLAN, rng_seed=6, p_missing=0.0)
    raw = raw[raw["seed"].isin(SMALL_SEEDS)].copy()
    raw["seed_block"] = "smoke"
    d = write_fake_run(tmp_path, raw, run_type="smoke")
    written = analyze.run_dev_timing(
        d, plan=plan, development_root=tmp_path, results_root=tmp_path / "res", strict_header=True
    )
    assert {p.name for p in written} == {"s10_timing.csv", "s10_slow_replications.csv", "s10_projection.csv"}
    with pytest.raises(RunTypeError):
        analyze.run_dev_timing(write_fake_run(tmp_path / "f", raw, run_type="final"), plan=plan, development_root=tmp_path)
    proj = pd.read_csv(d / "analysis" / "s10_projection.csv")
    assert (proj["status"].str.contains("estimate")).any()
