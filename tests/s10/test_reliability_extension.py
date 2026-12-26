"""S10 task 10: extension size, pilot shares and the extension analysis.

Covers R12.7, R12.12 to R12.15 and R21.5. Property 18 runs at 100 examples (design F8).
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation.s10 import constants as C
from evaluation.s10.analysis import analyze
from evaluation.s10.analysis.common import AnalysisError, Plan
from evaluation.s10.analysis.extension import (
    OUT_OF_REACH,
    build_extension_analysis,
    build_extension_reliability,
    build_extension_sizes,
    build_pilot_shares,
    extension_plan,
    extension_seeds_from_v2,
    extension_size,
    run_dev_shares,
    v2_extension_fields,
)
from evaluation.stats import StatsConfig
from tests.s10.helpers.raw_tables import (
    EXTENSION_SEEDS,
    SMALL_SEEDS,
    failures_for,
    make_raw_table,
    small_plan,
    write_fake_run,
)

FAST_CFG = StatsConfig(decimals=6, zero_method="wilcox", n_resamples=99, ci_method="BCa", rng_seed=20250602)
SETTINGS = settings(max_examples=100, deadline=None, derandomize=True)
PLAN = small_plan()


def _brute_force_n(q: float) -> int:
    """Independent reference: exact rational arithmetic on the float q.

    N q - 1.28 sqrt(N q (1 - q)) >= 168  <=>  N q >= 168 and (N q - 168)^2 >= 1.28^2 N q (1 - q).
    """
    fq = Fraction(q)
    for n in range(200, 601, 50):
        nq = n * fq
        if nq >= 168 and (nq - 168) ** 2 >= Fraction(16384, 10000) * nq * (1 - fq):
            return n
    return 200


# ---------------------------------------------------------------------------------------------
# Property 18
# ---------------------------------------------------------------------------------------------
@pytest.mark.criteria("S10-R12.12", "S10-R12.13")
@SETTINGS
@given(st.floats(0.0, 1.0))
def test_property_18_extension_size_equals_brute_force(q):
    # Feature: s10-robustness-v5, Property 18: Extension size rule
    plan = extension_plan(q)
    assert plan.n_total == _brute_force_n(q) == extension_size(q)
    assert plan.n_total in range(200, 601, 50)
    assert len(plan.extension_seeds) == plan.n_total - 200
    if plan.extension_seeds:
        assert plan.extension_seeds == tuple(range(1900, 1900 + plan.n_total - 200))
    assert plan.label == "estimate"


@pytest.mark.criteria("S10-R12.12", "S10-R12.13")
def test_extension_size_for_1000_values_of_q_and_every_pilot_share() -> None:
    qs = [k / 999 for k in range(1000)] + [k / 30 for k in range(31)]
    assert len(qs) >= 1000
    for q in qs:
        assert extension_size(q) == _brute_force_n(q), q


@pytest.mark.criteria("S10-R12.12", "S10-R12.13")
def test_extension_size_edges() -> None:
    zero = extension_plan(0.0)
    assert zero.n_total == 200 and not zero.reachable and zero.extension_seeds == ()
    assert "q = 0" in zero.reason
    one = extension_plan(1.0)
    assert one.n_total == 200 and one.reachable and one.extension_seeds == ()
    low = extension_plan(0.3)
    assert low.n_total == 200 and not low.reachable and "out of reach" in low.reason
    mid = extension_plan(0.8)
    assert mid.reachable and 200 < mid.n_total <= 600 and mid.extension_seeds[0] == 1900
    assert extension_plan(0.8).n_total == _brute_force_n(0.8)
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            extension_plan(bad)


# ---------------------------------------------------------------------------------------------
# dev-shares
# ---------------------------------------------------------------------------------------------
PILOT = tuple(range(1300, 1330))


def _pilot_raw(lost_by_method: dict[str, int], cell: str = "S10_BASE") -> pd.DataFrame:
    rows = []
    for method, n_lost in lost_by_method.items():
        for i, seed in enumerate(PILOT):
            rows.append({"config_id": cell, "method": method, "seed": seed, "lost_games": 2 if i < n_lost else 0})
    return pd.DataFrame(rows)


@pytest.mark.criteria("S10-R12.7", "S10-R12.12")
def test_pilot_shares_q_is_the_lowest_share_and_projection_is_an_estimate() -> None:
    plan = Plan(cells=("S10_BASE",), planned_seeds=PILOT, methods_by_cell={"S10_BASE": (C.METHOD_LR, C.METHOD_B1, C.METHOD_B2)})
    raw = _pilot_raw({C.METHOD_LR: 30, C.METHOD_B1: 27, C.METHOD_B2: 24})
    shares = build_pilot_shares(raw, plan)
    by = shares.set_index("method")
    assert by.loc[C.METHOD_B2, "share_with_lost_game"] == 0.8
    assert by.loc[C.METHOD_B2, "projected_defined_seeds_of_200"] == pytest.approx(160.0)
    assert (shares["projection_label"] == "estimate").all()
    sizes = build_extension_sizes(shares, plan)
    row = sizes.iloc[0]
    assert row["q_method"] == C.METHOD_B2 and row["q"] == 0.8
    assert row["n_final_run_seeds"] == _brute_force_n(0.8)
    assert row["extension_seeds"].startswith("1900 to ")
    fields = v2_extension_fields(shares, sizes)
    assert fields["n_final_run_seeds_by_cell"]["S10_BASE"] == row["n_final_run_seeds"]
    assert fields["extension_seeds_by_cell"]["S10_BASE"] == list(range(1900, 1900 + row["n_final_run_seeds"] - 200))
    assert fields["projection_label"] == "estimate"


@pytest.mark.criteria("S10-R12.13")
def test_cell_with_unreachable_threshold_gets_no_extension_seeds_and_the_reason() -> None:
    plan = Plan(cells=("S10_BASE", "S10_TAU075"), planned_seeds=PILOT,
                methods_by_cell={"S10_BASE": (C.METHOD_LR, C.METHOD_B1), "S10_TAU075": (C.METHOD_LR, C.METHOD_B1)})
    raw = pd.concat([_pilot_raw({C.METHOD_LR: 30, C.METHOD_B1: 0}), _pilot_raw({C.METHOD_LR: 30, C.METHOD_B1: 30}, "S10_TAU075")])
    sizes = build_extension_sizes(build_pilot_shares(raw, plan), plan).set_index("config_id")
    assert sizes.loc["S10_BASE", "extension_seeds"] == OUT_OF_REACH
    assert sizes.loc["S10_BASE", "n_final_run_seeds"] == 200 and "q = 0" in sizes.loc["S10_BASE", "reason"]
    assert sizes.loc["S10_TAU075", "n_final_run_seeds"] == 200 and not sizes.loc["S10_TAU075", "extension_seeds"].startswith("1900")
    fields = v2_extension_fields(build_pilot_shares(raw, plan), sizes.reset_index())
    assert fields["extension_seeds_by_cell"]["S10_BASE"] == OUT_OF_REACH
    assert extension_seeds_from_v2(fields) == {}


@pytest.mark.criteria("S10-R12.7", "S10-R18.4")
def test_dev_shares_writes_two_tables_with_manifests_and_refuses_other_run_types(tmp_path: Path) -> None:
    plan = Plan(cells=("S10_BASE",), planned_seeds=PILOT, methods_by_cell={"S10_BASE": (C.METHOD_LR, C.METHOD_B1)})
    raw, _ = make_raw_table(Plan(cells=("S10_BASE",), planned_seeds=PILOT, methods_by_cell=plan.methods_by_cell),
                            rng_seed=3, p_missing=0.0, extension_seeds=())
    run_dir = write_fake_run(tmp_path, raw, run_type="pilot")
    written = run_dev_shares(run_dir, plan=plan, development_root=tmp_path / "dev", results_root=tmp_path)
    assert {p.name for p in written} == {"s10_pilot_shares.csv", "s10_extension_sizes.csv"}
    for path in written:
        assert path.with_suffix(".manifest.json").is_file()
    shares = pd.read_csv(run_dir / "analysis" / "s10_pilot_shares.csv")
    assert set(shares["projection_label"]) == {"estimate"} and set(shares["evidence_label"]) == {"development"}
    other = write_fake_run(tmp_path / "x", raw, run_type="final", run_id="other-final")
    with pytest.raises(AnalysisError):
        run_dev_shares(other, plan=plan, development_root=tmp_path / "dev", results_root=tmp_path)


# ---------------------------------------------------------------------------------------------
# Extension analysis
# ---------------------------------------------------------------------------------------------
def _naive_defined(raw: pd.DataFrame, cell: str, method: str, seeds) -> int:
    rows = raw[(raw["config_id"] == cell) & (raw["method"] == method) & raw["seed"].isin(list(seeds))]
    return int(sum(1 for r in rows.to_dict(orient="records") if r["lost_games"] and r["lost_games"] > 0))


@pytest.mark.criteria("S10-R12.14", "S10-R12.2")
@SETTINGS
@given(st.integers(0, 10**6), st.floats(0.0, 0.3), st.integers(1, 40))
def test_extension_reliability_counts_all_final_run_seeds_and_missing_count_against(seed, p_missing, min_defined):
    raw, missing = make_raw_table(PLAN, rng_seed=seed, p_missing=p_missing)
    seeds = (*SMALL_SEEDS, *EXTENSION_SEEDS)
    for cell in PLAN.cells:
        rel = build_extension_reliability(raw[raw["config_id"] == cell], failures_for(missing), cell, PLAN.methods(cell), seeds,
                                          min_defined=min_defined)
        assert len(rel) == len(PLAN.methods(cell))
        for r in rel.to_dict(orient="records"):
            expected = _naive_defined(raw, cell, r["method"], seeds)
            assert r["n_defined"] == expected
            assert r["n_planned"] == len(seeds) and r["n_raw"] + r["n_missing"] == len(seeds)
            assert r["gate_passed"] == (expected >= min_defined)
            assert r["gate_rule"] == f"{len(seeds)}:{min_defined}" and r["evidence_label"] == "exploratory"


@pytest.mark.criteria("S10-R12.14")
def test_production_threshold_is_168_out_of_the_cells_planned_seeds() -> None:
    raw, _ = make_raw_table(PLAN, rng_seed=1, p_missing=0.0, p_zero_loss=0.0)
    rel = build_extension_reliability(raw[raw["config_id"] == "S10_BASE"], failures_for([]), "S10_BASE", PLAN.methods("S10_BASE"),
                                      (*SMALL_SEEDS, *EXTENSION_SEEDS))
    assert (rel["min_required"] == 168).all() and not rel["gate_passed"].any()


@pytest.mark.criteria("S10-R12.14", "S10-R12.15", "S10-R21.5")
def test_extension_analysis_adds_extended_tables_beside_the_final_result(tmp_path: Path) -> None:
    raw, missing = make_raw_table(PLAN, rng_seed=21, p_missing=0.05)
    fails = failures_for(missing)
    run_dir = write_fake_run(tmp_path, raw, fails)
    ext = {c: EXTENSION_SEEDS for c in PLAN.cells}
    kwargs = dict(v2=None, enforce_hashes=False, plan=PLAN, stats_cfg=FAST_CFG, development_root=tmp_path / "dev",
                  results_root=tmp_path, cancel_probs={})
    written = analyze.run_final(run_dir, extension_seeds_by_cell=ext, **kwargs)
    names = {p.name for p in written}
    extended = {n for n in names if "extended" in n}
    assert extended >= {"s10_reliability_extended.csv", "s10_family_stats_extended.csv", "s10_reading_rules_extended.csv",
                        "s10_side_by_side_extended.csv"}
    assert "s10_reading_rules.csv" in names
    for path in written:
        assert path.with_suffix(".manifest.json").is_file()
    rel_ext = pd.read_csv(run_dir / "analysis" / "s10_reliability_extended.csv")
    assert set(rel_ext["config_id"]) == set(PLAN.cells) and (rel_ext["n_planned"] == 40).all()
    assert (rel_ext["evidence_label"] == "exploratory").all() and rel_ext["table_note"].str.contains("168").all()
    side = pd.read_csv(run_dir / "analysis" / "s10_side_by_side_extended.csv")
    assert (side["final_n_planned"] == 30).all() and (side["extended_n_planned"] == 40).all()
    fam_ext = pd.read_csv(run_dir / "analysis" / "s10_family_stats_extended.csv")
    assert (fam_ext["analysis"] == "extended").all()
    assert fam_ext["family_id"].str.endswith("_EXTENDED").all()
    # the 168-of-200 files never contain an extension seed
    rel = pd.read_csv(run_dir / "analysis" / "s10_reliability.csv")
    assert (rel["seed_block_rule"] == "final_200").all() and (rel["n_planned"] == 30).all()


@pytest.mark.criteria("S10-R12.11", "S10-R12.1")
def test_final_tables_are_identical_with_and_without_extension_rows(tmp_path: Path) -> None:
    raw, missing = make_raw_table(PLAN, rng_seed=22, p_missing=0.05)
    fails = failures_for(missing)
    kwargs = dict(v2=None, enforce_hashes=False, plan=PLAN, stats_cfg=FAST_CFG, results_root=tmp_path, cancel_probs={})
    with_ext = write_fake_run(tmp_path / "a", raw, fails)
    without = write_fake_run(tmp_path / "b", raw[raw["seed"] < 1900].copy(), fails)
    analyze.run_final(with_ext, extension_seeds_by_cell={c: EXTENSION_SEEDS for c in PLAN.cells},
                      development_root=tmp_path / "deva", **kwargs)
    analyze.run_final(without, development_root=tmp_path / "devb", **kwargs)
    for name in ("s10_reliability.csv", "s10_summary.csv", "s10_family_stats.csv", "s10_reading_rules.csv"):
        a = pd.read_csv(with_ext / "analysis" / name).drop(columns=["run_id", "source_csv"], errors="ignore")
        b = pd.read_csv(without / "analysis" / name).drop(columns=["run_id", "source_csv"], errors="ignore")
        pd.testing.assert_frame_equal(a, b)
    assert not list((without / "analysis").glob("*extended*"))


@pytest.mark.criteria("S10-R12.12", "S10-R2.3")
def test_extension_rows_not_recorded_in_v2_are_refused() -> None:
    raw, missing = make_raw_table(PLAN, rng_seed=23, p_missing=0.0)
    reliability = pd.DataFrame()
    with pytest.raises(AnalysisError):
        build_extension_analysis(raw, failures_for(missing), PLAN, {"S10_BASE": EXTENSION_SEEDS[:5]}, reliability, pd.DataFrame(), FAST_CFG)
    with pytest.raises(AnalysisError):
        build_extension_analysis(raw, failures_for(missing), PLAN, {}, reliability, pd.DataFrame(), FAST_CFG)
    assert build_extension_analysis(raw[raw["seed"] < 1900], failures_for(missing), PLAN, {}, reliability, pd.DataFrame(), FAST_CFG) is None


@pytest.mark.criteria("S10-R12.12")
def test_v2_extension_seeds_must_be_1900_upward() -> None:
    assert extension_seeds_from_v2({"extension_seeds_by_cell": {"A": list(range(1900, 1950)), "B": OUT_OF_REACH, "C": []}}) == {
        "A": tuple(range(1900, 1950))
    }
    assert extension_seeds_from_v2(None) is None and extension_seeds_from_v2({"analysis_script_sha256": {}}) is None
    with pytest.raises(AnalysisError):
        extension_seeds_from_v2({"extension_seeds_by_cell": {"A": [1901, 1902]}})
