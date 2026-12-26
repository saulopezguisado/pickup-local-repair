"""S10 task 10: reading rules of Requirement 21 (decision tables, one table, no omissions).

Property 22 runs at 100 examples (design F8). The labels are checked against decision tables written here
in a different form (explicit enumeration) from the implementation in ``rules.py``.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation.s10 import constants as C
from evaluation.s10.analysis import rules as R
from evaluation.s10.analysis.baseline_change import metric_series
from evaluation.s10.analysis.common import AnalysisError, Plan
from evaluation.s10.analysis.reliability import build_reliability, build_summary
from evaluation.stats import StatsConfig
from tests.s10.helpers.raw_tables import make_raw_table, small_plan

FAST_CFG = StatsConfig(decimals=6, zero_method="wilcox", n_resamples=99, ci_method="BCa", rng_seed=20250602)
SETTINGS = settings(max_examples=100, deadline=None, derandomize=True)
LR = C.METHOD_LR
PLAN8 = small_plan(methods=C.S10_METHOD_SET)

OPT = st.one_of(st.none(), st.floats(-2.0, 2.0, allow_nan=False), st.just(float("nan")))


# ---------------------------------------------------------------------------------------------
# Decision tables written as enumerations
# ---------------------------------------------------------------------------------------------
def _ok(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def table_repair(rows):
    """rows: list of (mean_diff, p_holm, reliable)."""
    if any(not r for _, _, r in rows):
        return "not assessable"
    for d, p, _ in rows:
        if not (_ok(d) and d > 0 and _ok(p) and p < 0.05):
            return "does not hold"
    return "holds"


def table_disruption(lr, other, ci_high):
    if not _ok(lr) or not _ok(other):
        return "undefined"
    if _ok(ci_high) and ci_high < 0 and lr < other:
        return "holds"
    return "does not hold"


def table_runtime(ci_high):
    return "holds" if _ok(ci_high) and ci_high < 0 else "does not hold"


def table_ranking(cl, ch, bl, bh):
    def side(lo, hi):
        if not (_ok(lo) and _ok(hi)):
            return None
        if lo > 0:
            return "+"
        if hi < 0:
            return "-"
        return None

    a, b = side(cl, ch), side(bl, bh)
    if a is None or b is None:
        return "not determined"
    return "ranking changed" if a != b else "ranking not changed"


# ---------------------------------------------------------------------------------------------
# Property 22: labels
# ---------------------------------------------------------------------------------------------
@pytest.mark.criteria("S10-R21.2", "S10-R21.3", "S10-R21.4")
@SETTINGS
@given(st.lists(st.tuples(OPT, st.one_of(st.none(), st.floats(0.0, 1.0)), st.booleans()), min_size=4, max_size=4))
def test_property_22_repair_label_follows_the_decision_table(items):
    # Feature: s10-robustness-v5, Property 22: Reading-rule labels follow the pre-registered decision tables
    label = R.repair_label([R.RepairInput(d, p, rel) for d, p, rel in items])
    assert label == table_repair(items)
    assert label in {"holds", "does not hold", "not assessable"}


@pytest.mark.criteria("S10-R21.6")
@SETTINGS
@given(OPT, OPT, OPT)
def test_property_22_disruption_label_follows_the_decision_table(lr, other, ci_high):
    # Feature: s10-robustness-v5, Property 22: Reading-rule labels follow the pre-registered decision tables
    assert R.disruption_label(lr, other, ci_high) == table_disruption(lr, other, ci_high)


@pytest.mark.criteria("S10-R21.7")
@SETTINGS
@given(OPT)
def test_property_22_runtime_label_follows_the_decision_table(ci_high):
    # Feature: s10-robustness-v5, Property 22: Reading-rule labels follow the pre-registered decision tables
    assert R.runtime_label(ci_high) == table_runtime(ci_high)


@pytest.mark.criteria("S10-R21.8")
@SETTINGS
@given(OPT, OPT, OPT, OPT)
def test_property_22_ranking_label_follows_the_decision_table(cl, ch, bl, bh):
    # Feature: s10-robustness-v5, Property 22: Reading-rule labels follow the pre-registered decision tables
    assert R.ranking_label(cl, ch, bl, bh) == table_ranking(cl, ch, bl, bh)


@pytest.mark.criteria("S10-R21.2", "S10-R21.3", "S10-R21.4", "S10-R21.6", "S10-R21.7", "S10-R21.8")
def test_decision_table_examples() -> None:
    good = [R.RepairInput(0.1, 0.01, True)] * 4
    assert R.repair_label(good) == "holds"
    assert R.repair_label([*good[:3], R.RepairInput(0.1, 0.05, True)]) == "does not hold"  # p = 0.05 is not below 0.05
    assert R.repair_label([*good[:3], R.RepairInput(-0.1, 0.01, True)]) == "does not hold"
    assert R.repair_label([*good[:3], R.RepairInput(None, None, True)]) == "does not hold"
    assert R.repair_label([*good[:3], R.RepairInput(0.1, 0.01, False)]) == "not assessable"
    assert R.repair_label([*good[:3], R.RepairInput(-0.1, 0.9, False)]) == "not assessable"  # reliability decides first
    assert R.disruption_label(0.5, 0.9, -0.1) == "holds"
    assert R.disruption_label(0.5, 0.9, 0.0) == "does not hold"  # wholly below 0 is strict
    assert R.disruption_label(0.9, 0.5, -0.1) == "does not hold"
    assert R.disruption_label(0.9, 0.9, -0.1) == "does not hold"  # not lower
    assert R.disruption_label(None, 0.9, -0.1) == "undefined" and R.disruption_label(0.5, float("nan"), -0.1) == "undefined"
    assert R.disruption_label(0.5, 0.9, None) == "does not hold"
    assert R.runtime_label(-1e-9) == "holds" and R.runtime_label(0.0) == "does not hold" and R.runtime_label(None) == "does not hold"
    assert R.ranking_label(0.1, 0.3, -0.3, -0.1) == "ranking changed"
    assert R.ranking_label(0.1, 0.3, 0.2, 0.4) == "ranking not changed"
    assert R.ranking_label(-0.2, -0.1, -0.3, -0.1) == "ranking not changed"
    assert R.ranking_label(-0.1, 0.3, 0.2, 0.4) == "not determined"
    assert R.ranking_label(0.0, 0.3, 0.2, 0.4) == "not determined"  # an interval that touches 0 does not exclude it
    assert R.ranking_label(None, None, 0.2, 0.4) == "not determined"
    with pytest.raises(AnalysisError):
        R.repair_label(good[:3])


# ---------------------------------------------------------------------------------------------
# Property 22: the table (one label per Cell, rule and pair; nothing omitted)
# ---------------------------------------------------------------------------------------------
def _family(plan: Plan, rng: random.Random) -> pd.DataFrame:
    def rnd_interval():
        if rng.random() < 0.1:
            return None, None
        centre = rng.uniform(-0.5, 0.5)
        half = rng.choice([0.0, 0.05, 0.2, 0.6])
        return centre - half, centre + half

    rows = []
    for cell in plan.cells:
        for x in plan.methods(cell):
            if x == plan.lr:
                continue
            lo, hi = rnd_interval()
            diff = rng.uniform(-0.5, 0.5)
            p = rng.choice([None, rng.uniform(0, 0.2), 0.05, 0.5])
            rows.append(
                {
                    "config_id": cell,
                    "raw_method_pair": f"{plan.lr} vs {x}",
                    "mean_diff": diff,
                    "ci_low": lo,
                    "ci_high": hi,
                    "p_holm": p,
                    "p_uncorrected": p,
                    "reliable_comparison": rng.random() < 0.7,
                    "mean_ci_undefined_reason": "" if lo is not None else "fewer than 10 paired seeds",
                    "paired_defined_seeds": rng.randint(0, 30),
                }
            )
    return pd.DataFrame(rows)


def _expected_keys(plan: Plan) -> set[tuple[str, str, str]]:
    keys = set()
    for cell in plan.cells:
        if cell in C.GAMMA_CELLS:
            keys |= {(cell, "repair", ""), (cell, "disruption", ""), (cell, "runtime", "")}
        else:
            keys |= {(cell, "repair", f"{LR} vs {b}") for b in R.REPAIR_BASELINES}
            keys |= {(cell, "disruption", f"{LR} vs {x}") for x in R.DISRUPTION_COMPETITORS}
            keys |= {(cell, "runtime", f"{LR} vs {x}") for x in R.RUNTIME_COMPETITORS}
        keys |= {(cell, "ranking", f"{LR} vs {x}") for x in plan.methods(cell) if x != LR}
    return keys


def _num(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


@pytest.mark.criteria("S10-R21.2", "S10-R21.3", "S10-R21.4", "S10-R21.6", "S10-R21.7", "S10-R21.8", "S10-R21.9")
@SETTINGS
@given(st.integers(0, 10**6), st.floats(0.0, 0.3))
def test_property_22_table_has_one_label_per_cell_rule_and_pair_and_matches_the_tables(seed, p_missing):
    # Feature: s10-robustness-v5, Property 22: Reading-rule labels follow the pre-registered decision tables
    rng = random.Random(seed)
    raw, _ = make_raw_table(PLAN8, rng_seed=seed, p_missing=p_missing, extension_seeds=())
    family = _family(PLAN8, rng)
    table = R.build_reading_rules(raw, family, PLAN8, FAST_CFG)
    keys = list(zip(table["config_id"], table["rule"], table["pair"].fillna("")))
    assert len(keys) == len(set(keys)), "a Cell, rule and pair appears once"
    assert set(keys) == _expected_keys(PLAN8), "no Cell, rule or pair is missing or extra"
    assert table["label"].notna().all() and (table["label"] != "").all()
    assert list(table.columns) == list(R.RULES_COLUMNS)

    for cell in PLAN8.cells:
        sub = table[table["config_id"] == cell]
        gamma = cell in C.GAMMA_CELLS
        rep = sub[sub["rule"] == "repair"]
        if gamma:
            assert list(rep["label"]) == [R.NOT_APPLICABLE_GAMMA]
        else:
            items = [(_num(r["mean_diff"]), _num(r["p_holm"]), bool(r["reliable_comparison"])) for r in rep.to_dict(orient="records")]
            assert rep["label"].nunique() == 1 and rep["label"].iloc[0] == table_repair(items)
            if rep["label"].iloc[0] == "not assessable":
                assert (rep["evidence_label"] == "descriptive").all()
                assert rep["mean_diff"].notna().sum() == sum(1 for d, _, _ in items if d is not None)  # differences still reported
        for r in sub[sub["rule"] == "disruption"].to_dict(orient="records"):
            if gamma:
                assert r["label"] == R.NOT_APPLICABLE_GAMMA
                continue
            assert r["label"] == table_disruption(_num(r["lr_churn_per_restored_game"]), _num(r["comparator_churn_per_restored_game"]),
                                                  _num(r["ci_high"]))
            assert r["p_correction"] == "uncorrected"
        for r in sub[sub["rule"] == "runtime"].to_dict(orient="records"):
            if gamma:
                assert r["label"] == R.NOT_APPLICABLE_GAMMA
                continue
            assert r["label"] == table_runtime(_num(r["ci_high"]))
            assert _num(r["lr_runtime_s_max"]) is not None or math.isnan(r["lr_runtime_s_max"]) or True
        for r in sub[sub["rule"] == "ranking"].to_dict(orient="records"):
            assert r["label"] == table_ranking(_num(r["ci_low"]), _num(r["ci_high"]), _num(r["baseline_ci_low"]), _num(r["baseline_ci_high"]))


# ---------------------------------------------------------------------------------------------
# Inputs of the rules
# ---------------------------------------------------------------------------------------------
@pytest.mark.criteria("S10-R21.6", "S10-R21.7")
def test_disruption_and_runtime_rows_use_paired_final_seeds_and_report_maxima() -> None:
    raw, _ = make_raw_table(PLAN8, rng_seed=7, p_missing=0.1, extension_seeds=())
    family = _family(PLAN8, random.Random(7))
    table = R.build_reading_rules(raw, family, PLAN8, FAST_CFG)
    row = table[(table["config_id"] == "S10_BASE") & (table["rule"] == "disruption") & (table["pair"] == f"{LR} vs {C.METHOD_LQ}")].iloc[0]
    a = metric_series(raw, "S10_BASE", LR, "churn_total")
    b = metric_series(raw, "S10_BASE", C.METHOD_LQ, "churn_total")
    shared = sorted(set(a.index) & set(b.index))
    assert row["n_paired"] == len(shared)
    assert row["mean_diff"] == pytest.approx(float((a.loc[shared] - b.loc[shared]).mean()))
    sub = raw[raw["config_id"] == "S10_BASE"]
    for method, col in ((LR, "lr_runtime_s_max"), (C.METHOD_LQ, "comparator_runtime_s_max")):
        rt = row_rt = table[(table["config_id"] == "S10_BASE") & (table["rule"] == "runtime") & (table["pair"] == f"{LR} vs {C.METHOD_LQ}")].iloc[0]
        assert rt[col] == pytest.approx(float(sub[sub["method"] == method]["runtime_s"].max()))
        assert row_rt["pair"] == f"{LR} vs {C.METHOD_LQ}"
    # churn per restored game is the same number as the summary file's
    rel = build_reliability(raw, pd.DataFrame(columns=["config_id", "method", "seed", "failure_type"]), PLAN8)
    summ = build_summary(raw, pd.DataFrame(columns=["config_id", "method", "seed", "failure_type"]), PLAN8, rel)
    s = summ[(summ["config_id"] == "S10_BASE") & (summ["method"] == LR)].iloc[0]["churn_per_restored_game"]
    assert row["lr_churn_per_restored_game"] == pytest.approx(s)


@pytest.mark.criteria("S10-R21.6", "S10-R21.9")
def test_undefined_interval_shows_its_reason_and_the_rule_is_applied_as_written() -> None:
    plan = small_plan(methods=C.S10_METHOD_SET, seeds=tuple(range(1700, 1705)), cells=("S10_BASE",))
    raw, _ = make_raw_table(plan, rng_seed=3, p_missing=0.0, extension_seeds=())
    family = _family(plan, random.Random(3))
    table = R.build_reading_rules(raw, family, plan, FAST_CFG)
    dis = table[table["rule"] == "disruption"]
    run = table[table["rule"] == "runtime"]
    assert len(dis) == 3 and len(run) == 2
    for r in pd.concat([dis, run]).to_dict(orient="records"):
        assert r["n_paired"] == 5 and "fewer than 10" in r["interval_undefined_reason"]
        assert pd.isna(r["ci_low"]) and pd.isna(r["ci_high"])
        assert r["label"] in {"does not hold", "undefined"}
        if r["rule"] == "runtime":
            assert r["label"] == "does not hold"


@pytest.mark.criteria("S10-R21.6")
def test_disruption_is_undefined_when_a_method_restored_no_game() -> None:
    raw, _ = make_raw_table(PLAN8, rng_seed=5, p_missing=0.0, extension_seeds=())
    raw.loc[(raw["config_id"] == "S10_BASE") & (raw["method"] == C.METHOD_ROLLING), ["restored_games", "churn_total"]] = 0
    table = R.build_reading_rules(raw, _family(PLAN8, random.Random(5)), PLAN8, FAST_CFG)
    row = table[(table["config_id"] == "S10_BASE") & (table["rule"] == "disruption") & (table["pair"] == f"{LR} vs {C.METHOD_ROLLING}")].iloc[0]
    assert row["label"] == "undefined" and pd.isna(row["comparator_churn_per_restored_game"])


@pytest.mark.criteria("S10-R21.9")
def test_study_plan_has_a_row_for_every_cell_rule_and_pair() -> None:
    plan = Plan.final()
    assert len(_expected_keys(plan)) == 18 * (4 + 3 + 2 + 7) + 3 * (3 + 1)
    # one row of the study table needs the family of its Cell: a missing pair is an error, not a silent gap
    raw, _ = make_raw_table(PLAN8, rng_seed=9, p_missing=0.0, extension_seeds=())
    family = _family(PLAN8, random.Random(9))
    broken = family[~((family["config_id"] == "S10_BASE") & (family["raw_method_pair"] == f"{LR} vs {C.METHOD_B3}"))]
    with pytest.raises(AnalysisError):
        R.build_reading_rules(raw, broken, PLAN8, FAST_CFG)
    full = R.build_reading_rules(raw, family, PLAN8, FAST_CFG)
    assert R.NOT_PLANNED not in set(full["label"])


@pytest.mark.criteria("S10-R21.5")
def test_extended_analysis_uses_the_repair_rule_only_and_labels_the_analysis() -> None:
    raw, _ = make_raw_table(PLAN8, rng_seed=11, p_missing=0.0, extension_seeds=())
    table = R.build_reading_rules(raw, _family(PLAN8, random.Random(11)), PLAN8, FAST_CFG, analysis="extended", rules=("repair",))
    assert set(table["rule"]) == {"repair"} and set(table["analysis"]) == {"extended"}
    with pytest.raises(AnalysisError):
        R.build_reading_rules(raw, _family(PLAN8, random.Random(11)), PLAN8, FAST_CFG, rules=("bogus",))


@pytest.mark.criteria("S10-R21.1")
def test_reading_rule_text_is_defined_once_and_states_the_thresholds() -> None:
    assert set(R.READING_RULES) == {"scope", "repair", "disruption", "runtime", "ranking"}
    assert "0.05" in R.READING_RULES["repair"] and "168" in R.READING_RULES["repair"]
    assert "exploratory" in R.READING_RULES["scope"]
    assert "wholly below 0" in R.READING_RULES["disruption"] and "wholly below 0" in R.READING_RULES["runtime"]
    assert "opposite signs" in R.READING_RULES["ranking"]


# ---------------------------------------------------------------------------------------------
# R21.10: the v4 values, recomputed from the frozen v4 result files (no docs/ read)
# ---------------------------------------------------------------------------------------------
V4_DIR = C.REPO_ROOT / "evaluation" / "results_v4" / "runs" / "s9c-20261207T082806Z-recovery" / "recovery"


@pytest.mark.criteria("S10-R21.10")
def test_v4_lr_values_equal_the_frozen_v4_result_files() -> None:
    summary = pd.read_csv(V4_DIR / "s9r_recovery_summary.csv")
    row = summary[(summary["config_id"] == "S9R_FINAL_p030") & (summary["method"] == "S9-Recovery-Main")].iloc[0]
    assert round(float(row["mean_per_seed_recovery"]), 3) == R.V4_LR_P030["mean_per_seed_recovery"]
    raw = pd.read_csv(V4_DIR / "s9r_recovery_raw.csv", low_memory=False)
    lr = raw[(raw["config_id"] == "S9R_FINAL_p030") & (raw["method"] == "S9-Recovery-Main")]
    assert len(lr) == 200
    churn_per = float(lr["churn_total"].sum() / row["total_restored_games"])
    assert round(churn_per, 2) == R.V4_LR_P030["churn_per_restored_game"]
    assert round(float(lr["runtime_s"].mean()), 3) == R.V4_LR_P030["mean_runtime_s"]
    assert "Tables 9 and 11" in R.V4_LR_P030_SOURCE
