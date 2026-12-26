"""S9 static/recovery statistical-family tests (task 7).

Covers the pre-registered family membership, difference orientation, the
independent paired-seed/NaN audit, all-zero and insufficient-data branches,
undefined interval reasons, win/tie/loss counts, raw/resolved method pairs,
the exact 1400-1499 full-seed rule, and the independent manual Holm audit.
Recovery tests cover the four-member p=0.30 primary family, the exploratory
p=0.20 family, zero-loss undefined rates, and the 168/200 reliability gate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, strategies as st
from statsmodels.stats.multitest import multipletests

from evaluation.s9.analyze_recovery import (
    RECOVERY_COMPARATORS,
    RECOVERY_EXPLORATORY_CONFIG_ID,
    RECOVERY_PRIMARY_CONFIG_ID,
    analyze_recovery,
    build_recovery_exploratory_family,
    build_recovery_primary_family,
    build_recovery_secondary_stats,
    recovery_exploratory_pairs,
    recovery_primary_pairs,
    recovery_success_rule,
)
from evaluation.s9.analyze_static import (
    HOLM_TOLERANCE,
    REASON_ALL_ZERO,
    REASON_BCA_UNDEFINED,
    STATIC_HOLM_CHECK_COLUMNS,
    STATIC_PRIMARY_CONFIG_IDS,
    DuplicateRawKeyError,
    analyze_static,
    build_static_primary_family,
    build_static_secondary_stats,
    default_stats_config,
    exact_seed_set,
    fallback_primary_pairs,
    full_100_seed_rule,
    independent_holm_check,
    manual_holm_adjustments,
    paired_seed_matrix,
    static_primary_pairs,
    static_success_rule,
    write_static_analysis,
)
from evaluation.s9.config import (
    CONFIRMATORY_SEEDS,
    RECOVERY_SEEDS,
    verify_frozen_stats,
)
from evaluation.s9.schemas import (
    S9_RECOVERY_STATISTICS_COLUMNS,
    S9_STATISTICS_COLUMNS,
)
from evaluation.s9.seed_guard import paired_seed_set_hash
from evaluation.stats import StatsConfig, _paired_matrix

# Small resample budget keeps the suite fast.  The frozen 9,999-resample
# setting is asserted separately and is the production default.
FAST_STATS = StatsConfig(
    decimals=6,
    zero_method="wilcox",
    n_resamples=199,
    ci_method="BCa",
    rng_seed=20250602,
    n_permutations=199,
    perm_seed=20250603,
)

STATIC_METHODS = ("S9-Static-Main", "B3-repair")
RECOVERY_METHODS = (
    "S9-Recovery-Main",
    "B1",
    "B2",
    "B3",
    "B4",
    "Proposed",
    "S9-Recovery-no_recovery",
    "S9-Recovery-no_arrival_repair",
)


def _static_frame(
    value_fn,
    *,
    methods=STATIC_METHODS,
    seeds=CONFIRMATORY_SEEDS,
    configs=STATIC_PRIMARY_CONFIG_IDS,
    resolved=None,
):
    """Build an S9-shaped static raw frame from ``value_fn``."""

    resolved = resolved or {}
    rows = []
    for config_id in configs:
        for method in methods:
            for seed in seeds:
                value = float(value_fn(config_id, method, seed))
                rows.append(
                    {
                        "config_id": config_id,
                        "method": method,
                        "seed": int(seed),
                        "formation_rate": value,
                        "quality": value * 100.0,
                        "fill_rate": value,
                        "runtime_s": 0.1 + (seed % 7) * 0.001,
                        "resolved_method_id": resolved.get(method, method),
                        "recovery_rate": np.nan,
                        "lost_games": 0,
                        "restored_games": 0,
                    }
                )
    return pd.DataFrame(rows)


def _recovery_frame(
    rate_fn,
    lost_fn,
    *,
    methods=RECOVERY_METHODS,
    seeds=RECOVERY_SEEDS,
    configs=(RECOVERY_PRIMARY_CONFIG_ID, RECOVERY_EXPLORATORY_CONFIG_ID),
    resolved=None,
):
    """Build an S9-shaped recovery raw frame from rate/lost functions."""

    resolved = resolved or {}
    rows = []
    for config_id in configs:
        for method in methods:
            for seed in seeds:
                lost = int(lost_fn(config_id, method, seed))
                rate = rate_fn(config_id, method, seed)
                rate = float(rate) if rate is not None else np.nan
                defined = lost > 0 and np.isfinite(rate)
                rows.append(
                    {
                        "config_id": config_id,
                        "method": method,
                        "seed": int(seed),
                        "recovery_rate": rate if defined else np.nan,
                        "lost_games": lost,
                        "restored_games": rate * lost if defined else 0.0,
                        "post_cancel_formation_rate": rate if defined else np.nan,
                        "same_event_share": rate if defined else np.nan,
                        "recovery_later_mean_min": 1.0 + (seed % 5),
                        "kickoff_left_min_mean": 2.0 + (seed % 3),
                        "displaced_per_recovery_mean": 0.1,
                        "handler_wall_s_mean": 0.01,
                        "churn_total": 1 + seed % 4,
                        "reassignments_total": 1 + seed % 3,
                        "recruits_total": 1 + seed % 2,
                        "arrivals": 3 + seed % 5,
                        "resolved_method_id": resolved.get(method, method),
                    }
                )
    return pd.DataFrame(rows)


def _failure_rows(config_id, method, seeds, failure_type="timeout"):
    return pd.DataFrame(
        [
            {
                "config_id": config_id,
                "method": method,
                "seed": int(seed),
                "failure_type": failure_type,
                "description": "fixture",
            }
            for seed in seeds
        ]
    )


def _noisy_value(base, seed, rng, scale=0.02):
    return base + rng.normal(0.0, scale)


# ---------------------------------------------------------------------------
# Frozen settings
# ---------------------------------------------------------------------------
@pytest.mark.criteria("9.2")
def test_frozen_statistics_settings_are_reused():
    cfg = default_stats_config()
    assert verify_frozen_stats() is True
    assert cfg.decimals == 6
    assert cfg.zero_method == "wilcox"
    assert cfg.n_resamples == 9999
    assert cfg.ci_method == "BCa"
    assert cfg.rng_seed == 20250602
    assert cfg.n_permutations == 9999
    assert cfg.perm_seed == 20250603


# ---------------------------------------------------------------------------
# Raw-key uniqueness and independent pairing
# ---------------------------------------------------------------------------
@pytest.mark.criteria("9.1", "9.2")
def test_duplicate_raw_keys_are_rejected_before_analysis():
    frame = _static_frame(lambda c, m, s: 0.5, seeds=tuple(range(1400, 1420)))
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    with pytest.raises(DuplicateRawKeyError, match="duplicate"):
        analyze_static(duplicated, stats_cfg=FAST_STATS)
    with pytest.raises(DuplicateRawKeyError, match="duplicate"):
        build_static_primary_family(duplicated, stats_cfg=FAST_STATS)
    with pytest.raises(DuplicateRawKeyError, match="duplicate"):
        build_static_secondary_stats(duplicated, stats_cfg=FAST_STATS)

    recovery = _recovery_frame(
        lambda c, m, s: 0.5,
        lambda c, m, s: 1,
        seeds=tuple(range(1500, 1520)),
    )
    recovery_dup = pd.concat([recovery, recovery.iloc[[0]]], ignore_index=True)
    with pytest.raises(DuplicateRawKeyError, match="duplicate"):
        analyze_recovery(recovery_dup, stats_cfg=FAST_STATS)


@pytest.mark.criteria("9.2")
def test_independent_paired_matrix_matches_frozen_nan_filtering_and_order():
    seeds = tuple(range(1400, 1420))
    a = {
        1400: 1.0,
        1401: np.nan,
        1402: 3.0,
        1403: np.nan,
        1404: 5.0,
        1405: 6.0,
    }
    b = {
        1400: 1.5,
        1401: 2.5,
        1402: np.nan,
        1403: np.nan,
        1404: 5.5,
        1406: 7.5,
    }
    rows = []
    for seed in seeds:
        if seed in a:
            rows.append(
                {
                    "config_id": "S9C_STATIC_500x10",
                    "method": "A",
                    "seed": seed,
                    "formation_rate": a[seed],
                }
            )
        if seed in b:
            rows.append(
                {
                    "config_id": "S9C_STATIC_500x10",
                    "method": "B",
                    "seed": seed,
                    "formation_rate": b[seed],
                }
            )
    frame = pd.DataFrame(rows)

    matrix = paired_seed_matrix(
        frame, "S9C_STATIC_500x10", "A", "B", "formation_rate"
    )
    long = frame.rename(columns={"formation_rate": "value"})
    frozen_values, frozen_excluded = _paired_matrix(long, ["A", "B"])

    # Kept seeds are ascending and exactly the seeds defined for both methods.
    assert matrix.seeds == (1400, 1404)
    assert matrix.n == 2
    assert matrix.seeds == tuple(sorted(matrix.seeds))
    assert matrix.seeds_excluded == frozen_excluded
    np.testing.assert_array_equal(
        np.column_stack([matrix.values_a, matrix.values_b]), frozen_values
    )

    # A method absent entirely: every seed is excluded, matching the frozen
    # pivot's re-added all-NaN column.
    only_a = frame[frame["method"] == "A"]
    missing = paired_seed_matrix(
        only_a, "S9C_STATIC_500x10", "A", "B", "formation_rate"
    )
    _, frozen_missing_excluded = _paired_matrix(
        only_a.rename(columns={"formation_rate": "value"}), ["A", "B"]
    )
    assert missing.n == 0
    assert missing.seeds_excluded == frozen_missing_excluded


# ---------------------------------------------------------------------------
# Static family membership and orientation
# ---------------------------------------------------------------------------
@pytest.mark.criteria("9.1", "9.3", "9.7")
def test_static_primary_family_has_exactly_two_candidate_pairs():
    assert static_primary_pairs() == (
        ("S9C_STATIC_500x10", "S9-Static-Main", "B3-repair"),
        ("S9C_STATIC_250x25", "S9-Static-Main", "B3-repair"),
    )
    rng = np.random.default_rng(7)
    frame = _static_frame(
        lambda c, m, s: _noisy_value(
            0.55 if m == "S9-Static-Main" else 0.50, s, rng
        ),
        resolved={"S9-Static-Main": "S9-V4-LS", "B3-repair": "B3-repair"},
    )
    result = build_static_primary_family(frame, stats_cfg=FAST_STATS)

    assert len(result.primary) == 2
    assert result.family_id == "S9_PRIMARY_STATIC"
    assert tuple(result.primary["config_id"]) == STATIC_PRIMARY_CONFIG_IDS
    assert set(result.primary["method_pair"]) == {
        "S9-Static-Main vs B3-repair"
    }
    assert set(result.primary["resolved_method_pair"]) == {
        "S9-V4-LS vs B3-repair"
    }
    assert set(result.primary["comparison_role"]) == {"primary"}
    for row in result.primary.to_dict(orient="records"):
        assert row["n"] == 100
        assert row["mean_diff"] > 0
        assert row["wins"] > row["losses"]
        assert bool(row["paired_seed_set_exact"]) is True
        assert bool(row["full_100_seed_rule_met"]) is True
        assert row["primary_failure_count"] == 0
        assert row["p_holm"] is not None
    assert bool(result.holm_check["check_passed"].all())
    assert bool(result.holm_check["seed_set_check_passed"].all())
    assert static_success_rule(result.primary) is True


@pytest.mark.criteria("9.1", "9.10")
def test_fallback_family_is_b3_repair_minus_proposed():
    assert fallback_primary_pairs() == (
        ("S9C_STATIC_500x10", "S9-Static-Main", "Proposed"),
        ("S9C_STATIC_250x25", "S9-Static-Main", "Proposed"),
    )
    rng = np.random.default_rng(11)
    frame = _static_frame(
        lambda c, m, s: _noisy_value(
            0.55 if m == "S9-Static-Main" else 0.45, s, rng
        ),
        methods=("S9-Static-Main", "Proposed"),
        resolved={"S9-Static-Main": "B3-repair", "Proposed": "Proposed"},
    )
    result = build_static_primary_family(
        frame, selection_path="fallback", stats_cfg=FAST_STATS
    )

    assert len(result.primary) == 2
    assert result.family_id == "S9_FALLBACK_STATIC"
    assert set(result.primary["raw_method_pair"]) == {
        "S9-Static-Main vs Proposed"
    }
    assert set(result.primary["resolved_method_pair"]) == {
        "B3-repair vs Proposed"
    }
    for row in result.primary.to_dict(orient="records"):
        assert row["mean_diff"] > 0  # B3-repair minus Proposed, not the reverse
        assert row["wins"] > row["losses"]


@pytest.mark.criteria("9.3", "9.4")
def test_adding_baselines_does_not_change_primary_membership_or_values():
    def selected_value(method, seed):
        base = 0.55 if method == "S9-Static-Main" else 0.50
        return base + (((seed * 37) % 101) - 50) / 10000.0

    frame = _static_frame(
        lambda c, m, s: selected_value(m, s)
    )
    baseline = build_static_primary_family(frame, stats_cfg=FAST_STATS)

    bases = {
        "S9-Static-Main": 0.55,
        "B3-repair": 0.50,
        "B1": 0.30,
        "B2": 0.31,
        "B3": 0.32,
        "B4": 0.33,
        "Proposed": 0.40,
    }
    augmented = _static_frame(
        lambda c, m, s: bases[m] + (((s * 37) % 101) - 50) / 10000.0,
        methods=("S9-Static-Main", "B3-repair", "B1", "B2", "B3", "B4", "Proposed"),
    )
    with_baselines = build_static_primary_family(augmented, stats_cfg=FAST_STATS)

    assert len(with_baselines.primary) == 2
    assert tuple(with_baselines.primary["config_id"]) == (
        STATIC_PRIMARY_CONFIG_IDS
    )
    assert set(with_baselines.primary["method_pair"]) == {
        "S9-Static-Main vs B3-repair"
    }
    # The primary rows are computed from the same selected values; baseline
    # rows are ignored, so the primary family is unchanged.
    pd.testing.assert_frame_equal(
        baseline.primary.reset_index(drop=True),
        with_baselines.primary.reset_index(drop=True),
    )


@pytest.mark.criteria("9.9")
def test_static_secondary_comparisons_are_descriptive_only():
    frame = _static_frame(
        lambda c, m, s: 0.5
        + (0.1 if m == "S9-Static-Main" else 0.0)
        + (((s * 17) % 23) - 11) / 1000.0,
        methods=("S9-Static-Main", "B3-repair", "B1", "Proposed"),
    )
    secondary = build_static_secondary_stats(frame, stats_cfg=FAST_STATS)

    assert len(secondary) > 0
    assert set(secondary["family_id"]) == {"S9_SECONDARY_DESCRIPTIVE"}
    assert set(secondary["comparison_role"]) == {"secondary_descriptive"}
    assert set(secondary["metric"]) == {
        "formation_rate",
        "quality",
        "fill_rate",
        "runtime_s",
    }
    assert "S9_PRIMARY_STATIC" not in set(secondary["family_id"])
    # Descriptive rows carry no confirmatory Holm claim.
    assert all(
        value is None or pd.isna(value) for value in secondary["p_holm"]
    )


# ---------------------------------------------------------------------------
# All-zero, insufficient, intervals, win/tie/loss
# ---------------------------------------------------------------------------
@pytest.mark.criteria("9.6")
def test_all_zero_pair_is_no_difference_and_cannot_claim_improvement():
    frame = _static_frame(lambda c, m, s: 0.5)
    result = build_static_primary_family(frame, stats_cfg=FAST_STATS)
    row = result.primary.iloc[0]

    assert row["status"] == "no difference"
    assert row["p_uncorrected"] is None or pd.isna(row["p_uncorrected"])
    assert row["p_holm"] is None or pd.isna(row["p_holm"])
    assert row["effect_size"] == 0.0
    assert (row["ci_low"], row["ci_high"]) == (0.0, 0.0)
    assert row["median_ci_undefined_reason"] == REASON_ALL_ZERO
    assert row["ties"] == 100
    assert row["wins"] == 0 and row["losses"] == 0
    assert bool(row["full_100_seed_rule_met"]) is True
    assert static_success_rule(result.primary) is False


@pytest.mark.criteria("9.6")
def test_fewer_than_ten_pairs_is_insufficient_data():
    seeds = tuple(range(1400, 1409))
    frame = _static_frame(lambda c, m, s: 0.5 + (m == "S9-Static-Main"), seeds=seeds)
    result = build_static_primary_family(frame, stats_cfg=FAST_STATS)
    row = result.primary.iloc[0]

    assert row["status"] == "insufficient data"
    assert row["n"] == 9
    assert row["p_uncorrected"] is None or pd.isna(row["p_uncorrected"])
    assert bool(row["full_100_seed_rule_met"]) is False
    assert row["mean_ci_undefined_reason"] == "insufficient_data"
    assert static_success_rule(result.primary) is False


@pytest.mark.criteria("9.5")
def test_win_tie_loss_and_difference_orientation_use_rounded_differences():
    def value_fn(config_id, method, seed):
        if method == "B3-repair":
            return 0.5
        offset = (seed - 1400) % 4
        if offset == 0:
            return 0.501
        if offset == 1:
            return 0.5
        if offset == 2:
            return 0.499
        return 0.502

    frame = _static_frame(value_fn, seeds=tuple(range(1400, 1420)))
    result = build_static_primary_family(frame, stats_cfg=FAST_STATS)
    row = result.primary.iloc[0]
    # 20 seeds: +0.001 x5, 0 x5, -0.001 x5, +0.002 x5.
    assert (row["wins"], row["ties"], row["losses"]) == (10, 5, 5)
    assert row["mean_diff"] == pytest.approx(0.0005, abs=1e-12)


@pytest.mark.criteria("9.6")
def test_undefined_rank_biserial_endpoints_have_reason_not_zero(monkeypatch):
    import evaluation.stats as stats_mod

    def _undefined_ci(*_args, **_kwargs):
        return (None, None)

    monkeypatch.setattr(stats_mod, "rank_biserial_ci", _undefined_ci)
    rng = np.random.default_rng(23)
    frame = _static_frame(
        lambda c, m, s: _noisy_value(
            0.55 if m == "S9-Static-Main" else 0.50, s, rng, scale=0.20
        )
    )
    result = build_static_primary_family(frame, stats_cfg=FAST_STATS)
    row = result.primary.iloc[0]

    assert row["r_ci_low"] is None or pd.isna(row["r_ci_low"])
    assert row["r_ci_high"] is None or pd.isna(row["r_ci_high"])
    assert row["r_ci_undefined_reason"] == REASON_BCA_UNDEFINED
    assert row["r_ci_undefined_reason"] != "0"


# ---------------------------------------------------------------------------
# Contributing seed set and full-seed rule
# ---------------------------------------------------------------------------
@pytest.mark.criteria("9.4", "9.8")
def test_exact_1400_1499_seed_set_hash_and_full_rule():
    rng = np.random.default_rng(29)
    frame = _static_frame(
        lambda c, m, s: _noisy_value(
            0.55 if m == "S9-Static-Main" else 0.50, s, rng
        )
    )
    result = build_static_primary_family(frame, stats_cfg=FAST_STATS)
    expected_hash = paired_seed_set_hash(CONFIRMATORY_SEEDS)

    for row, audit in zip(
        result.primary.to_dict(orient="records"),
        result.holm_check.to_dict(orient="records"),
    ):
        assert row["paired_seed_set_hash"] == expected_hash
        assert bool(row["paired_seed_set_exact"]) is True
        assert bool(row["full_100_seed_rule_met"]) is True
        assert audit["paired_seed_set_hash"] == expected_hash
        assert bool(audit["seed_set_check_passed"]) is True


@pytest.mark.criteria("9.4", "9.8")
def test_wrong_set_of_100_seeds_fails_full_seed_rule_and_audit():
    wrong_seeds = tuple(range(1300, 1400))
    rng = np.random.default_rng(31)
    frame = _static_frame(
        lambda c, m, s: _noisy_value(
            0.55 if m == "S9-Static-Main" else 0.50, s, rng
        ),
        seeds=wrong_seeds,
    )
    result = build_static_primary_family(frame, stats_cfg=FAST_STATS)
    row = result.primary.iloc[0]
    audit = result.holm_check.iloc[0]

    assert row["n"] == 100
    assert bool(row["paired_seed_set_exact"]) is False
    assert bool(row["full_100_seed_rule_met"]) is False
    assert row["paired_seed_set_hash"] == paired_seed_set_hash(wrong_seeds)
    assert bool(audit["seed_set_check_passed"]) is False


@pytest.mark.criteria("9.4", "9.8")
def test_missing_seed_fails_exact_set_and_failure_count_blocks_full_rule():
    seeds = tuple(seed for seed in CONFIRMATORY_SEEDS if seed != 1450)
    rng = np.random.default_rng(37)
    frame = _static_frame(
        lambda c, m, s: _noisy_value(
            0.55 if m == "S9-Static-Main" else 0.50, s, rng
        ),
        seeds=seeds,
    )
    result = build_static_primary_family(frame, stats_cfg=FAST_STATS)
    row = result.primary.iloc[0]
    assert row["n"] == 99
    assert bool(row["paired_seed_set_exact"]) is False
    assert bool(row["full_100_seed_rule_met"]) is False

    full = _static_frame(
        lambda c, m, s: _noisy_value(
            0.55 if m == "S9-Static-Main" else 0.50, s, rng
        )
    )
    failures = _failure_rows(
        STATIC_PRIMARY_CONFIG_IDS[0], "S9-Static-Main", (1400,), "timeout"
    )
    with_failure = build_static_primary_family(
        full, failures=failures, stats_cfg=FAST_STATS
    )
    first, second = with_failure.primary.to_dict(orient="records")
    assert first["primary_failure_count"] == 1
    assert bool(first["full_100_seed_rule_met"]) is False
    assert second["primary_failure_count"] == 0
    assert bool(second["full_100_seed_rule_met"]) is True
    assert bool(with_failure.holm_check.iloc[0]["seed_set_check_passed"]) is False


# ---------------------------------------------------------------------------
# Independent Holm audit
# ---------------------------------------------------------------------------
@pytest.mark.criteria("9.4")
def test_manual_holm_step_down_matches_statsmodels_within_1e_15():
    p_values = [0.001, 0.008, 0.02, 0.03, 0.20, 0.90]
    _, expected, _, _ = multipletests(p_values, method="holm")
    manual = manual_holm_adjustments(p_values)

    assert len(manual) == len(p_values)
    for actual_value, expected_value in zip(manual, expected):
        assert actual_value is not None
        assert abs(actual_value - float(expected_value)) <= HOLM_TOLERANCE

    manual_check, differences, passed = independent_holm_check(
        p_values, [float(value) for value in expected]
    )
    assert passed is True
    assert all(
        difference is not None and difference <= HOLM_TOLERANCE
        for difference in differences
    )

    # Only available p-values enter m; a lone p-value is not multiplied by two.
    assert manual_holm_adjustments([0.02, None]) == [0.02, None]
    assert manual_holm_adjustments([None, None]) == [None, None]


@pytest.mark.criteria("9.4", "9.6")
def test_primary_holm_audit_rows_and_all_zero_family_member():
    rng = np.random.default_rng(41)
    frame = _static_frame(
        lambda c, m, s: _noisy_value(
            0.55 if m == "S9-Static-Main" else 0.50, s, rng
        )
    )
    result = build_static_primary_family(frame, stats_cfg=FAST_STATS)
    assert tuple(result.holm_check.columns) == STATIC_HOLM_CHECK_COLUMNS
    assert len(result.holm_check) == 2
    assert bool(result.holm_check["check_passed"].all())
    for value in result.holm_check["abs_difference"]:
        assert value is not None and value <= HOLM_TOLERANCE

    # One all-zero size leaves only one available p-value; Holm must not
    # multiply it by two and the family still has exactly two rows.
    def values(config_id, method, seed):
        if config_id == STATIC_PRIMARY_CONFIG_IDS[0]:
            return 0.5
        return _noisy_value(
            0.55 if method == "S9-Static-Main" else 0.50,
            seed,
            np.random.default_rng(5000 + seed),
        )

    mixed = _static_frame(values)
    mixed_result = build_static_primary_family(mixed, stats_cfg=FAST_STATS)
    assert len(mixed_result.primary) == 2
    tested = mixed_result.primary[
        mixed_result.primary["status"] == "tested"
    ].iloc[0]
    assert tested["p_holm"] == pytest.approx(
        tested["p_uncorrected"], abs=1e-15
    )
    assert bool(mixed_result.holm_check["check_passed"].all())


# ---------------------------------------------------------------------------
# Recovery families
# ---------------------------------------------------------------------------
def _standard_recovery_frame():
    def lost_fn(config_id, method, seed):
        return 0 if seed % 10 == 0 else 2

    def rate_fn(config_id, method, seed):
        if lost_fn(config_id, method, seed) == 0:
            return None
        base = 0.80 if method == "S9-Recovery-Main" else 0.50
        return base + ((seed % 7) - 3) * 0.01

    return _recovery_frame(
        rate_fn,
        lost_fn,
        resolved={"S9-Recovery-Main": "S9-V4-LS"},
    )


@pytest.mark.criteria("11.14")
def test_recovery_primary_family_is_exactly_four_at_p030():
    assert recovery_primary_pairs() == tuple(
        (RECOVERY_PRIMARY_CONFIG_ID, "S9-Recovery-Main", comparator)
        for comparator in RECOVERY_COMPARATORS
    )
    assert recovery_exploratory_pairs() == tuple(
        (RECOVERY_EXPLORATORY_CONFIG_ID, "S9-Recovery-Main", comparator)
        for comparator in RECOVERY_COMPARATORS
    )

    frame = _standard_recovery_frame()
    result = analyze_recovery(frame, stats_cfg=FAST_STATS, include_secondary=False)

    assert len(result.primary) == 4
    assert set(result.primary["config_id"]) == {RECOVERY_PRIMARY_CONFIG_ID}
    assert set(result.primary["family_id"]) == {"S9_RECOVERY_PRIMARY"}
    assert set(result.primary["comparison_role"]) == {"primary"}
    assert set(result.primary["method_pair"]) == {
        f"S9-Recovery-Main vs {comparator}"
        for comparator in RECOVERY_COMPARATORS
    }
    assert set(result.primary["resolved_method_pair"]) == {
        f"S9-V4-LS vs {comparator}" for comparator in RECOVERY_COMPARATORS
    }
    for row in result.primary.to_dict(orient="records"):
        assert row["n"] == 180
        assert row["defined_seeds_main"] == 180
        assert row["defined_seeds_comparator"] == 180
        assert bool(row["gate_main"]) is True
        assert bool(row["gate_comparator"]) is True
        assert row["mean_diff"] > 0
        assert row["p_holm"] is not None
    assert bool(result.primary_holm_check["check_passed"].all())
    assert len(result.primary_holm_check) == 4
    for value in result.primary_holm_check["abs_difference"]:
        assert value is not None and value <= HOLM_TOLERANCE
    assert recovery_success_rule(result.primary) is True


@pytest.mark.criteria("11.14")
def test_recovery_pairing_excludes_zero_loss_rows_even_if_rate_present():
    def lost_fn(config_id, method, seed):
        if method == "S9-Recovery-Main":
            return 0 if seed % 10 == 0 else 2
        if method == "B1":
            return 0 if seed % 10 in (0, 1) else 2
        return 2

    def rate_fn(config_id, method, seed):
        # Deliberately provide a numeric rate on zero-loss rows: the analysis
        # must still treat them as undefined because lost_games == 0.
        return 0.80 if method == "S9-Recovery-Main" else 0.50

    frame = _recovery_frame(
        rate_fn,
        lost_fn,
        methods=("S9-Recovery-Main", "B1"),
        configs=(RECOVERY_PRIMARY_CONFIG_ID,),
    )
    result = build_recovery_primary_family(frame, stats_cfg=FAST_STATS)
    row = result.primary.iloc[0]

    # Main defines 180 seeds (20 zero-loss); B1 defines 160 (40 zero-loss).
    # The paired set is their intersection: 160 seeds.
    assert row["defined_seeds_main"] == 180
    assert row["defined_seeds_comparator"] == 160
    assert row["n"] == 160
    assert bool(row["gate_main"]) is True
    assert bool(row["gate_comparator"]) is False


@pytest.mark.criteria("11.15")
def test_recovery_reliability_gate_blocks_confirmatory_claim():
    def lost_fn(config_id, method, seed):
        # Main has only 160 defined rates, below 168; baselines have 180.
        if method == "S9-Recovery-Main":
            return 0 if seed % 5 == 0 else 2
        return 0 if seed % 10 == 0 else 2

    frame = _recovery_frame(
        lambda c, m, s: 0.8 if m == "S9-Recovery-Main" else 0.5,
        lost_fn,
    )
    result = analyze_recovery(frame, stats_cfg=FAST_STATS, include_secondary=False)
    row = result.primary.iloc[0]

    assert row["defined_seeds_main"] == 160
    assert bool(row["gate_main"]) is False
    assert bool(row["gate_comparator"]) is True
    assert recovery_success_rule(result.primary) is False


@pytest.mark.criteria("11.14", "11.15")
def test_recovery_all_zero_pair_is_no_difference_and_cannot_claim():
    frame = _recovery_frame(
        lambda c, m, s: 0.5,
        lambda c, m, s: 0 if s % 10 == 0 else 2,
        methods=("S9-Recovery-Main", "B1", "B2", "B3", "B4"),
        configs=(RECOVERY_PRIMARY_CONFIG_ID,),
    )
    result = build_recovery_primary_family(frame, stats_cfg=FAST_STATS)
    row = result.primary.iloc[0]

    assert row["status"] == "no difference"
    assert row["p_holm"] is None or pd.isna(row["p_holm"])
    assert row["median_ci_undefined_reason"] == REASON_ALL_ZERO
    assert recovery_success_rule(result.primary) is False


@pytest.mark.criteria("11.6", "11.15")
def test_recovery_exploratory_and_secondary_labels_are_not_primary():
    frame = _standard_recovery_frame()
    exploratory = build_recovery_exploratory_family(frame, stats_cfg=FAST_STATS)
    assert len(exploratory.stats) == 4
    assert set(exploratory.stats["config_id"]) == {
        RECOVERY_EXPLORATORY_CONFIG_ID
    }
    assert set(exploratory.stats["family_id"]) == {"S9_RECOVERY_EXPLORATORY"}
    assert set(exploratory.stats["comparison_role"]) == {"exploratory"}
    assert bool(exploratory.holm_check["check_passed"].all())

    secondary = build_recovery_secondary_stats(frame, stats_cfg=FAST_STATS)
    assert len(secondary) > 0
    assert set(secondary["family_id"]) == {"S9_SECONDARY_DESCRIPTIVE"}
    assert set(secondary["comparison_role"]) == {"secondary_descriptive"}
    assert set(secondary["method_pair"]).issuperset(
        {
            "S9-Recovery-Main vs Proposed",
            "S9-Recovery-Main vs S9-Recovery-no_recovery",
            "S9-Recovery-Main vs S9-Recovery-no_arrival_repair",
        }
    )


# ---------------------------------------------------------------------------
# Output schemas and sibling Manifests
# ---------------------------------------------------------------------------
@pytest.mark.criteria("9.1", "9.4")
def test_static_output_files_have_schemas_and_manifests(tmp_path):
    rng = np.random.default_rng(43)
    frame = _static_frame(
        lambda c, m, s: _noisy_value(
            0.55 if m == "S9-Static-Main" else 0.50, s, rng
        )
    )
    result = analyze_static(frame, stats_cfg=FAST_STATS)
    paths = write_static_analysis(result, tmp_path, sources=["fixture.csv"])

    assert set(paths) == {"primary", "holm_check", "secondary"}
    for path in paths.values():
        assert path.is_file()
        assert path.with_suffix(".manifest.json").is_file()

    primary = pd.read_csv(paths["primary"])
    assert tuple(primary.columns) == S9_STATISTICS_COLUMNS
    holm_check = pd.read_csv(paths["holm_check"])
    assert tuple(holm_check.columns) == STATIC_HOLM_CHECK_COLUMNS
    secondary = pd.read_csv(paths["secondary"])
    assert tuple(secondary.columns) == S9_STATISTICS_COLUMNS

    recovery = analyze_recovery(
        _standard_recovery_frame(), stats_cfg=FAST_STATS
    )
    recovery_primary = recovery.primary
    assert tuple(recovery_primary.columns) == S9_RECOVERY_STATISTICS_COLUMNS


# ---------------------------------------------------------------------------
# Direct helpers
# ---------------------------------------------------------------------------
@pytest.mark.criteria("9.8")
def test_exact_seed_set_and_full_100_seed_rule_helpers():
    assert exact_seed_set(CONFIRMATORY_SEEDS) is True
    assert exact_seed_set(tuple(reversed(CONFIRMATORY_SEEDS))) is True
    assert exact_seed_set(tuple(range(1300, 1400))) is False
    assert full_100_seed_rule(CONFIRMATORY_SEEDS, 0) is True
    assert full_100_seed_rule(CONFIRMATORY_SEEDS, 1) is False
    assert full_100_seed_rule(tuple(range(1300, 1400)), 0) is False
@pytest.mark.criteria("9.2")
@given(data=st.data())
def test_independent_paired_matrix_matches_frozen_for_generated_inputs(data):
    """Property: independent pairing matches _paired_matrix on any raw shape."""

    n = data.draw(st.integers(min_value=0, max_value=12))
    seeds = list(range(1400, 1400 + n))
    rows = []
    for method in ("A", "B"):
        values = data.draw(
            st.lists(
                st.one_of(
                    st.none(),
                    st.floats(
                        min_value=-1.0,
                        max_value=1.0,
                        allow_nan=False,
                        allow_infinity=False,
                    ),
                ),
                min_size=n,
                max_size=n,
            )
        )
        for seed, value in zip(seeds, values):
            if value is None:
                continue
            rows.append(
                {
                    "config_id": "S9C_STATIC_500x10",
                    "method": method,
                    "seed": seed,
                    "formation_rate": float(value),
                }
            )
    frame = pd.DataFrame(
        rows, columns=["config_id", "method", "seed", "formation_rate"]
    )
    matrix = paired_seed_matrix(
        frame, "S9C_STATIC_500x10", "A", "B", "formation_rate"
    )
    frozen_values, frozen_excluded = _paired_matrix(
        frame.assign(value=frame["formation_rate"]), ["A", "B"]
    )

    assert matrix.n == frozen_values.shape[0]
    assert matrix.seeds_excluded == frozen_excluded
    assert matrix.seeds == tuple(sorted(matrix.seeds))
    if matrix.n:
        np.testing.assert_array_equal(
            np.column_stack([matrix.values_a, matrix.values_b]), frozen_values
        )


@pytest.mark.criteria("9.4")
@given(
    p_values=st.lists(
        st.floats(
            min_value=0.0,
            max_value=1.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=0,
        max_size=8,
    )
)
def test_manual_holm_matches_statsmodels_for_generated_p_values(p_values):
    """Property: manual step-down equals statsmodels Holm within 1e-15."""

    manual = manual_holm_adjustments(p_values)
    if not p_values:
        assert manual == []
        return
    _, expected, _, _ = multipletests(p_values, method="holm")
    assert len(manual) == len(p_values)
    for actual_value, expected_value in zip(manual, expected):
        assert actual_value is not None
        assert abs(actual_value - float(expected_value)) <= HOLM_TOLERANCE# ---------------------------------------------------------------------------
# Task 18: active config ids and competitor-family isolation
# ---------------------------------------------------------------------------
from evaluation.s9.analyze_recovery import (  # noqa: E402
    RECOVERY_ACTIVE_CONFIG_IDS,
    RECOVERY_CONFIRMATORY_CONFIG_IDS,
    build_competitor_family,
    build_recovery_family,
    recovery_applicability,
    recovery_family_specs,
)
from evaluation.s9.analyze_static import FamilyDefinitionError  # noqa: E402


@pytest.mark.criteria("11.19", "11.22")
def test_recovery_families_follow_the_active_config_id_not_a_constant():
    for config_id, family, role in (
        ("S9R_p030", "S9_RECOVERY_PRIMARY", "primary"),
        ("S9R_COMP_p030", "S9_RECOVERY_PRIMARY", "primary"),
        ("S9R_FINAL_p030", "S9_RECOVERY_PRIMARY", "primary"),
        ("S9R_p020", "S9_RECOVERY_EXPLORATORY", "exploratory"),
        ("S9R_COMP_p020", "S9_RECOVERY_EXPLORATORY", "exploratory"),
        ("S9R_FINAL_p020", "S9_RECOVERY_EXPLORATORY", "exploratory"),
    ):
        specs = recovery_family_specs(config_id=config_id)
        assert [s.method_b for s in specs] == ["B1", "B2", "B3", "B4"]
        assert {s.family_id for s in specs} == {family}
        assert {s.comparison_role for s in specs} == {role}
        assert {s.config_id for s in specs} == {config_id}
    # p=0.20 is never primary, and the tuning/unknown ids define no family.
    for bad in ("S9R_TUNE_p030", "S9R_p040", "S9R_FINAL_p010"):
        with pytest.raises(FamilyDefinitionError):
            recovery_family_specs(config_id=bad)
    assert set(RECOVERY_CONFIRMATORY_CONFIG_IDS) <= set(RECOVERY_ACTIVE_CONFIG_IDS)
    assert all(c.endswith("p030") for c in RECOVERY_CONFIRMATORY_CONFIG_IDS)


@pytest.mark.criteria("11.19", "11.22")
def test_development_ids_never_support_a_confirmatory_recovery_claim():
    def reliability(config_id):
        rows = [
            {"config_id": config_id, "method": m, "gate_passed": True}
            for m in ("S9-Recovery-Main", *RECOVERY_COMPARATORS)
        ]
        return pd.DataFrame(rows)

    final = recovery_applicability(reliability("S9R_FINAL_p030"), config_id="S9R_FINAL_p030")
    assert final.confirmatory_claim_applicable and final.evidence_status == "confirmatory"
    dev = recovery_applicability(reliability("S9R_COMP_p030"), config_id="S9R_COMP_p030")
    assert not dev.confirmatory_claim_applicable
    assert dev.evidence_status == "development-only"
    exploratory = recovery_applicability(reliability("S9R_FINAL_p020"), config_id="S9R_FINAL_p020")
    assert not exploratory.confirmatory_claim_applicable
    assert exploratory.evidence_status == "exploratory"


@pytest.mark.criteria("11.22", "11.25")
def test_competitor_families_ignore_baselines_controls_and_p020_rows():
    seeds = tuple(range(1500, 1530))
    methods = ("S9-Recovery-Main", "S9-Recovery-LQ-Greedy", "S9-Recovery-CPSAT",
               "S9-Recovery-Rolling")
    def frame(extra, configs):
        rows = []
        for config_id in configs:
            for method in (*methods, *extra):
                for seed in seeds:
                    rate = 0.4 + 0.01 * (seed % 7) + (0.2 if method == methods[0] else 0.0)
                    rows.append({"config_id": config_id, "method": method, "seed": seed,
                                 "recovery_rate": rate, "lost_games": 2,
                                 "runtime_s": 1.0 + 0.01 * (seed % 5) + (0.0 if method == methods[0] else 2.0)})
        return pd.DataFrame(rows)

    pairs = [(methods[0], m) for m in methods[1:]]
    base = frame((), ("S9R_FINAL_p030",))
    crowded = frame(("B1", "B2", "B3", "B4", "S9-Recovery-NER", "S9-Recovery-no_recovery"),
                    ("S9R_FINAL_p030", "S9R_FINAL_p020"))
    for kind in ("mechanism", "runtime"):
        a = build_competitor_family(base, kind=kind, config_id="S9R_FINAL_p030",
                                    ordered_pairs=pairs, planned_seeds=seeds)
        b = build_competitor_family(crowded, kind=kind, config_id="S9R_FINAL_p030",
                                    ordered_pairs=pairs, planned_seeds=seeds)
        pd.testing.assert_frame_equal(a.stats, b.stats)
        pd.testing.assert_frame_equal(a.holm_check, b.holm_check)
    # The baseline family is independent of the competitor rows, too.
    only_baselines = build_recovery_family(
        crowded[crowded["method"].isin(("S9-Recovery-Main", *RECOVERY_COMPARATORS))],
        config_id="S9R_FINAL_p030", planned_seeds=seeds,
    )
    with_competitors = build_recovery_family(
        crowded, config_id="S9R_FINAL_p030", planned_seeds=seeds,
    )
    pd.testing.assert_frame_equal(only_baselines.stats, with_competitors.stats)
