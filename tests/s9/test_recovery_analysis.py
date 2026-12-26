"""S9 recovery runner/reliability/summary/donor-audit tests (task 14).

All checks use fixed synthetic frames or fixed Simulator instances.  No
recovery experiment is executed and no protected recovery seed is accessed.
The tests cover:

* independent missing/failure/duplicate/timeout classification;
* D17 planned-denominator reliability, undefined reasons, and gate mappings;
* low-reliability candidate semantics while baseline summaries remain;
* full-cell versus available-row pooled recovery and distinct undefined
  reasons;
* the ``lost_games > 0`` recovery-rate identity domain;
* exactly four p=0.30 primary pairs, p=0.20 exploratory, and secondary
  mechanism comparisons;
* p=0.30 outcomes never entering candidate selection/gate columns;
* frozen-game effective replay, event-stream hashes, and donor reconciliation.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, strategies as st

from engine import Event, EventRecord
from evaluation import simulator as sim
from evaluation.s9.analyze_recovery import (
    D31_COMPARATOR,
    RECOVERY_COMPARATORS,
    RECOVERY_EXPLORATORY_CONFIG_ID,
    RECOVERY_GATE_BY_PLANNED,
    RECOVERY_TUNING_GATE_BY_PLANNED,
    recovery_gate_min_required,
    RECOVERY_PRIMARY_CONFIG_ID,
    RecoveryApplicability,
    analyze_recovery,
    assert_event_stream_consistency,
    assert_recovery_schema,
    build_lost_game_rows,
    build_matched_pair_outputs,
    build_per_seed_matched_pairs,
    build_recovery_reliability,
    build_recovery_reliability_detail,
    build_recovery_summary,
    classify_recovery_rows,
    method_failure_counts,
    reconcile_donor_audit,
    recovery_applicability,
    recovery_success_rule,
    recovery_undefined_reason,
    write_recovery_outputs,
)
from evaluation.s9.analyze_static import DuplicateRawKeyError
from evaluation.s9.config import RECOVERY_SEEDS
from evaluation.s9.recovery_audit import (
    audit_sim_run,
    effective_event,
    event_stream_sha256,
    recovery_identity_row,
    recovery_rate_identity,
    snapshot_frozen_games,
)
from evaluation.s9.runner import (
    SEARCH_STOP_REASON_COMPLETED,
    S9RunSpec,
    S9WorkerResult,
    build_s9_raw_row,
    candidate_gate_rows,
    create_run_context,
    write_recovery_outputs as write_runner_recovery_outputs,
)
from evaluation.s9.schemas import (
    S9_DONOR_AUDIT_COLUMNS,
    S9_DONOR_EVENT_COLUMNS,
    S9_DONOR_RECONCILIATION_COLUMNS,
    S9_DONOR_SUMMARY_COLUMNS,
    S9_RECOVERY_EVENT_STREAM_COLUMNS,
    S9_RECOVERY_LOST_GAME_COLUMNS,
    S9_RECOVERY_MATCHED_PAIR_COLUMNS,
    S9_RECOVERY_PAIR_SUMMARY_COLUMNS,
    S9_RECOVERY_RELIABILITY_COLUMNS,
    S9_RECOVERY_SUMMARY_COLUMNS,
)
from tests.s9.capture_v3_golden_fixtures import _fixed_instances

SMALL_SEEDS = tuple(range(1500, 1530))
MAIN = "S9-Recovery-Main"
BASELINES = ("B1", "B2", "B3", "B4")
METHODS = (MAIN, *BASELINES)


def _rows(
    rate_fn,
    lost_fn,
    *,
    methods=METHODS,
    seeds=SMALL_SEEDS,
    configs=(RECOVERY_PRIMARY_CONFIG_ID,),
    include_flags: bool = True,
):
    rows = []
    for config_id in configs:
        for method in methods:
            for seed in seeds:
                lost = int(lost_fn(config_id, method, seed))
                rate = rate_fn(config_id, method, seed)
                rate = float(rate) if rate is not None else np.nan
                defined = lost > 0 and np.isfinite(rate)
                row = {
                    "config_id": config_id,
                    "method": method,
                    "seed": int(seed),
                    "recovery_rate": rate,
                    "lost_games": lost,
                    "restored_games": rate * lost if defined else 0.0,
                    "post_cancel_formation_rate": rate if defined else np.nan,
                    "same_event_share": rate if defined else np.nan,
                    "recovery_later_mean_min": 1.0 + seed % 5,
                    "kickoff_left_min_mean": 2.0 + seed % 3,
                    "displaced_per_recovery_mean": 0.1,
                    "handler_wall_s_mean": 0.01,
                    "churn_total": 1 + seed % 4,
                    "reassignments_total": 1 + seed % 3,
                    "recruits_total": 1 + seed % 2,
                    "arrivals": 3 + seed % 5,
                    "donor_candidate_events": 1 if seed % 11 == 0 else 0,
                }
                if include_flags:
                    row["recovery_rate_undefined"] = not defined
                    for metric in (
                        "post_cancel_formation_rate",
                        "same_event_share",
                        "recovery_later_mean_min",
                        "kickoff_left_min_mean",
                        "displaced_per_recovery_mean",
                        "handler_wall_s_mean",
                        "churn_total",
                        "reassignments_total",
                        "recruits_total",
                        "arrivals",
                        "donor_candidate_events",
                    ):
                        row[f"{metric}_undefined"] = False
                rows.append(row)
    return pd.DataFrame(rows)


def _standard_frame(**kwargs):
    return _rows(
        lambda c, m, s: 0.80 if m == MAIN else 0.50,
        lambda c, m, s: 0 if s % 10 == 0 else 2,
        **kwargs,
    )


def _failure(config_id, method, seed, failure_type):
    return {
        "config_id": config_id,
        "method": method,
        "seed": int(seed),
        "failure_type": failure_type,
        "description": "fixture",
    }


def _record(event, *, added=(), removed=(), affected_game=None):
    return EventRecord(
        event=event,
        accepted=True,
        reason=None,
        added=frozenset(added),
        removed=frozenset(removed),
        affected_game=affected_game,
        n_before=None,
        n_after=None,
        n_end=None,
        churn=0,
        reassignments=0,
        recovered_at_s=None,
        per_game=(),
        recruits=0,
        wall_s=0.0,
        donor_candidate=False,
    )


# ---------------------------------------------------------------------------
# Independent missing/failure/duplicate/timeout classification
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.5", "11.7", "13.7")
def test_recovery_undefined_reason_domains():
    assert recovery_undefined_reason(None) == "missing_replication"
    assert recovery_undefined_reason({"lost_games": 0, "recovery_rate": 0.5}) == (
        "zero_lost_games"
    )
    assert recovery_undefined_reason({"lost_games": 2, "recovery_rate": np.nan}) == (
        "missing_recovery_rate"
    )
    assert recovery_undefined_reason(
        {
            "lost_games": 2,
            "recovery_rate": 0.5,
            "recovery_rate_undefined": True,
        }
    ) == "recovery_rate_undefined_flag"
    assert recovery_undefined_reason(
        {"lost_games": 2, "recovery_rate": 0.5}
    ) == "defined"


@pytest.mark.criteria("11.5", "13.7")
def test_missing_failure_timeout_classification_is_method_only():
    seeds = tuple(range(1500, 1510))
    frame = _rows(
        lambda c, m, s: 0.5,
        lambda c, m, s: 2,
        methods=(MAIN, "B1"),
        seeds=seeds,
    )
    # Remove main seed 1501 (timeout), 1502 (error), 1503 (no failure row).
    frame = frame[
        ~(
            (frame["method"] == MAIN)
            & (frame["seed"].isin((1501, 1502, 1503)))
        )
    ].reset_index(drop=True)
    failures = pd.DataFrame(
        [
            _failure(RECOVERY_PRIMARY_CONFIG_ID, MAIN, 1501, "timeout"),
            _failure(RECOVERY_PRIMARY_CONFIG_ID, MAIN, 1502, "error"),
            # B1's failure must not change main's classification.
            _failure(RECOVERY_PRIMARY_CONFIG_ID, "B1", 1504, "timeout"),
        ]
    )
    detail = classify_recovery_rows(
        frame,
        planned_seeds=seeds,
        methods=(MAIN, "B1"),
        failures=failures,
    )
    main = detail[detail["method"] == MAIN].set_index("seed")
    assert main.loc[1501, "classification"] == "timeout"
    assert main.loc[1502, "classification"] == "failure"
    assert main.loc[1503, "classification"] == "missing_replication"
    assert bool(main.loc[1501, "is_timeout"]) is True
    assert bool(main.loc[1502, "is_failure"]) is True
    assert int(main["n_raw"].iloc[0]) == 7
    assert int(main["n_missing"].iloc[0]) == 3
    assert int(main["n_defined"].iloc[0]) == 7

    counts = method_failure_counts(
        failures, RECOVERY_PRIMARY_CONFIG_ID, MAIN
    )
    assert counts["n_timeouts"] == 1
    assert counts["n_failures"] == 1
    b1_counts = method_failure_counts(
        failures, RECOVERY_PRIMARY_CONFIG_ID, "B1"
    )
    assert b1_counts["n_timeouts"] == 1
    assert b1_counts["n_failures"] == 0


@pytest.mark.criteria("11.5", "13.7")
def test_duplicate_raw_keys_are_rejected_before_reliability():
    frame = _standard_frame(seeds=tuple(range(1500, 1530)))
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(DuplicateRawKeyError, match="duplicate"):
        classify_recovery_rows(duplicated, planned_seeds=SMALL_SEEDS)
    with pytest.raises(DuplicateRawKeyError, match="duplicate"):
        build_recovery_reliability(duplicated, planned_seeds=SMALL_SEEDS)


# ---------------------------------------------------------------------------
# D17 reliability, undefined reasons, low-denominator semantics
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.5", "11.7")
def test_d17_planned_denominator_and_gate_mapping():
    assert RECOVERY_GATE_BY_PLANNED == {30: 25, 100: 84, 200: 168}
    # 30-seed cell: 24 defined fails, 25 passes.
    for n_defined, expected in ((24, False), (25, True)):
        frame = _rows(
            lambda c, m, s: 0.5,
            lambda c, m, s: 2 if s < 1500 + n_defined else 0,
            methods=(MAIN,),
            seeds=SMALL_SEEDS,
        )
        reliability = build_recovery_reliability(
            frame, planned_seeds=SMALL_SEEDS, methods=(MAIN,)
        )
        row = reliability.iloc[0]
        assert row["n_planned"] == 30
        assert row["n_raw"] == 30
        assert row["n_missing"] == 0
        assert row["n_defined"] == n_defined
        assert row["min_required"] == 25
        assert row["gate_rule"] == "30:25"
        assert bool(row["gate_passed"]) is expected
        assert tuple(reliability.columns) == S9_RECOVERY_RELIABILITY_COLUMNS

    with pytest.raises(Exception, match="unsupported planned"):
        build_recovery_reliability(
            _standard_frame(seeds=tuple(range(1500, 1510))),
            planned_seeds=tuple(range(1500, 1510)),
        )


@pytest.mark.criteria("11.5", "11.7")
def test_size_10_gate_is_allowed_only_for_tuning_config():
    tune_seeds = tuple(range(1300, 1310))
    assert RECOVERY_GATE_BY_PLANNED == {30: 25, 100: 84, 200: 168}
    assert RECOVERY_TUNING_GATE_BY_PLANNED == {10: 9}
    for size, expected in ((30, 25), (100, 84), (200, 168)):
        assert recovery_gate_min_required("S9R_TUNE_p030", size) == expected
        assert recovery_gate_min_required("S9R_p030", size) == expected
    assert recovery_gate_min_required("S9R_TUNE_p030", 10) == 9
    frame = _rows(
        lambda c, m, s: 0.5,
        lambda c, m, s: 2,
        methods=(MAIN,),
        seeds=tune_seeds,
        configs=("S9R_TUNE_p030",),
    )
    row = build_recovery_reliability(
        frame, planned_seeds=tune_seeds, methods=(MAIN,)
    ).iloc[0]
    assert row["n_planned"] == 10 and row["min_required"] == 9
    assert row["gate_rule"] == "10:9" and bool(row["gate_passed"]) is True
    for config_id in ("S9R_p030", "S9R_p020", "S9R_COMP_p030"):
        with pytest.raises(Exception, match="unsupported planned"):
            recovery_gate_min_required(config_id, 10)
        other = _rows(
            lambda c, m, s: 0.5,
            lambda c, m, s: 2,
            methods=(MAIN,),
            seeds=tune_seeds,
            configs=(config_id,),
        )
        with pytest.raises(Exception, match="unsupported planned"):
            build_recovery_reliability(
                other, planned_seeds=tune_seeds, methods=(MAIN,)
            )
    with pytest.raises(Exception, match="unsupported planned"):
        recovery_gate_min_required("S9R_TUNE_p030", 11)


@pytest.mark.criteria("11.5", "11.11", "11.15")
def test_low_reliability_makes_candidate_inapplicable_but_baselines_remain():
    seeds = RECOVERY_SEEDS
    frame = _rows(
        lambda c, m, s: 0.8 if m == MAIN else 0.5,
        lambda c, m, s: (
            0 if (m == MAIN and s % 5 == 0) else (0 if s % 10 == 0 else 2)
        ),
        methods=METHODS,
        seeds=seeds,
    )
    reliability = build_recovery_reliability(
        frame, planned_seeds=seeds, methods=METHODS
    )
    main_row = reliability[reliability["method"] == MAIN].iloc[0]
    baseline = reliability[reliability["method"] == "B1"].iloc[0]
    assert main_row["n_defined"] == 160
    assert bool(main_row["gate_passed"]) is False
    assert main_row["evidence_status"] == "exploratory"
    assert baseline["n_defined"] == 180
    assert bool(baseline["gate_passed"]) is True

    applicability = recovery_applicability(
        reliability, config_id=RECOVERY_PRIMARY_CONFIG_ID
    )
    assert isinstance(applicability, RecoveryApplicability)
    assert applicability.candidate_recovery_applicable is False
    assert applicability.confirmatory_claim_applicable is False
    assert applicability.baseline_summaries_available is True
    assert applicability.reason == "low_main_reliability"

    summary = build_recovery_summary(
        frame, planned_seeds=seeds, methods=METHODS, reliability=reliability
    )
    # Baseline summaries remain present and computable.
    assert set(summary["method"]) == set(METHODS)
    b1 = summary[summary["method"] == "B1"].iloc[0]
    assert b1["n_defined"] == 180
    assert np.isfinite(b1["mean_per_seed_recovery"])
    assert b1["pooled_recovery"] == pytest.approx(0.5)

    exploratory = recovery_applicability(
        reliability, config_id=RECOVERY_EXPLORATORY_CONFIG_ID
    )
    assert exploratory.confirmatory_claim_applicable is False
    assert exploratory.evidence_status == "exploratory"


@pytest.mark.criteria("11.5")
def test_reliability_detail_carries_undefined_reasons_and_failures():
    seeds = SMALL_SEEDS
    frame = _rows(
        lambda c, m, s: 0.5,
        lambda c, m, s: 0 if s % 3 == 0 else 2,
        methods=(MAIN,),
        seeds=seeds,
    )
    frame = frame[frame["seed"] != 1501].reset_index(drop=True)
    failures = pd.DataFrame(
        [_failure(RECOVERY_PRIMARY_CONFIG_ID, MAIN, 1501, "timeout")]
    )
    detail = build_recovery_reliability_detail(
        frame,
        planned_seeds=seeds,
        methods=(MAIN,),
        failures=failures,
    )
    reasons = set(detail["undefined_reason"])
    assert "zero_lost_games" in reasons
    assert "timeout" in reasons
    row = detail[detail["seed"] == 1501].iloc[0]
    assert row["classification"] == "timeout"
    assert bool(row["is_timeout"]) is True


# ---------------------------------------------------------------------------
# Summary, pooled reasons, and identity domain
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.7", "11.8", "11.9")
def test_summary_separates_full_and_available_row_pooled_reasons():
    seeds = SMALL_SEEDS
    # Incomplete cell with positive lost games.
    frame = _rows(
        lambda c, m, s: 0.5,
        lambda c, m, s: 2,
        methods=(MAIN,),
        seeds=seeds,
    )
    incomplete = frame[frame["seed"] != 1500]
    summary = build_recovery_summary(
        incomplete, planned_seeds=seeds, methods=(MAIN,), source_csv="raw.csv"
    )
    row = summary.iloc[0]
    assert bool(row["full_cell_complete"]) is False
    assert row["n_raw"] == 29
    assert row["n_missing"] == 1
    assert row["pooled_undefined_reason"] == "incomplete_replications"
    assert pd.isna(row["pooled_recovery"])
    assert row["pooled_recovery_available_rows"] == pytest.approx(0.5)
    assert row["available_rows_pooled_undefined_reason"] == ""

    # Complete cell, zero total lost games.
    zero_loss = _rows(
        lambda c, m, s: 0.0,
        lambda c, m, s: 0,
        methods=(MAIN,),
        seeds=seeds,
    )
    zero_summary = build_recovery_summary(
        zero_loss, planned_seeds=seeds, methods=(MAIN,)
    ).iloc[0]
    assert bool(zero_summary["full_cell_complete"]) is True
    assert zero_summary["pooled_undefined_reason"] == "total_lost_games_zero"
    assert zero_summary["available_rows_pooled_undefined_reason"] == (
        "total_lost_games_zero"
    )
    assert pd.isna(zero_summary["pooled_recovery"])
    assert pd.isna(zero_summary["pooled_recovery_available_rows"])

    # Incomplete and zero total lost: distinct reasons on the two values.
    both = build_recovery_summary(
        zero_loss[zero_loss["seed"] != 1500],
        planned_seeds=seeds,
        methods=(MAIN,),
    ).iloc[0]
    assert both["pooled_undefined_reason"] == "incomplete_replications"
    assert both["available_rows_pooled_undefined_reason"] == (
        "total_lost_games_zero"
    )

    assert tuple(summary.columns) == S9_RECOVERY_SUMMARY_COLUMNS
    for column in (
        "post_cancel_formation_rate_mean",
        "same_event_share_mean",
        "recovery_later_mean_min_mean",
        "kickoff_left_min_mean_mean",
        "displaced_per_recovery_mean_mean",
        "handler_wall_s_mean_mean",
        "churn_total_mean",
        "reassignments_total_mean",
        "recruits_total_mean",
        "arrivals_mean",
    ):
        assert column in summary.columns


@pytest.mark.criteria("11.9")
def test_recovery_identity_only_where_lost_games_positive():
    frame = _rows(
        lambda c, m, s: 0.5,
        lambda c, m, s: 0 if s % 2 == 0 else 2,
        methods=(MAIN,),
        seeds=SMALL_SEEDS,
    )
    lost_rows = build_lost_game_rows(
        frame, planned_seeds=SMALL_SEEDS, methods=(MAIN,)
    )
    assert tuple(lost_rows.columns) == S9_RECOVERY_LOST_GAME_COLUMNS
    for row in lost_rows.to_dict(orient="records"):
        if int(row["lost_games"]) == 0:
            assert row["identity_applicable"] is False
            assert row["identity_passed"] == "not_applicable"
            assert row["recovery_rate_undefined_reason"] == "zero_lost_games"
        else:
            assert row["identity_applicable"] is True
            assert row["identity_passed"] is True
            assert row["recovery_rate_undefined_reason"] == ""
    assert recovery_rate_identity(0, 0, 0.0) == (False, None)
    assert recovery_rate_identity(2, 1, 0.5) == (True, True)
    assert recovery_rate_identity(2, 1, 0.4) == (True, False)


# ---------------------------------------------------------------------------
# Family membership, matched pairs, and selection/gate isolation
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.14", "11.15")
def test_exactly_four_primary_pairs_and_exploratory_p020():
    frame = _rows(
        lambda c, m, s: (
            (0.95 if m == MAIN else 0.10)
            if c == RECOVERY_EXPLORATORY_CONFIG_ID
            else (0.50 if m == MAIN else 0.50)
        ),
        lambda c, m, s: 0 if s % 10 == 0 else 2,
        methods=METHODS,
        seeds=RECOVERY_SEEDS,
        configs=(RECOVERY_PRIMARY_CONFIG_ID, RECOVERY_EXPLORATORY_CONFIG_ID),
    )
    result = analyze_recovery(frame, include_secondary=False)
    assert len(result.primary) == 4
    assert set(result.primary["config_id"]) == {RECOVERY_PRIMARY_CONFIG_ID}
    assert set(result.primary["family_id"]) == {"S9_RECOVERY_PRIMARY"}
    assert set(result.primary["method_pair"]) == {
        f"{MAIN} vs {comparator}" for comparator in RECOVERY_COMPARATORS
    }
    # p=0.30 is all-zero: no primary claim.
    assert set(result.primary["status"]) == {"no difference"}
    assert recovery_success_rule(result.primary) is False

    # The large p=0.20 effect is exploratory only and cannot satisfy R11.15.
    assert len(result.exploratory) == 4
    assert set(result.exploratory["config_id"]) == {
        RECOVERY_EXPLORATORY_CONFIG_ID
    }
    assert set(result.exploratory["family_id"]) == {
        "S9_RECOVERY_EXPLORATORY"
    }
    assert all(result.exploratory["mean_diff"] > 0)
    assert recovery_success_rule(result.exploratory) is False


@pytest.mark.criteria("11.14")
def test_per_seed_matched_pairs_and_pair_summary_orientation():
    frame = _rows(
        lambda c, m, s: 0.8 if m == MAIN else 0.5,
        lambda c, m, s: 0 if s % 10 == 0 else 2,
        methods=(MAIN, "B1"),
        seeds=SMALL_SEEDS,
    )
    pairs = build_per_seed_matched_pairs(
        frame,
        config_id=RECOVERY_PRIMARY_CONFIG_ID,
        comparators=("B1",),
    )
    assert tuple(pairs.columns) == S9_RECOVERY_MATCHED_PAIR_COLUMNS
    assert len(pairs) == 27  # 30 seeds minus three zero-loss seeds
    assert set(pairs["method_a"]) == {MAIN}
    assert set(pairs["method_b"]) == {"B1"}
    assert np.allclose(pairs["difference"], 0.3)
    assert np.allclose(pairs["rounded_difference"], 0.3)

    both, summary = build_matched_pair_outputs(
        _standard_frame(
            methods=(MAIN, "B1"),
            configs=(RECOVERY_PRIMARY_CONFIG_ID, RECOVERY_EXPLORATORY_CONFIG_ID),
        )
    )
    assert tuple(summary.columns) == S9_RECOVERY_PAIR_SUMMARY_COLUMNS
    assert set(summary["config_id"]) == {
        RECOVERY_PRIMARY_CONFIG_ID,
        RECOVERY_EXPLORATORY_CONFIG_ID,
    }
    assert set(summary["family_id"]) == {
        "S9_RECOVERY_PRIMARY",
        "S9_RECOVERY_EXPLORATORY",
    }
    assert set(both["family_id"]) == {
        "S9_RECOVERY_PRIMARY",
        "S9_RECOVERY_EXPLORATORY",
    }


@pytest.mark.criteria("11.14", "11.15")
def test_p030_outcomes_never_enter_selection_or_gate_columns():
    frame = _rows(
        lambda c, m, s: 0.9 if m == MAIN else 0.1,
        lambda c, m, s: 2,
        methods=METHODS,
        seeds=SMALL_SEEDS,
    )
    gate_rows = candidate_gate_rows(
        frame,
        frame,
        run_id="test-run",
        method=MAIN,
        config_ids=("S9D_CAND_500x10", "S9D_CAND_250x25"),
        expected_seeds=tuple(range(1300, 1330)),
        diagnostic_complete=True,
        all_zero_source_effect=False,
        all_zero_source_effect_status="measured",
        test_gate_passed=True,
    )
    # Recovery p=0.30 rows do not match the development candidate configs, so
    # they cannot satisfy or populate the candidate gate.
    assert len(gate_rows) == 2
    for row in gate_rows:
        assert row["n_seeds"] == 0
        assert row["gate_passed"] is False
        assert "recovery" not in str(row["failure_reason"]).lower()

    reliability = build_recovery_reliability(
        frame, planned_seeds=SMALL_SEEDS, methods=METHODS
    )
    assert "selection_path" not in reliability.columns
    assert "confirmatory_allowed" not in reliability.columns
    assert "gate_passed" in reliability.columns  # D17, not candidate selection


# ---------------------------------------------------------------------------
# Event-stream hashes and frozen-game replay
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.2", "11.13")
def test_one_event_stream_hash_per_seed_across_methods():
    spec = _fixed_instances()[0]
    inst = spec.build()
    stream = sim.sample_event_stream(inst, spec.sim_params, spec.seed)
    expected = event_stream_sha256(stream.events)
    hashes = pd.DataFrame(
        [
            {
                "config_id": RECOVERY_PRIMARY_CONFIG_ID,
                "seed": spec.seed,
                "method": method,
                "event_stream_sha256": expected,
            }
            for method in METHODS
        ]
    )
    verified = assert_event_stream_consistency(hashes)
    assert tuple(verified.columns) == S9_RECOVERY_EVENT_STREAM_COLUMNS
    assert bool(verified["matches_seed_reference"].all())

    tampered = hashes.copy()
    tampered.loc[tampered["method"] == "B1", "event_stream_sha256"] = "0" * 64
    with pytest.raises(Exception, match="event-stream hash mismatch"):
        assert_event_stream_consistency(tampered)


@pytest.mark.criteria("11.13")
def test_frozen_game_pairs_are_excluded_and_replay_reconciles():
    spec = _fixed_instances()[0]
    inst = spec.build()
    snapshot = snapshot_frozen_games(inst)
    ordered = sorted(
        snapshot.kickoff_s, key=lambda gid: (snapshot.kickoff_s[gid], gid)
    )
    frozen_gid, open_gid = ordered[0], ordered[-1]
    event = Event(
        time_s=snapshot.kickoff_s[frozen_gid],
        kind="cancel",
        entity_id="p4",
    )
    record = _record(
        event,
        added={("p1", frozen_gid), ("p2", open_gid)},
        removed={("p3", frozen_gid), ("p4", open_gid)},
        affected_game=open_gid,
    )
    effective = effective_event(record, 0, snapshot)
    assert effective.effective_added == frozenset({("p2", open_gid)})
    assert effective.effective_removed == frozenset({("p4", open_gid)})
    assert effective.frozen_added_ignored == 1
    assert effective.frozen_removed_ignored == 1

    run = SimpleNamespace(
        event_log=(record,),
        final_assignment=frozenset({("p2", open_gid)}),
    )
    audit = audit_sim_run(inst, run)
    assert audit.time_zero_raw == frozenset({("p4", open_gid)})
    assert audit.replay_final_equal is True
    assert audit.reverse_consistent is True
    assert audit.event_replay_mismatch is False

    identity = recovery_identity_row(
        audit,
        config_id=RECOVERY_PRIMARY_CONFIG_ID,
        method=MAIN,
        seed=1500,
        lost_games=2,
        restored_games=1,
        recovery_rate=0.5,
        direct_time_zero_raw=audit.time_zero_raw,
    )
    assert identity["identity_applicable"] is True
    assert identity["identity_passed"] is True
    assert identity["check_passed"] is True

    mismatch = audit_sim_run(
        inst,
        SimpleNamespace(event_log=(record,), final_assignment=frozenset()),
    )
    assert mismatch.event_replay_mismatch is True
    assert mismatch.replay_final_equal is False


# ---------------------------------------------------------------------------
# Donor reconciliation and D31/rare-backup diagnostics
# ---------------------------------------------------------------------------
def _donor_frames(*, repeat: bool = False, viable: bool = True):
    events = pd.DataFrame(
        [
            {
                "config_id": RECOVERY_PRIMARY_CONFIG_ID,
                "method": MAIN,
                "seed": 1500,
                "event_index": 0,
                "event_time_s": 10,
                "event_kind": "cancel",
                "target_game": "g1",
                "frozen_added_ignored": 0,
                "frozen_removed_ignored": 0,
                "donor_games_used": 2,
                "displaced_players": 2,
                "donor_viability_failures": 0 if viable else 1,
                "replay_consistent": True,
            },
            {
                "config_id": RECOVERY_PRIMARY_CONFIG_ID,
                "method": MAIN,
                "seed": 1500,
                "event_index": 1,
                "event_time_s": 20,
                "event_kind": "arrive_player",
                "target_game": "g1",
                "frozen_added_ignored": 0,
                "frozen_removed_ignored": 0,
                "donor_games_used": 0,
                "displaced_players": 0,
                "donor_viability_failures": 0,
                "replay_consistent": True,
            },
        ],
        columns=list(S9_DONOR_EVENT_COLUMNS),
    )
    detail_rows = [
        {
            "config_id": RECOVERY_PRIMARY_CONFIG_ID,
            "method": MAIN,
            "seed": 1500,
            "event_index": 0,
            "event_time_s": 10,
            "event_kind": "cancel",
            "target_game": "g1",
            "donor_game": "g2",
            "donor_player": "p1",
            "donor_n_before": 6,
            "donor_n_after": 5 if viable else 4,
            "donor_lower": 5,
            "donor_kickoff_s": 100,
            "donor_viable": viable,
            "displaced_player_count": 1,
            "replay_consistent": True,
        },
        {
            "config_id": RECOVERY_PRIMARY_CONFIG_ID,
            "method": MAIN,
            "seed": 1500,
            "event_index": 0,
            "event_time_s": 10,
            "event_kind": "cancel",
            "target_game": "g1",
            "donor_game": "g3",
            "donor_player": "p2",
            "donor_n_before": 7,
            "donor_n_after": 6,
            "donor_lower": 5,
            "donor_kickoff_s": 110,
            "donor_viable": True,
            "displaced_player_count": 1,
            "replay_consistent": True,
        },
    ]
    if repeat:
        detail_rows.append(dict(detail_rows[0]))
    audit = pd.DataFrame(detail_rows, columns=list(S9_DONOR_AUDIT_COLUMNS))
    return events, audit


@pytest.mark.criteria("11.10", "11.13")
def test_donor_reconciliation_uses_distinct_event_game_and_player_counts():
    events, audit = _donor_frames(repeat=True)
    reconciliation = reconcile_donor_audit(
        events, audit, source_csv="raw.csv"
    )
    assert reconciliation.ok is True
    assert len(reconciliation.event_game) == 2
    assert len(reconciliation.event_player) == 2
    row = reconciliation.checks.iloc[0]
    assert row["expected_donor_games"] == 2
    assert row["expected_displaced_players"] == 2
    assert bool(row["check_passed"]) is True
    summary = reconciliation.summary.iloc[0]
    assert summary["donor_games_used"] == 2
    assert summary["displaced_players"] == 2
    assert summary["rare_backup_events"] == 1
    assert summary["d31_comparator"] == D31_COMPARATOR == "B3-repair"
    assert tuple(reconciliation.summary.columns) == S9_DONOR_SUMMARY_COLUMNS
    assert tuple(reconciliation.checks.columns) == (
        S9_DONOR_RECONCILIATION_COLUMNS
    )


@pytest.mark.criteria("11.10", "13.6")
def test_donor_viability_failure_is_a_constraint_reconciliation_issue():
    events, audit = _donor_frames(viable=False)
    reconciliation = reconcile_donor_audit(events, audit)
    assert reconciliation.ok is False
    assert any("below L_j" in issue for issue in reconciliation.issues)
    summary = reconciliation.summary.iloc[0]
    assert summary["donor_viability_failures"] == 1
    with pytest.raises(Exception, match="below L_j"):
        reconciliation.raise_for_issues()


# ---------------------------------------------------------------------------
# Output schemas and sibling Manifests
# ---------------------------------------------------------------------------
@pytest.mark.criteria("10.1", "10.4", "13.9")
def test_recovery_outputs_have_schemas_and_sibling_manifests(tmp_path):
    frame = _standard_frame()
    reliability = build_recovery_reliability(
        frame, planned_seeds=SMALL_SEEDS, methods=METHODS
    )
    summary = build_recovery_summary(
        frame,
        planned_seeds=SMALL_SEEDS,
        methods=METHODS,
        reliability=reliability,
        source_csv="raw.csv",
    )
    assert_recovery_schema(
        reliability, S9_RECOVERY_RELIABILITY_COLUMNS, label="reliability"
    )
    assert_recovery_schema(summary, S9_RECOVERY_SUMMARY_COLUMNS, label="summary")

    paths = write_recovery_outputs(
        frame,
        tmp_path,
        planned_seeds=SMALL_SEEDS,
        methods=METHODS,
        source_csv="raw.csv",
        sources=["raw.csv"],
    )
    assert set(paths) == {
        "reliability",
        "summary",
        "lost_games",
        "matched_pairs",
        "pair_summary",
    }
    for path in paths.values():
        assert path.is_file()
        assert path.with_suffix(".manifest.json").is_file()
    assert tuple(pd.read_csv(paths["reliability"]).columns) == (
        S9_RECOVERY_RELIABILITY_COLUMNS
    )
    assert tuple(pd.read_csv(paths["summary"]).columns) == (
        S9_RECOVERY_SUMMARY_COLUMNS
    )


@pytest.mark.criteria("10.1", "10.4", "13.9")
def test_runner_recovery_outputs_are_complete_with_manifests(tmp_path):
    seeds = SMALL_SEEDS
    methods = METHODS
    rows = []
    for method in methods:
        for seed in seeds:
            lost = 0 if seed % 10 == 0 else 2
            rate = 0.8 if method == MAIN else 0.5
            rows.append(
                {
                    "config_id": RECOVERY_PRIMARY_CONFIG_ID,
                    "method": method,
                    "seed": seed,
                    "lost_games": lost,
                    "restored_games": rate * lost,
                    "recovery_rate": rate if lost else np.nan,
                    "recovery_rate_undefined": not bool(lost),
                    "post_cancel_formation_rate": rate,
                    "same_event_share": rate,
                    "recovery_later_mean_min": 1.0,
                    "kickoff_left_min_mean": 2.0,
                    "displaced_per_recovery_mean": 0.1,
                    "handler_wall_s_mean": 0.01,
                    "churn_total": 1,
                    "reassignments_total": 1,
                    "recruits_total": 1,
                    "arrivals": 2,
                    "donor_candidate_events": 0,
                }
            )
    spec = S9RunSpec(
        run_id="recovery-output-test",
        run_type="recovery",
        config_ids=(RECOVERY_PRIMARY_CONFIG_ID,),
        method_ids=methods,
        seed_role="recovery",
        seeds=seeds,
        experiment="S9R",
    )
    context = create_run_context(
        spec,
        role="recovery",
        output_root=tmp_path,
        development_root=tmp_path,
        confirmatory_root=tmp_path,
    )
    written = write_runner_recovery_outputs(
        context, rows, source_csv="recovery/s9r_recovery_raw.csv"
    )
    names = {path.name for path in written}
    assert names == {
        "s9r_recovery_reliability.csv",
        "s9r_recovery_summary.csv",
        "s9r_recovery_lost_games.csv",
        "s9r_recovery_matched_pairs.csv",
        "s9r_recovery_pair_summary.csv",
        "s9r_recovery_donor_events.csv",
        "s9r_recovery_donor_audit.csv",
        "s9r_recovery_donor_summary.csv",
        "s9r_recovery_donor_reconciliation.csv",
        "s9r_recovery_identity_checks.csv",
        "s9r_recovery_event_streams.csv",
        "s9r_recovery_solver_events.csv",
    }
    for path in written:
        assert path.is_file()
        assert path.with_suffix(".manifest.json").is_file()
    reliability = pd.read_csv(
        context.run_dir / "recovery" / "s9r_recovery_reliability.csv"
    )
    assert tuple(reliability.columns) == S9_RECOVERY_RELIABILITY_COLUMNS
    assert set(reliability["method"]) == set(methods)
    assert (reliability["n_planned"] == 30).all()


@pytest.mark.criteria("11.13")
def test_published_recovery_raw_row_requires_replay_false():
    worker = S9WorkerResult(
        metrics={},
        info={
            "search_stop_reason": SEARCH_STOP_REASON_COMPLETED,
            "event_replay_mismatch": True,
        },
        violations={
            "ineligible": 0,
            "over_capacity": 0,
            "overlap": 0,
            "duplicate": 0,
        },
        raw=(),
    )
    with pytest.raises(AssertionError, match="event_replay_mismatch=false"):
        build_s9_raw_row(
            worker,
            experiment="S9R",
            config_id=RECOVERY_PRIMARY_CONFIG_ID,
            method=MAIN,
            seed=1500,
            run_id="test-run",
            method_role="candidate",
            family_id="S9_RECOVERY_PRIMARY",
            method_version="s9-v1",
            method_code_sha256="0" * 64,
            resolved_method_id="S9-V4-LS",
            dynamic_rule="Proposed",
        )


# ---------------------------------------------------------------------------
# Property: reliability counts and identity domain
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.5", "11.9")
@given(
    lost_flags=st.lists(st.booleans(), min_size=30, max_size=30),
    rate_present=st.lists(st.booleans(), min_size=30, max_size=30),
)
def test_reliability_counts_and_identity_domain_property(
    lost_flags, rate_present
):
    """Property: defined counts/identity follow lost_games > 0 exactly."""

    rows = []
    for index, (has_loss, has_rate) in enumerate(
        zip(lost_flags, rate_present)
    ):
        lost = 2 if has_loss else 0
        rate = 0.5 if has_rate else np.nan
        rows.append(
            {
                "config_id": RECOVERY_PRIMARY_CONFIG_ID,
                "method": MAIN,
                "seed": 1500 + index,
                "lost_games": lost,
                "restored_games": (0.5 * lost if has_loss and has_rate else 0),
                "recovery_rate": rate,
            }
        )
    frame = pd.DataFrame(rows)
    reliability = build_recovery_reliability(
        frame, planned_seeds=SMALL_SEEDS, methods=(MAIN,)
    )
    row = reliability.iloc[0]
    expected_defined = sum(
        1 for has_loss, has_rate in zip(lost_flags, rate_present)
        if has_loss and has_rate
    )
    assert row["n_planned"] == 30
    assert row["n_raw"] == 30
    assert row["n_missing"] == 0
    assert row["n_defined"] == expected_defined
    assert bool(row["gate_passed"]) is (expected_defined >= 25)

    lost_rows = build_lost_game_rows(
        frame, planned_seeds=SMALL_SEEDS, methods=(MAIN,)
    )
    for record in lost_rows.to_dict(orient="records"):
        applicable = record["lost_games"] > 0
        assert record["identity_applicable"] is applicable
        if applicable and np.isfinite(record["recovery_rate"]):
            assert record["identity_passed"] is True
        elif applicable:
            assert record["identity_passed"] is False
        else:
            assert record["identity_passed"] == "not_applicable"# ---------------------------------------------------------------------------
# Task 18: addendum-bound mechanism/runtime families, solver-event validation
# ---------------------------------------------------------------------------
from evaluation.s9.analyze_recovery import (  # noqa: E402
    COMPETITOR_FAMILY_IDS,
    SolverTraceError,
    build_competitor_family,
    competitor_pairs_from_addendum,
    is_solver_competitor_method,
    validate_solver_events,
    write_competitor_family_outputs,
)
from evaluation.s9.analyze_static import FamilyDefinitionError  # noqa: E402
from evaluation.s9.schemas import (  # noqa: E402
    S9_RECOVERY_MECHANISM_HOLM_CHECK_COLUMNS,
    S9_RECOVERY_MECHANISM_STATISTICS_COLUMNS,
    S9_RECOVERY_RUNTIME_HOLM_CHECK_COLUMNS,
    S9_RECOVERY_RUNTIME_STATISTICS_COLUMNS,
)

FINAL = "S9R_FINAL_p030"
COMPETITORS = ("S9-Recovery-LQ-Greedy", "S9-Recovery-CPSAT", "S9-Recovery-Rolling")
PAIRS = tuple((MAIN, name) for name in COMPETITORS)


def _competitor_frame(
    *,
    config_id=FINAL,
    extra_methods=(),
    runtime_blank=(),
    drop=(),
    main_gain=0.2,
):
    """Synthetic raw frame: main beats every competitor and is faster."""

    def rate(_c, method, seed):
        base = 0.4 + 0.01 * (seed % 7)
        return base + (main_gain if method == MAIN else 0.0)

    methods = (MAIN, *COMPETITORS, *BASELINES, *extra_methods)
    frame = pd.DataFrame(
        _rows(
            rate,
            lambda *_: 2,
            methods=methods,
            configs=(config_id,),
        )
    )
    frame["runtime_s"] = [
        (0.5 if row.method == MAIN else 5.0) + 0.001 * (row.seed % 13)
        for row in frame.itertuples()
    ]
    for method, seed in runtime_blank:
        frame.loc[
            (frame["method"] == method) & (frame["seed"] == seed), "runtime_s"
        ] = np.nan
    for method, seed in drop:
        frame = frame[~((frame["method"] == method) & (frame["seed"] == seed))]
    return frame.reset_index(drop=True)


def _addendum():
    import json

    from evaluation.s9.amendment_guard import RECOVERY_ADDENDUM_PATH

    return json.loads(RECOVERY_ADDENDUM_PATH.read_text(encoding="utf-8"))


@pytest.mark.criteria("11.22", "11.25")
def test_pairs_come_from_the_addendum_in_order_and_dev_pairs_map_to_s9d():
    data = _addendum()
    assert competitor_pairs_from_addendum(data) == PAIRS
    dev = competitor_pairs_from_addendum(data, development=True)
    assert dev == tuple(
        ("S9D-Recovery-Main", name.replace("S9-", "S9D-")) for name in COMPETITORS
    )
    broken = _addendum()
    broken["families"]["S9_RECOVERY_RUNTIME"]["ordered_pairs"].reverse()
    with pytest.raises(FamilyDefinitionError):
        competitor_pairs_from_addendum(broken)


@pytest.mark.criteria("11.22", "11.25")
def test_mechanism_and_runtime_family_membership_and_independent_holm():
    # Baselines, controls-by-another-name, and an extra solver variant are in the
    # raw file; none may enter either family.
    frame = _competitor_frame(extra_methods=("S9-Recovery-NER", "S9-Recovery-GR"))
    for kind, columns, holm_columns in (
        (
            "mechanism",
            S9_RECOVERY_MECHANISM_STATISTICS_COLUMNS,
            S9_RECOVERY_MECHANISM_HOLM_CHECK_COLUMNS,
        ),
        (
            "runtime",
            S9_RECOVERY_RUNTIME_STATISTICS_COLUMNS,
            S9_RECOVERY_RUNTIME_HOLM_CHECK_COLUMNS,
        ),
    ):
        family = build_competitor_family(
            frame,
            kind=kind,
            config_id=FINAL,
            ordered_pairs=PAIRS,
            planned_seeds=SMALL_SEEDS,
        )
        assert family.family_id == COMPETITOR_FAMILY_IDS[kind]
        assert list(family.stats.columns) == list(columns)
        assert list(family.holm_check.columns) == list(holm_columns)
        assert list(family.stats["raw_method_pair"]) == [
            f"{a} vs {b}" for a, b in PAIRS
        ]
        assert set(family.stats["comparison_role"]) == {"mechanism_competitor"}
        assert set(family.stats["family_id"]) == {COMPETITOR_FAMILY_IDS[kind]}
        assert set(family.stats["config_id"]) == {FINAL}
        # One Holm family over exactly the registered pairs, audited manually.
        assert family.holm_check["check_passed"].all()
        assert family.holm_check["seed_set_check_passed"].all()
        assert (family.holm_check["abs_difference"].astype(float) <= 1e-15).all()
        assert len(family.stats) == len(PAIRS) == len(family.holm_check)


@pytest.mark.criteria("11.22")
def test_mechanism_pair_claims_follow_sign_holm_and_planned_denominator_gates():
    frame = _competitor_frame()
    family = build_competitor_family(
        frame, kind="mechanism", config_id=FINAL, ordered_pairs=PAIRS,
        planned_seeds=SMALL_SEEDS,
    )
    # With 30 planned seeds the 25-seed gate is the applicable gate here; the
    # synthetic main-minus-competitor difference is a constant positive gain.
    assert (family.stats["mean_diff"].astype(float) > 0).all()
    assert family.stats["gate_main"].all() and family.stats["gate_competitor"].all()
    assert family.stats["pair_claim_allowed"].all()
    assert family.family_wide_claim_allowed
    # Losing rows for one competitor drops its planned-denominator gate: only
    # that pair's claim is blocked, the pair stays visible, others unchanged.
    gate_loss = [("S9-Recovery-CPSAT", seed) for seed in SMALL_SEEDS[:10]]
    blocked = build_competitor_family(
        _competitor_frame(drop=gate_loss),
        kind="mechanism", config_id=FINAL, ordered_pairs=PAIRS,
        planned_seeds=SMALL_SEEDS,
    )
    by_pair = blocked.stats.set_index("raw_method_pair")
    cpsat = by_pair.loc[f"{MAIN} vs S9-Recovery-CPSAT"]
    assert bool(cpsat["gate_competitor"]) is False
    assert bool(cpsat["pair_claim_allowed"]) is False
    assert "gate_competitor_failed" in cpsat["undefined_reason"]
    assert bool(by_pair.loc[f"{MAIN} vs S9-Recovery-LQ-Greedy", "pair_claim_allowed"])
    assert len(blocked.stats) == 3
    assert not blocked.family_wide_claim_allowed
    assert not blocked.stats["family_wide_claim_allowed"].any()


@pytest.mark.criteria("11.22")
def test_a_competitor_that_wins_is_not_a_main_claim():
    frame = _competitor_frame(main_gain=-0.2)
    family = build_competitor_family(
        frame, kind="mechanism", config_id=FINAL, ordered_pairs=PAIRS,
        planned_seeds=SMALL_SEEDS,
    )
    assert (family.stats["mean_diff"].astype(float) < 0).all()
    assert not family.stats["pair_claim_allowed"].any()
    assert not family.family_wide_claim_allowed


@pytest.mark.criteria("11.25", "13.7")
def test_runtime_claim_requires_complete_defined_runtime_without_imputation():
    frame = _competitor_frame()
    ok = build_competitor_family(
        frame, kind="runtime", config_id=FINAL, ordered_pairs=PAIRS,
        planned_seeds=SMALL_SEEDS,
    )
    assert (ok.stats["mean_diff"].astype(float) < 0).all()
    assert ok.stats["runtime_claim_allowed"].all()
    assert ok.stats["raw_complete_main"].all() and ok.stats["runtime_defined_main"].all()
    assert (ok.stats["complete_200_main"] == ok.stats["raw_complete_main"]).all()
    # A blank runtime on one competitor row blocks only that pair; nothing is
    # imputed, the paired set shrinks by exactly that seed.
    blank = build_competitor_family(
        _competitor_frame(runtime_blank=[("S9-Recovery-Rolling", SMALL_SEEDS[3])]),
        kind="runtime", config_id=FINAL, ordered_pairs=PAIRS,
        planned_seeds=SMALL_SEEDS,
    )
    by_pair = blank.stats.set_index("raw_method_pair")
    rolling = by_pair.loc[f"{MAIN} vs S9-Recovery-Rolling"]
    assert bool(rolling["raw_complete_competitor"]) is True
    assert bool(rolling["runtime_defined_competitor"]) is False
    assert bool(rolling["runtime_claim_allowed"]) is False
    assert int(rolling["n"]) == len(SMALL_SEEDS) - 1
    assert "runtime_undefined_competitor" in rolling["undefined_reason"]
    assert bool(by_pair.loc[f"{MAIN} vs S9-Recovery-CPSAT", "runtime_claim_allowed"])
    # A missing raw row (failure or timeout) blocks that pair and is disclosed
    # through the failure counts, never imputed.
    failures = [
        {"config_id": FINAL, "method": "S9-Recovery-CPSAT", "seed": SMALL_SEEDS[0],
         "failure_type": "timeout"},
        {"config_id": FINAL, "method": "S9-Recovery-CPSAT", "seed": SMALL_SEEDS[1],
         "failure_type": "solver_failed"},
    ]
    missing = build_competitor_family(
        _competitor_frame(drop=[("S9-Recovery-CPSAT", SMALL_SEEDS[0]),
                                ("S9-Recovery-CPSAT", SMALL_SEEDS[1])]),
        kind="runtime", config_id=FINAL, ordered_pairs=PAIRS,
        planned_seeds=SMALL_SEEDS, failures=failures,
    )
    cpsat = missing.stats.set_index("raw_method_pair").loc[f"{MAIN} vs S9-Recovery-CPSAT"]
    assert bool(cpsat["raw_complete_competitor"]) is False
    assert int(cpsat["n_raw_competitor"]) == len(SMALL_SEEDS) - 2
    assert (int(cpsat["failures_competitor"]), int(cpsat["n_timeouts_competitor"])) == (2, 1)
    assert bool(cpsat["runtime_claim_allowed"]) is False


@pytest.mark.criteria("11.19", "11.22")
def test_families_use_the_active_config_id_and_refuse_p020_and_duplicates():
    # Development ids give the same tables but never allow a claim.
    dev_pairs = tuple((a.replace("S9-", "S9D-"), b.replace("S9-", "S9D-")) for a, b in PAIRS)
    dev_frame = _competitor_frame(config_id="S9R_COMP_p030")
    dev_frame["method"] = dev_frame["method"].str.replace("S9-", "S9D-", regex=False)
    dev = build_competitor_family(
        dev_frame, kind="mechanism", config_id="S9R_COMP_p030",
        ordered_pairs=dev_pairs, planned_seeds=SMALL_SEEDS,
    )
    assert set(dev.stats["config_id"]) == {"S9R_COMP_p030"}
    assert not dev.stats["pair_claim_allowed"].any()
    assert dev.stats["undefined_reason"].str.contains("development").all()
    for bad in ("S9R_FINAL_p020", "S9R_COMP_p020", "S9R_p020"):
        with pytest.raises(FamilyDefinitionError):
            build_competitor_family(
                _competitor_frame(config_id=bad), kind="mechanism", config_id=bad,
                ordered_pairs=PAIRS, planned_seeds=SMALL_SEEDS,
            )
    duplicated = pd.concat([_competitor_frame(), _competitor_frame().iloc[:1]])
    with pytest.raises(DuplicateRawKeyError):
        build_competitor_family(
            duplicated, kind="runtime", config_id=FINAL, ordered_pairs=PAIRS,
            planned_seeds=SMALL_SEEDS,
        )


@pytest.mark.criteria("11.19", "11.22")
def test_analyze_recovery_builds_both_competitor_families_on_final_ids(tmp_path):
    frame = _competitor_frame(config_id=FINAL)
    exploratory = _competitor_frame(config_id="S9R_FINAL_p020")
    raw = pd.concat([frame, exploratory], ignore_index=True)
    events = pd.DataFrame(
        [
            {"config_id": FINAL, "method": method, "seed": seed, "event_index": pd.NA,
             "solver_status": "", "reason": "no_solve_attempted"}
            for method in ("S9-Recovery-CPSAT", "S9-Recovery-Rolling")
            for seed in SMALL_SEEDS
        ]
    )
    result = analyze_recovery(
        raw,
        planned_seeds=SMALL_SEEDS,
        primary_config_id=FINAL,
        exploratory_config_id="S9R_FINAL_p020",
        competitor_pairs=PAIRS,
        solver_events=events,
    )
    assert set(result.primary["config_id"]) == {FINAL}
    assert set(result.exploratory["config_id"]) == {"S9R_FINAL_p020"}
    assert set(result.primary["family_id"]) == {"S9_RECOVERY_PRIMARY"}
    assert set(result.exploratory["family_id"]) == {"S9_RECOVERY_EXPLORATORY"}
    assert len(result.primary) == 4
    # Adding competitors cannot change the four-test baseline family.
    baseline_only = analyze_recovery(
        raw[~raw["method"].isin(COMPETITORS)],
        planned_seeds=SMALL_SEEDS,
        primary_config_id=FINAL,
        exploratory_config_id="S9R_FINAL_p020",
    )
    pd.testing.assert_frame_equal(result.primary, baseline_only.primary)
    assert len(result.mechanism_family) == len(result.runtime_family) == 3
    assert len(result.solver_trace_check) == 2 * len(SMALL_SEEDS)
    written = write_competitor_family_outputs(result, tmp_path, sources=["raw.csv"])
    assert {p.name for p in written.values()} == {
        "s9r_recovery_mechanism_stats.csv",
        "s9r_recovery_mechanism_holm_check.csv",
        "s9r_recovery_runtime_stats.csv",
        "s9r_recovery_runtime_holm_check.csv",
    }
    for path in written.values():
        assert path.with_suffix(".manifest.json").is_file()
    # The historical constants still work unchanged.
    assert RECOVERY_PRIMARY_CONFIG_ID == "S9R_p030"


@pytest.mark.criteria("13.7", "11.26")
def test_solver_events_require_a_trace_for_every_published_solver_replication():
    frame = _competitor_frame()
    solve = {"solver_status": "OPTIMAL", "reason": "optimal_applied"}
    marker = {"solver_status": "", "reason": "no_solve_attempted", "event_index": pd.NA}
    rows = [
        {"config_id": FINAL, "method": method, "seed": seed, "event_index": 3, **solve}
        for method in ("S9-Recovery-CPSAT",)
        for seed in SMALL_SEEDS
    ] + [
        {"config_id": FINAL, "method": "S9-Recovery-Rolling", "seed": seed, **marker}
        for seed in SMALL_SEEDS
    ]
    events = pd.DataFrame(rows)
    methods = list(COMPETITORS)
    check = validate_solver_events(events, frame, config_id=FINAL, methods=methods)
    assert set(check["method"]) == {"S9-Recovery-CPSAT", "S9-Recovery-Rolling"}
    assert check["has_trace"].all()
    # LQ-Greedy has no solver channel: header-only is valid without competitors.
    assert is_solver_competitor_method("S9D-Recovery-Rolling-H30-D15")
    assert not is_solver_competitor_method("S9-Recovery-LQ-Greedy")
    empty = validate_solver_events(None, frame, config_id=FINAL, methods=["S9-Recovery-LQ-Greedy"])
    assert empty.empty
    # A published replication without its trace is a measurement failure.
    with pytest.raises(SolverTraceError, match="no solver trace"):
        validate_solver_events(
            events[events["seed"] != SMALL_SEEDS[0]], frame, config_id=FINAL, methods=methods
        )
    with pytest.raises(SolverTraceError, match="duplicate"):
        validate_solver_events(
            pd.concat([events, events.iloc[:1]]), frame, config_id=FINAL, methods=methods
        )
    bad = events.copy()
    bad.loc[0, "reason"] = "made_up"
    with pytest.raises(SolverTraceError, match="uncontrolled"):
        validate_solver_events(bad, frame, config_id=FINAL, methods=methods)
# ---------------------------------------------------------------------------
# Task 20: cross-process determinism of the family inputs and statistics
# ---------------------------------------------------------------------------
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

_FAMILY_PROBE = r"""
import json
import numpy as np
import pandas as pd
from evaluation.s9.analyze_recovery import build_competitor_family
from tests.s9.test_recovery_analysis import _rows

DEV_MAIN = "S9D-Recovery-Main"
DEV_COMP = ("S9D-Recovery-LQ-Greedy", "S9D-Recovery-CPSAT", "S9D-Recovery-Rolling")
SEEDS = tuple(range(1300, 1330))
CONFIG = "S9R_COMP_p030"
frame = pd.DataFrame(_rows(
    lambda _c, m, s: 0.4 + 0.01 * (s % 7) + (0.2 if m == DEV_MAIN else 0.0),
    lambda *_: 2, methods=(DEV_MAIN, *DEV_COMP, "B1"), seeds=SEEDS, configs=(CONFIG,),
))
frame["runtime_s"] = [(0.5 if r.method == DEV_MAIN else 5.0) + 0.001 * (r.seed % 13)
                      for r in frame.itertuples()]
pairs = tuple((DEV_MAIN, c) for c in DEV_COMP)
out = {}
for kind in ("mechanism", "runtime"):
    fam = build_competitor_family(frame, kind=kind, config_id=CONFIG,
                                  ordered_pairs=pairs, planned_seeds=SEEDS)
    out[kind] = {
        "stats": json.loads(fam.stats.to_json(orient="split")),
        "holm": json.loads(fam.holm_check.to_json(orient="split")),
        "wide": bool(fam.family_wide_claim_allowed),
    }
print(json.dumps(out, sort_keys=True))
"""


@pytest.mark.criteria("11.22", "11.25", "13.3")
def test_mechanism_and_runtime_family_inputs_are_cross_process_deterministic():
    root = Path(__file__).resolve().parents[2]
    outputs = []
    for hash_seed in ("1", "2", "3"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["HYPOTHESIS_PROFILE"] = "solver"
        completed = subprocess.run(
            [sys.executable, "-c", _FAMILY_PROBE],
            cwd=root, env=env, check=True, capture_output=True, text=True,
        )
        outputs.append(json.loads(completed.stdout))
    assert outputs[0] == outputs[1] == outputs[2]
    assert len(outputs[0]["mechanism"]["stats"]["data"]) == 3
    assert len(outputs[0]["runtime"]["holm"]["data"]) == 3
