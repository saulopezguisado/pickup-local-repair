"""Exact CSV/JSON schemas for S9 outputs.

Every S9 result file has one authoritative column tuple here.  The raw schema
is deliberately *prefixed* by the frozen v3 ``evaluation.runner.RAW_COLUMNS``:

* the prefix is asserted to be equal, not copied by hand;
* S9-only fields are appended after that prefix;
* graph size (``n_edges``) stays in the v3 prefix and is never reused as a
  method search counter.

The module has no runtime behaviour beyond schema validation.  Keeping the
column definitions in one place lets the runner, analysis scripts, and tests
agree on column order and on the publication invariants.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from evaluation.runner import AGG_COLUMNS as V3_AGG_COLUMNS
from evaluation.runner import FAILURE_COLUMNS as V3_FAILURE_COLUMNS
from evaluation.runner import RAW_COLUMNS as V3_RAW_COLUMNS
from evaluation.stats import CSV_COLUMNS as V3_STATISTICS_COLUMNS

__all__ = [
    # Raw schema
    "V3_RAW_COLUMNS",
    "S9_RAW_PREFIX",
    "S9_RAW_APPEND_COLUMNS",
    "S9_RAW_COLUMNS",
    "S9_SEARCH_COUNTER_COLUMNS",
    "S9_EXACT_GAP_COLUMNS",
    "S9_EXACT_UNDEFINED_FLAGS",
    # Aggregate / statistics / failure schemas
    "V3_AGG_COLUMNS",
    "S9_AGG_COLUMNS",
    "V3_STATISTICS_COLUMNS",
    "S9_STATISTICS_APPEND_COLUMNS",
    "S9_STATISTICS_COLUMNS",
    "S9_RECOVERY_STATISTICS_APPEND_COLUMNS",
    "S9_RECOVERY_STATISTICS_COLUMNS",
    "V3_FAILURE_COLUMNS",
    "S9_FAILURE_APPEND_COLUMNS",
    "S9_FAILURE_COLUMNS",
    # Exact-status schemas
    "S9_EXACT_CELL_STATUS_COLUMNS",
    "S9_EXACT_DROPPED_SIZE_COLUMNS",
    "S9_EXACT_STATUS_EVENT_COLUMNS",
    "S9_EXACT_RUNTIME_COLUMNS",
    "S9_EXACT_GAP_SUMMARY_COLUMNS",
    "S9_B5_REFERENCE_IDENTITY_COLUMNS",
    # Source audit schemas
    "S9_SOURCE_FILLS_COLUMNS",
    "S9_SOURCE_GAME_SUMMARY_COLUMNS",
    "S9_SOURCE_MOVES_DEBUG_COLUMNS",
    "S9_SOURCE_EFFECTS_COLUMNS",
    "S9_SOURCE_INTERACTIONS_SINGLE_COLUMNS",
    "S9_SOURCE_INTERACTIONS_PAIR_COLUMNS",
    "S9_IDENTITY_CHECK_COLUMNS",
    "S9_DIAGNOSTIC_COMPLETENESS_COLUMNS",
    # Donor audit schemas
    "S9_DONOR_EVENT_COLUMNS",
    "S9_DONOR_AUDIT_COLUMNS",
    # Candidate gate schema
    "S9_CANDIDATE_GATE_COLUMNS",
    # Component ablation schema
    "S9_COMPONENT_ABLATION_COLUMNS",
    # Run / Manifest / claims schemas
    "S9_RUN_JSON_FIELDS",
    "S9_RUN_STATUSES",
    "S9_MANIFEST_EXTRA_KEYS",
    "S9_CLAIMS_COLUMNS",
    "S9_SENSITIVITY_REGISTER_COLUMNS",
    "S9_RUNTIME_SUMMARY_COLUMNS",
    "S9_PAIRED_COUNTER_REPORT_COLUMNS",
    # Recovery schemas
    "S9_RECOVERY_RELIABILITY_COLUMNS",
    "S9_RECOVERY_SUMMARY_COLUMNS",
    "S9_RECOVERY_IDENTITY_CHECK_COLUMNS",
    "S9_RECOVERY_LOST_GAME_COLUMNS",
    "S9_RECOVERY_EVENT_STREAM_COLUMNS",
    "S9_RECOVERY_MATCHED_PAIR_COLUMNS",
    "S9_RECOVERY_PAIR_SUMMARY_COLUMNS",
    "S9_DONOR_SUMMARY_COLUMNS",
    "S9_DONOR_RECONCILIATION_COLUMNS",
    # Competitor (addendum) schemas
    "S9_RECOVERY_SOLVER_EVENT_COLUMNS",
    "S9_RECOVERY_MECHANISM_STATISTICS_COLUMNS",
    "S9_RECOVERY_RUNTIME_STATISTICS_COLUMNS",
    "S9_RECOVERY_MECHANISM_HOLM_CHECK_COLUMNS",
    "S9_RECOVERY_RUNTIME_HOLM_CHECK_COLUMNS",


    # Registries / helpers
    "S9_SCHEMAS",
    "METHOD_ROLES",
    "FAMILY_IDS",
    "EVIDENCE_STATUSES",
    "FAILURE_TYPES",
    "SEARCH_STOP_REASON_COMPLETED",
    "schema_for",
    "assert_columns_equal",
    "assert_row_has_schema",
    "is_blank",
    "is_exact_config_id",
    "assert_raw_row_invariants",
]

# ---------------------------------------------------------------------------
# Raw schema
# ---------------------------------------------------------------------------
#: The frozen v3 prefix.  The equality assertion is intentional: if v3 ever
#: changes its tuple, S9 must fail loudly rather than silently reorder columns.
S9_RAW_PREFIX: tuple[str, ...] = tuple(V3_RAW_COLUMNS)
assert S9_RAW_PREFIX == V3_RAW_COLUMNS, (
    "S9 raw prefix must equal evaluation.runner.RAW_COLUMNS exactly"
)

#: Method-specific search-effort counters.  These are not graph edge counts.
S9_SEARCH_COUNTER_COLUMNS: tuple[str, ...] = (
    "candidate_moves_evaluated",
    "compound_plans_evaluated",
    "tentative_fills",
    "kept_moves",
    "search_passes",
)

#: S9-only raw columns appended after the v3 prefix, in design order.
S9_RAW_APPEND_COLUMNS: tuple[str, ...] = (
    "run_id",
    "method_role",
    "family_id",
    "method_version",
    "method_code_sha256",
    "resolved_method_id",
    "dynamic_rule",
    "candidate_moves_evaluated",
    "compound_plans_evaluated",
    "tentative_fills",
    "kept_moves",
    "search_passes",
    "search_stop_reason",
    "time_zero_raw_sha256",
    "donor_games_used",
    "donor_players_displaced",
    "donor_viability_failures",
    "event_replay_mismatch",
)

#: The full S9 raw schema.  ``S9_RAW_COLUMNS[:len(V3_RAW_COLUMNS)]`` is asserted
#: above to be the v3 tuple; the S9 fields follow it.
S9_RAW_COLUMNS: tuple[str, ...] = S9_RAW_PREFIX + S9_RAW_APPEND_COLUMNS
assert S9_RAW_COLUMNS[: len(V3_RAW_COLUMNS)] == V3_RAW_COLUMNS

#: Raw exact-config columns that must stay blank; the gaps are derived later
#: from Evaluator formed counts and quality by ``analyze_exact.py``.
S9_EXACT_GAP_COLUMNS: tuple[str, ...] = ("formation_gap", "quality_gap")
S9_EXACT_UNDEFINED_FLAGS: tuple[str, ...] = (
    "formation_gap_undefined",
    "quality_gap_undefined",
)

SEARCH_STOP_REASON_COMPLETED = "completed_no_improvement"

# ---------------------------------------------------------------------------
# Aggregate, statistics, and failure schemas
# ---------------------------------------------------------------------------
S9_AGG_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "method_role",
    "family_id",
    "metric",
    "mean",
    "median",
    "sd",
    "n_replications",
    "n_excluded_failures",
    "n_total",
    "n_undefined",
    "defined_count",
    "source_csv",
)

#: S9 primary statistics append the family/role/win-tie-loss/undefined/full-seed
#: fields after the unchanged v3 statistics column order.
S9_STATISTICS_APPEND_COLUMNS: tuple[str, ...] = (
    "family_id",
    "comparison_role",
    "config_id",
    "raw_method_pair",
    "resolved_method_pair",
    "wins",
    "ties",
    "losses",
    "mean_ci_undefined_reason",
    "median_ci_undefined_reason",
    "r_ci_undefined_reason",
    "paired_seed_set_hash",
    "paired_seed_set_exact",
    "primary_failure_count",
    "full_100_seed_rule_met",
)
S9_STATISTICS_COLUMNS: tuple[str, ...] = (
    tuple(V3_STATISTICS_COLUMNS) + S9_STATISTICS_APPEND_COLUMNS
)

S9_RECOVERY_STATISTICS_APPEND_COLUMNS: tuple[str, ...] = (
    "family_id",
    "config_id",
    "comparison_role",
    "raw_method_pair",
    "resolved_method_pair",
    "wins",
    "ties",
    "losses",
    "defined_seeds_main",
    "defined_seeds_comparator",
    "gate_main",
    "gate_comparator",
    "mean_ci_undefined_reason",
    "median_ci_undefined_reason",
    "r_ci_undefined_reason",
)
S9_RECOVERY_STATISTICS_COLUMNS: tuple[str, ...] = (
    tuple(V3_STATISTICS_COLUMNS) + S9_RECOVERY_STATISTICS_APPEND_COLUMNS
)

S9_FAILURE_APPEND_COLUMNS: tuple[str, ...] = (
    "run_id",
    "stage",
    "timestamp_utc",
    "consecutive_excluded",
)
S9_FAILURE_COLUMNS: tuple[str, ...] = (
    tuple(V3_FAILURE_COLUMNS) + S9_FAILURE_APPEND_COLUMNS
)

# ---------------------------------------------------------------------------
# Exact-status schemas
# ---------------------------------------------------------------------------
S9_EXACT_CELL_STATUS_COLUMNS: tuple[str, ...] = (
    "config_id",
    "n_players",
    "n_games",
    "n_total_seeds",
    "n_optimal",
    "n_exact_label_exact",
    "n_solver_status_blank",
    "n_non_exact",
    "n_failed",
    "min_required",
    "kept",
    "cell_gap_status",
    "source_csv",
)

S9_EXACT_DROPPED_SIZE_COLUMNS: tuple[str, ...] = (
    "config_id",
    "n_players",
    "n_games",
    "n_seeds",
    "n_optimal",
    "n_exact_label_exact",
    "min_required",
    "reason",
    "source_csv",
)

S9_EXACT_STATUS_EVENT_COLUMNS: tuple[str, ...] = (
    "config_id",
    "seed",
    "solver_status",
    "exact_label",
    "stage_status",
    "bound",
    "event_type",
    "gaps_defined",
    "reason",
    "source_csv",
)

S9_EXACT_RUNTIME_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "n_total_seeds",
    "n_optimal",
    "n_failed",
    "b5_status_summary",
    "runtime_mean",
    "runtime_median",
    "runtime_sd",
    "runtime_n",
    "runtime_total_mean",
    "peak_rss_mb_mean",
    "source_csv",
)

S9_EXACT_GAP_SUMMARY_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "gap_type",
    "cell_gap_status",
    "n_total_seeds",
    "n_optimal",
    "n_exact_label_exact",
    "n_solver_status_blank",
    "n_gap_defined",
    "n_gap_undefined",
    "mean",
    "median",
    "sd",
    "min",
    "q1",
    "q3",
    "max",
    "n_gap_zero",
    "zero_gap_share",
    "quantile_method",
    "condition",
    "raw_formation_gap_nonblank",
    "source_csv",
    "derivation",
    "gap_basis",
)

S9_B5_REFERENCE_IDENTITY_COLUMNS: tuple[str, ...] = (
    "config_id",
    "n_total_seeds",
    "n_raw",
    "n_missing",
    "n_failed",
    "n_optimal",
    "n_exact_reference",
    "raw_formation_gap_nonblank",
    "derived_gap_n_defined",
    "derived_gap_zero_n",
    "derived_gap_mean",
    "derived_zero_gap_share",
    "formula",
    "source_csv",
    "note",
)

# ---------------------------------------------------------------------------
# Source audit schemas
# ---------------------------------------------------------------------------
S9_SOURCE_FILLS_COLUMNS: tuple[str, ...] = (
    "experiment",
    "config_id",
    "method",
    "seed",
    "fill_id",
    "target_game",
    "pass_index",
    "target_order_index",
    "target_n_start",
    "target_n_end",
    "lower",
    "upper",
    "attempted_moves",
    "kept_moves",
    "attempted_free",
    "attempted_unformed",
    "attempted_surplus",
    "kept_free",
    "kept_unformed",
    "kept_surplus",
    "successful",
    "target_reached_L",
    "committed_at_pass",
)

S9_SOURCE_GAME_SUMMARY_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "target_game",
    "attempted_fills",
    "successful_fills",
    "failed_fills",
    "target_reached_L_count",
    "attempted_moves",
    "kept_moves",
    "attempted_free",
    "attempted_unformed",
    "attempted_surplus",
    "kept_free",
    "kept_unformed",
    "kept_surplus",
)

S9_SOURCE_MOVES_DEBUG_COLUMNS: tuple[str, ...] = (
    "experiment",
    "config_id",
    "method",
    "seed",
    "fill_id",
    "move_index",
    "target_game",
    "player_id",
    "source_game",
    "source_class",
    "target_n_before",
    "target_n_after",
    "source_n_before",
    "source_n_after",
    "attempted",
    "kept",
    "rollback_reason",
    "edge_cost",
    "target_deficit_before",
)

S9_SOURCE_EFFECTS_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "reference_method",
    "metric",
    "n",
    "mean_arm",
    "mean_reference",
    "mean_paired_diff",
    "median_paired_diff",
    "mean_ci_low",
    "mean_ci_high",
    "median_ci_low",
    "median_ci_high",
    "wins",
    "ties",
    "losses",
    "runtime_mean",
    "candidate_edges_mean",
    "source_effect_status",
)

S9_SOURCE_INTERACTIONS_SINGLE_COLUMNS: tuple[str, ...] = (
    "source",
    "config_id",
    "size",
    "add_single",
    "add_none",
    "add_single_minus_none",
    "sub_all",
    "sub_no_source",
    "sub_all_minus_no_source",
    "enabled_at_this_size",
    "selected_in_final_mask",
    "interaction_note",
)

S9_SOURCE_INTERACTIONS_PAIR_COLUMNS: tuple[str, ...] = (
    "pair_method",
    "single_a",
    "single_b",
    "config_id",
    "size",
    "pair_minus_a",
    "pair_minus_b",
    "synergy_min",
    "donor_macro_enabled",
)

S9_IDENTITY_CHECK_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "reference_method",
    "arm_raw_sha256",
    "reference_raw_sha256",
    "ordered_tuple_equal",
    "assignment_set_equal",
    "reference_core_direct_return",
    "reference_counters_equal",
    "check_passed",
    "failure_reason",
)

S9_DIAGNOSTIC_COMPLETENESS_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "n_expected",
    "n_raw",
    "n_missing",
    "n_violations",
    "identity_required",
    "identity_passed",
    "complete",
)

# ---------------------------------------------------------------------------
# Donor audit schemas
# ---------------------------------------------------------------------------
S9_DONOR_EVENT_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "event_index",
    "event_time_s",
    "event_kind",
    "target_game",
    "frozen_added_ignored",
    "frozen_removed_ignored",
    "donor_games_used",
    "displaced_players",
    "donor_viability_failures",
    "replay_consistent",
)

S9_DONOR_AUDIT_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "event_index",
    "event_time_s",
    "event_kind",
    "target_game",
    "donor_game",
    "donor_player",
    "donor_n_before",
    "donor_n_after",
    "donor_lower",
    "donor_kickoff_s",
    "donor_viable",
    "displaced_player_count",
    "replay_consistent",
    "donor_formed_after_direct",
)

# ---------------------------------------------------------------------------
# Candidate gate schema
# ---------------------------------------------------------------------------
S9_CANDIDATE_GATE_COLUMNS: tuple[str, ...] = (
    "run_id",
    "diagnostic_run_id",
    "config_id",
    "method",
    "selection_path",
    "gate_applicable",
    "n_seeds",
    "mean_paired_diff_vs_b3repair",
    "additive_reference_method",
    "mean_diff_vs_additive",
    "novelty_review_required",
    "novelty_decision",
    "diagnostic_complete",
    "all_zero_source_effect",
    "all_zero_source_effect_status",
    "alternative_mechanism_approved",
    "all_zero_stop_rule_met",
    "confirmatory_allowed",
    "n_strict_improved",
    "n_failures",
    "n_timeouts",
    "viol_ineligible",
    "viol_over_capacity",
    "viol_overlap",
    "viol_duplicate",
    "runtime_complete",
    "candidate_edges_complete",
    "exact_gap_available",
    "exact_gap_undefined_reason",
    "test_gate_passed",
    "size_gate_passed",
    "gate_passed",
    "failure_reason",
)

#: Pre-registered component-ablation schema (design "Ablation and sensitivity").
S9_COMPONENT_ABLATION_COLUMNS: tuple[str, ...] = (
    "config_id",
    "component",
    "full_method",
    "comparison_method",
    "metric",
    "n",
    "mean_paired_diff",
    "median_paired_diff",
    "ci_low",
    "ci_high",
    "status",
    "reason",
)

# ---------------------------------------------------------------------------
# Run JSON, Manifest extras, and claims schemas
# ---------------------------------------------------------------------------
S9_RUN_STATUSES: tuple[str, ...] = ("running", "complete", "incomplete")
S9_RUN_JSON_FIELDS: tuple[str, ...] = (
    "run_id",
    "run_type",
    "experiment",
    "config_ids",
    "diagnostic_run_id",
    "amendment_sha256",
    "amendment_ancestor_sha256",
    "freeze_record_sha256",
    "status",
    "started_utc",
    "ended_utc",
    "row_counts",
    "exit_code",
    "seed_role",
    "seed_range",
    "family_id",
    "family_definitions",
    "method_ids",
    "method_roles",
    "method_versions",
    "method_code_sha256",
    "worker_model",
    "command_line",
    "evidence_status",
    "resume_of",
)

S9_MANIFEST_EXTRA_KEYS: tuple[str, ...] = (
    "experiment",
    "config_id",
    "method_ids",
    "method_roles",
    "method_versions",
    "method_code_sha256",
    "config_sha256",
    "parent_config_paths",
    "parent_config_sha256",
    "run_id",
    "amendment_path",
    "amendment_sha256",
    "amendment_ancestor_sha256",
    "code_git_commit",
    "freeze_record_sha256",
    "seed_role",
    "seed_range",
    "family_definitions",
    "analysis_script_sha256",
    "worker_model",
    "command_line",
    "evidence_status",
    "source_csv",
    "row_filter",
    "derivation",
)

S9_CLAIMS_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "run_id",
    "paper_location",
    "value",
    "claim_type",
    "method_id",
    "resolved_method_id",
    "method_version",
    "config_id",
    "seed_range",
    "source_csv",
    "source_manifest",
    "row_filter",
    "aggregation_rule",
    "derivation_formula",
    "numerator",
    "denominator",
    "n_defined",
    "n_planned",
    "n_raw",
    "n_missing",
    "n_total",
    "full_cell_complete",
    "evidence_status",
    "exact_flag",
    "reliability_flag",
    "family_id",
    "ordered_method_pair",
    "gate_main",
    "gate_competitor",
    "pair_claim_allowed",
    "family_wide_claim_allowed",
    "runtime_complete_main",
    "runtime_complete_competitor",
    "raw_complete_main",
    "raw_complete_competitor",
    "runtime_defined_main",
    "runtime_defined_competitor",
    "failures_main",
    "failures_competitor",
    "notes",
)

#: Sensitivity register (design "Ablation and sensitivity registers").
S9_SENSITIVITY_REGISTER_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "factor",
    "method_id",
    "method_version",
    "config_id",
    "seed_range",
    "result_file",
    "evidence_version",
    "evidence_status",
    "paired_effect",
    "ci_low",
    "ci_high",
    "interval_method",
    "limitation",
)

#: Per (config, method) runtime summary with the two timing fields kept apart.
S9_RUNTIME_SUMMARY_COLUMNS: tuple[str, ...] = (
    "run_id",
    "config_id",
    "method",
    "n_planned",
    "n_raw",
    "n_runtime_defined",
    "runtime_s_mean",
    "runtime_s_median",
    "runtime_s_max",
    "graph_build_s_mean",
    "runtime_total_s_mean",
    "runtime_total_identity_ok",
    "complete_cell",
    "evidence_status",
)

#: Paired runtime / candidate-counter report (BCa interval on the mean).
S9_PAIRED_COUNTER_REPORT_COLUMNS: tuple[str, ...] = (
    "run_id",
    "config_id",
    "metric",
    "method_main",
    "method_other",
    "n_paired",
    "mean_diff",
    "median_diff",
    "ci_low",
    "ci_high",
    "interval_method",
    "n_resamples",
    "undefined_reason",
    "evidence_status",
)

# ---------------------------------------------------------------------------
# Recovery schemas (shared raw schema plus reliability/summary/identity)
# ---------------------------------------------------------------------------
S9_RECOVERY_RELIABILITY_COLUMNS: tuple[str, ...] = (
    "config_id",
    "cancel_prob",
    "method",
    "n_planned",
    "n_raw",
    "n_missing",
    "n_defined",
    "min_required",
    "gate_rule",
    "gate_passed",
    "evidence_status",
    "defined_seed_list_hash",
)

S9_RECOVERY_SUMMARY_COLUMNS: tuple[str, ...] = (
    "config_id",
    "cancel_prob",
    "method",
    "n_planned",
    "n_raw",
    "n_missing",
    "n_defined",
    "full_cell_complete",
    "mean_per_seed_recovery",
    "total_lost_games",
    "total_restored_games",
    "pooled_recovery",
    "pooled_undefined_reason",
    "pooled_recovery_available_rows",
    "available_rows_pooled_undefined_reason",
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
    "source_csv",
)

S9_RECOVERY_IDENTITY_CHECK_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "identity_checked",
    "recovery_identity_ok",
    "replay_consistent",
    "event_replay_mismatch",
    "time_zero_raw_sha256",
    "failure_reason",
)

#: Per-seed lost-game/rate identity evidence (lost_games > 0 domain only).
S9_RECOVERY_LOST_GAME_COLUMNS: tuple[str, ...] = (
    "config_id",
    "cancel_prob",
    "method",
    "seed",
    "lost_games",
    "restored_games",
    "recovery_rate",
    "recovery_rate_undefined_reason",
    "identity_applicable",
    "identity_passed",
    "source_csv",
)

#: One pre-sampled event-stream hash per method/seed, with the within-seed
#: reference hash.  Verification requires one distinct hash per seed.
S9_RECOVERY_EVENT_STREAM_COLUMNS: tuple[str, ...] = (
    "config_id",
    "seed",
    "method",
    "event_stream_sha256",
    "reference_event_stream_sha256",
    "matches_seed_reference",
)

#: Per-seed matched pairs for the pre-registered recovery comparisons.
S9_RECOVERY_MATCHED_PAIR_COLUMNS: tuple[str, ...] = (
    "config_id",
    "cancel_prob",
    "family_id",
    "method_a",
    "method_b",
    "seed",
    "value_a",
    "value_b",
    "difference",
    "rounded_difference",
    "lost_games_a",
    "lost_games_b",
)

#: Per-pair summary of the matched per-seed differences.
S9_RECOVERY_PAIR_SUMMARY_COLUMNS: tuple[str, ...] = (
    "config_id",
    "cancel_prob",
    "family_id",
    "method_a",
    "method_b",
    "n",
    "mean_a",
    "mean_b",
    "mean_diff",
    "median_diff",
    "wins",
    "ties",
    "losses",
)

#: Event/game/player-deduplicated donor diagnostics.  Detail rows can repeat
#: an event or donor game; these totals use distinct event/game and event/player
#: aggregates and never sum repeated detail rows.
S9_DONOR_SUMMARY_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "n_events",
    "n_events_with_donors",
    "donor_games_used",
    "displaced_players",
    "donor_viability_failures",
    "replay_consistent",
    "donor_candidate_events_total",
    "rare_backup_events",
    "d31_comparator",
    "source_csv",
)

#: Event-level reconciliation checks between donor event rows and detail.
S9_DONOR_RECONCILIATION_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "event_index",
    "expected_donor_games",
    "actual_donor_games",
    "expected_displaced_players",
    "actual_displaced_players",
    "expected_viability_failures",
    "actual_viability_failures",
    "expected_replay_consistent",
    "actual_replay_consistent",
    "check_passed",
)

# ---------------------------------------------------------------------------
# Registries and validation helpers
# ---------------------------------------------------------------------------
#: Solver-event schema (design "Solver-event schema"): one row per attempted
#: competitor solve plus timeout/worker_error/no_solve_attempted markers.
S9_RECOVERY_SOLVER_EVENT_COLUMNS: tuple[str, ...] = (
    "run_id",
    "config_id",
    "method",
    "seed",
    "event_index",
    "event_time_s",
    "event_kind",
    "solver_status",
    "solver_bound",
    "exact_label",
    "stage_status",
    "solve_runtime_s",
    "H",
    "Delta",
    "applied",
    "reason",
)
_S9_COMPETITOR_COMMON_APPEND: tuple[str, ...] = (
    "family_id",
    "config_id",
    "comparison_role",
    "raw_method_pair",
    "resolved_method_pair",
    "wins",
    "ties",
    "losses",
    "defined_seeds_main",
    "defined_seeds_competitor",
    "gate_main",
    "gate_competitor",
    "mean_ci_undefined_reason",
    "median_ci_undefined_reason",
    "r_ci_undefined_reason",
)
S9_RECOVERY_MECHANISM_STATISTICS_COLUMNS: tuple[str, ...] = (
    tuple(V3_STATISTICS_COLUMNS)
    + _S9_COMPETITOR_COMMON_APPEND
    + ("pair_claim_allowed", "family_wide_claim_allowed", "undefined_reason")
)
S9_RECOVERY_RUNTIME_STATISTICS_COLUMNS: tuple[str, ...] = (
    tuple(V3_STATISTICS_COLUMNS)
    + _S9_COMPETITOR_COMMON_APPEND
    + (
        "raw_complete_main",
        "raw_complete_competitor",
        "runtime_defined_main",
        "runtime_defined_competitor",
        "failures_main",
        "failures_competitor",
        "n_raw_main",
        "n_raw_competitor",
        "n_timeouts_main",
        "n_timeouts_competitor",
        "complete_200_main",
        "complete_200_competitor",
        "runtime_claim_allowed",
        "undefined_reason",
    )
)
_S9_COMPETITOR_HOLM_COMMON: tuple[str, ...] = (
    "family_id",
    "config_id",
    "comparison_role",
    "raw_method_pair",
    "resolved_method_pair",
    "method_pair",
    "p_uncorrected",
    "p_holm_statsmodels",
    "p_holm_manual",
    "abs_difference",
    "tolerance",
    "paired_seed_set_hash",
    "n_paired",
    "seed_set_check_passed",
    "check_passed",
)
S9_RECOVERY_MECHANISM_HOLM_CHECK_COLUMNS: tuple[str, ...] = (
    _S9_COMPETITOR_HOLM_COMMON
    + (
        "gate_main",
        "gate_competitor",
        "pair_claim_allowed",
        "family_wide_claim_allowed",
    )
)
S9_RECOVERY_RUNTIME_HOLM_CHECK_COLUMNS: tuple[str, ...] = (
    _S9_COMPETITOR_HOLM_COMMON
    + (
        "raw_complete_main",
        "raw_complete_competitor",
        "runtime_defined_main",
        "runtime_defined_competitor",
        "failures_main",
        "failures_competitor",
        "runtime_claim_allowed",
    )
)
METHOD_ROLES: tuple[str, ...] = (
    "candidate",
    "fallback",
    "primary_comparator",
    "reference",
    "baseline",
    "exact_benchmark",
    "control",
    "variant",
    "mechanism_competitor",
)

FAMILY_IDS: tuple[str, ...] = (
    "S9_PRIMARY_STATIC",
    "S9_FALLBACK_STATIC",
    "S9_RECOVERY_PRIMARY",
    "S9_RECOVERY_EXPLORATORY",
    "S9_RECOVERY_MECHANISM",
    "S9_RECOVERY_RUNTIME",
    "S9_SECONDARY_DESCRIPTIVE",
    "S9_DEVELOPMENT",
)

EVIDENCE_STATUSES: tuple[str, ...] = (
    "development-only",
    "confirmatory",
    "exploratory",
    "v3",
)

FAILURE_TYPES: tuple[str, ...] = (
    "error",
    "timeout",
    "constraint_violation",
    "solver_failed",
)

S9_SCHEMAS: dict[str, tuple[str, ...]] = {
    "raw": S9_RAW_COLUMNS,
    "aggregate": S9_AGG_COLUMNS,
    "statistics": S9_STATISTICS_COLUMNS,
    "recovery_statistics": S9_RECOVERY_STATISTICS_COLUMNS,
    "failure": S9_FAILURE_COLUMNS,
    "exact_cell_status": S9_EXACT_CELL_STATUS_COLUMNS,
    "exact_dropped_size": S9_EXACT_DROPPED_SIZE_COLUMNS,
    "exact_status_event": S9_EXACT_STATUS_EVENT_COLUMNS,
    "exact_runtime": S9_EXACT_RUNTIME_COLUMNS,
    "exact_gap_summary": S9_EXACT_GAP_SUMMARY_COLUMNS,
    "b5_reference_identity": S9_B5_REFERENCE_IDENTITY_COLUMNS,
    "source_fills": S9_SOURCE_FILLS_COLUMNS,
    "source_game_summary": S9_SOURCE_GAME_SUMMARY_COLUMNS,
    "source_moves_debug": S9_SOURCE_MOVES_DEBUG_COLUMNS,
    "source_effects": S9_SOURCE_EFFECTS_COLUMNS,
    "identity_check": S9_IDENTITY_CHECK_COLUMNS,
    "diagnostic_completeness": S9_DIAGNOSTIC_COMPLETENESS_COLUMNS,
    "donor_event": S9_DONOR_EVENT_COLUMNS,
    "donor_audit": S9_DONOR_AUDIT_COLUMNS,
    "candidate_gate": S9_CANDIDATE_GATE_COLUMNS,
    "component_ablation": S9_COMPONENT_ABLATION_COLUMNS,
    "run": S9_RUN_JSON_FIELDS,
    "claims": S9_CLAIMS_COLUMNS,
    "sensitivity_register": S9_SENSITIVITY_REGISTER_COLUMNS,
    "runtime_summary": S9_RUNTIME_SUMMARY_COLUMNS,
    "paired_counter_report": S9_PAIRED_COUNTER_REPORT_COLUMNS,
    "recovery_reliability": S9_RECOVERY_RELIABILITY_COLUMNS,
    "recovery_summary": S9_RECOVERY_SUMMARY_COLUMNS,
    "recovery_identity_check": S9_RECOVERY_IDENTITY_CHECK_COLUMNS,
    "recovery_lost_game": S9_RECOVERY_LOST_GAME_COLUMNS,
    "recovery_event_stream": S9_RECOVERY_EVENT_STREAM_COLUMNS,
    "recovery_matched_pair": S9_RECOVERY_MATCHED_PAIR_COLUMNS,
    "recovery_pair_summary": S9_RECOVERY_PAIR_SUMMARY_COLUMNS,
    "recovery_solver_events": S9_RECOVERY_SOLVER_EVENT_COLUMNS,
    "recovery_mechanism_statistics": S9_RECOVERY_MECHANISM_STATISTICS_COLUMNS,
    "recovery_runtime_statistics": S9_RECOVERY_RUNTIME_STATISTICS_COLUMNS,
    "recovery_mechanism_holm_check": S9_RECOVERY_MECHANISM_HOLM_CHECK_COLUMNS,
    "recovery_runtime_holm_check": S9_RECOVERY_RUNTIME_HOLM_CHECK_COLUMNS,
    "donor_summary": S9_DONOR_SUMMARY_COLUMNS,
    "donor_reconciliation": S9_DONOR_RECONCILIATION_COLUMNS,
}


def schema_for(name: str) -> tuple[str, ...]:
    """Return one registered schema or raise ``KeyError``."""
    return S9_SCHEMAS[name]


def assert_columns_equal(
    actual: Sequence[str], expected: Sequence[str], *, label: str = "columns"
) -> None:
    """Assert exact ordered schema equality, with a useful first-diff message."""
    actual_t = tuple(actual)
    expected_t = tuple(expected)
    if actual_t == expected_t:
        return
    limit = min(len(actual_t), len(expected_t))
    first = next(
        (i for i in range(limit) if actual_t[i] != expected_t[i]), limit
    )
    raise AssertionError(
        f"{label} differ at index {first}: "
        f"actual={actual_t[first:first + 3]!r}, "
        f"expected={expected_t[first:first + 3]!r}; "
        f"lengths actual={len(actual_t)} expected={len(expected_t)}"
    )


def assert_row_has_schema(
    row: Mapping[str, Any], columns: Sequence[str], *, label: str = "row"
) -> None:
    """Assert every schema key is present in ``row`` (extra keys are allowed)."""
    missing = [column for column in columns if column not in row]
    if missing:
        raise AssertionError(f"{label} is missing schema columns: {missing}")


def is_blank(value: Any) -> bool:
    """True for the CSV empty cell representations used by S9 outputs."""
    if value is None:
        return True
    if isinstance(value, str):
        return value == ""
    if isinstance(value, float) and math.isnan(value):
        return True
    # pandas NA / NaT, without requiring pandas here.
    try:
        return bool(value != value)
    except Exception:
        return False


def _as_bool(value: Any) -> bool | None:
    """Parse Python/NumPy/CSV boolean spellings, returning None if unknown."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1"}:
            return True
        if text in {"false", "0"}:
            return False
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(value)
        return None
    try:
        result = bool(value)
    except Exception:
        return None
    return result


def is_exact_config_id(config_id: str) -> bool:
    """True for the canonical S9 exact-grid ids (development or confirmatory)."""
    if not isinstance(config_id, str):
        return False
    return (
        config_id.startswith("S9D_EXACT_")
        or config_id.startswith("S9D_CAND_EXACT_")
        or config_id.startswith("S9C_EXACT_")
    )


def assert_raw_row_invariants(
    row: Mapping[str, Any],
    *,
    config_id: str | None = None,
    published: bool = True,
) -> None:
    """Check the S9 publication invariants for one raw row.

    * every raw column exists;
    * exact-config rows keep both raw gap cells blank and both inherited
      undefined flags true;
    * published rows use ``search_stop_reason=completed_no_improvement``;
    * published recovery rows have ``event_replay_mismatch=false``;
    * ``n_edges`` is the graph edge count and is never aliased by a search
      counter (the schema keeps them as distinct columns).
    """
    assert_row_has_schema(row, S9_RAW_COLUMNS, label="raw row")
    config = config_id if config_id is not None else str(row.get("config_id", ""))

    if is_exact_config_id(config):
        for column in S9_EXACT_GAP_COLUMNS:
            if not is_blank(row.get(column)):
                raise AssertionError(
                    f"exact raw row must keep {column} blank, got {row.get(column)!r}"
                )
        for flag in S9_EXACT_UNDEFINED_FLAGS:
            if _as_bool(row.get(flag)) is not True:
                raise AssertionError(
                    f"exact raw row must carry {flag}=true, got {row.get(flag)!r}"
                )

    if published:
        if row.get("search_stop_reason") != SEARCH_STOP_REASON_COMPLETED:
            raise AssertionError(
                "published raw row search_stop_reason must be "
                f"{SEARCH_STOP_REASON_COMPLETED!r}"
            )
        mismatch = row.get("event_replay_mismatch")
        if config.startswith("S9R") or config.startswith("S9C_RECOVERY"):
            if _as_bool(mismatch) is not False:
                raise AssertionError(
                    "published recovery row must have event_replay_mismatch=false"
                )

    # Graph edges and method search counters are distinct schema entries.
    if "n_edges" in S9_SEARCH_COUNTER_COLUMNS:
        raise AssertionError("n_edges must not be a method search counter")
    if "n_edges" in S9_RAW_APPEND_COLUMNS:
        raise AssertionError("n_edges belongs only to the v3 graph-size prefix")


# Import-time schema invariants.
assert len(S9_RAW_COLUMNS) == len(V3_RAW_COLUMNS) + len(S9_RAW_APPEND_COLUMNS)
assert set(S9_SEARCH_COUNTER_COLUMNS).issubset(S9_RAW_APPEND_COLUMNS)
assert "n_edges" not in S9_RAW_APPEND_COLUMNS
assert "n_edges" in S9_RAW_PREFIX


# ---------------------------------------------------------------------------
# Compatibility aliases and filename registry
# ---------------------------------------------------------------------------
# Short names are convenient for analysis callers; the S9-prefixed names above
# remain the canonical definitions.
RAW_COLUMNS = S9_RAW_COLUMNS
AGG_COLUMNS = S9_AGG_COLUMNS
STATISTICS_COLUMNS = S9_STATISTICS_COLUMNS
FAILURE_COLUMNS = S9_FAILURE_COLUMNS
EXACT_STATUS_COLUMNS = S9_EXACT_CELL_STATUS_COLUMNS
EXACT_DROPPED_SIZE_COLUMNS = S9_EXACT_DROPPED_SIZE_COLUMNS
DROPPED_SIZE_COLUMNS = S9_EXACT_DROPPED_SIZE_COLUMNS
SOURCE_AUDIT_COLUMNS = S9_SOURCE_GAME_SUMMARY_COLUMNS
DONOR_AUDIT_COLUMNS = S9_DONOR_AUDIT_COLUMNS
CANDIDATE_GATE_COLUMNS = S9_CANDIDATE_GATE_COLUMNS
COMPONENT_ABLATION_COLUMNS = S9_COMPONENT_ABLATION_COLUMNS
RUN_JSON_FIELDS = S9_RUN_JSON_FIELDS
MANIFEST_EXTRA_KEYS = S9_MANIFEST_EXTRA_KEYS
CLAIMS_COLUMNS = S9_CLAIMS_COLUMNS

S9_EXACT_STATUS_COLUMNS = S9_EXACT_CELL_STATUS_COLUMNS
S9_DROPPED_SIZE_COLUMNS = S9_EXACT_DROPPED_SIZE_COLUMNS
S9_SOURCE_AUDIT_COLUMNS = S9_SOURCE_GAME_SUMMARY_COLUMNS
S9_DONOR_AUDIT_COLUMNS = S9_DONOR_AUDIT_COLUMNS
S9_CANDIDATE_GATE_COLUMNS = S9_CANDIDATE_GATE_COLUMNS
S9_COMPONENT_ABLATION_COLUMNS = S9_COMPONENT_ABLATION_COLUMNS
S9_RUN_SCHEMA = S9_RUN_JSON_FIELDS
S9_MANIFEST_SCHEMA = S9_MANIFEST_EXTRA_KEYS
S9_CLAIMS_SCHEMA = S9_CLAIMS_COLUMNS
RUN_SCHEMA = S9_RUN_JSON_FIELDS
MANIFEST_SCHEMA = S9_MANIFEST_EXTRA_KEYS
CLAIMS_SCHEMA = S9_CLAIMS_COLUMNS

#: Result filename -> schema, for the files whose names are fixed by design.
S9_FILE_SCHEMAS: dict[str, tuple[str, ...]] = {
    "s9d_static_raw.csv": S9_RAW_COLUMNS,
    "s9c_static_raw.csv": S9_RAW_COLUMNS,
    "s9r_recovery_raw.csv": S9_RAW_COLUMNS,
    "s9d_exact_raw.csv": S9_RAW_COLUMNS,
    "s9c_exact_raw.csv": S9_RAW_COLUMNS,
    "s9d_static_agg.csv": S9_AGG_COLUMNS,
    "s9c_static_agg.csv": S9_AGG_COLUMNS,
    "s9d_exact_agg.csv": S9_AGG_COLUMNS,
    "s9c_exact_agg.csv": S9_AGG_COLUMNS,
    "s9r_recovery_agg.csv": S9_AGG_COLUMNS,
    "failures.csv": S9_FAILURE_COLUMNS,
    "s9c_static_primary_stats.csv": S9_STATISTICS_COLUMNS,
    "s9c_static_secondary_stats.csv": S9_STATISTICS_COLUMNS,
    "s9r_recovery_primary_stats.csv": S9_RECOVERY_STATISTICS_COLUMNS,
    "s9r_recovery_exploratory_stats.csv": S9_RECOVERY_STATISTICS_COLUMNS,
    "s9r_recovery_secondary_stats.csv": S9_RECOVERY_STATISTICS_COLUMNS,
    "s9d_exact_cell_status.csv": S9_EXACT_CELL_STATUS_COLUMNS,
    "s9c_exact_cell_status.csv": S9_EXACT_CELL_STATUS_COLUMNS,
    "s9d_exact_dropped_sizes.csv": S9_EXACT_DROPPED_SIZE_COLUMNS,
    "s9c_exact_dropped_sizes.csv": S9_EXACT_DROPPED_SIZE_COLUMNS,
    "s9d_exact_status_events.csv": S9_EXACT_STATUS_EVENT_COLUMNS,
    "s9c_exact_status_events.csv": S9_EXACT_STATUS_EVENT_COLUMNS,
    "s9d_exact_runtime.csv": S9_EXACT_RUNTIME_COLUMNS,
    "s9c_exact_runtime.csv": S9_EXACT_RUNTIME_COLUMNS,
    "s9d_exact_gap_summary.csv": S9_EXACT_GAP_SUMMARY_COLUMNS,
    "s9c_exact_gap_summary.csv": S9_EXACT_GAP_SUMMARY_COLUMNS,
    "s9d_b5_reference_identity.csv": S9_B5_REFERENCE_IDENTITY_COLUMNS,
    "s9c_b5_reference_identity.csv": S9_B5_REFERENCE_IDENTITY_COLUMNS,
    "s9d_source_fills.csv": S9_SOURCE_FILLS_COLUMNS,
    "s9d_source_game_summary.csv": S9_SOURCE_GAME_SUMMARY_COLUMNS,
    "s9d_source_moves_debug.csv": S9_SOURCE_MOVES_DEBUG_COLUMNS,
    "s9d_source_effects.csv": S9_SOURCE_EFFECTS_COLUMNS,
    "s9d_candidate_gate.csv": S9_CANDIDATE_GATE_COLUMNS,
    "s9d_component_ablation.csv": S9_COMPONENT_ABLATION_COLUMNS,
    "s9r_recovery_donor_events.csv": S9_DONOR_EVENT_COLUMNS,
    "s9r_recovery_donor_audit.csv": S9_DONOR_AUDIT_COLUMNS,
    "s9r_recovery_donor_summary.csv": S9_DONOR_SUMMARY_COLUMNS,
    "s9r_recovery_donor_reconciliation.csv": S9_DONOR_RECONCILIATION_COLUMNS,
    "s9r_recovery_reliability.csv": S9_RECOVERY_RELIABILITY_COLUMNS,
    "s9r_recovery_summary.csv": S9_RECOVERY_SUMMARY_COLUMNS,
    "s9r_recovery_identity_checks.csv": S9_RECOVERY_IDENTITY_CHECK_COLUMNS,
    "s9r_recovery_lost_games.csv": S9_RECOVERY_LOST_GAME_COLUMNS,
    "s9r_recovery_event_streams.csv": S9_RECOVERY_EVENT_STREAM_COLUMNS,
    "s9r_recovery_matched_pairs.csv": S9_RECOVERY_MATCHED_PAIR_COLUMNS,
    "s9r_recovery_pair_summary.csv": S9_RECOVERY_PAIR_SUMMARY_COLUMNS,
    "s9r_recovery_solver_events.csv": S9_RECOVERY_SOLVER_EVENT_COLUMNS,
    "s9r_recovery_mechanism_stats.csv": S9_RECOVERY_MECHANISM_STATISTICS_COLUMNS,
    "s9r_recovery_runtime_stats.csv": S9_RECOVERY_RUNTIME_STATISTICS_COLUMNS,
    "s9r_recovery_mechanism_holm_check.csv": S9_RECOVERY_MECHANISM_HOLM_CHECK_COLUMNS,
    "s9r_recovery_runtime_holm_check.csv": S9_RECOVERY_RUNTIME_HOLM_CHECK_COLUMNS,
    "claims_ledger.csv": S9_CLAIMS_COLUMNS,
    "sensitivity_register.csv": S9_SENSITIVITY_REGISTER_COLUMNS,
    "s9_runtime_summary.csv": S9_RUNTIME_SUMMARY_COLUMNS,
    "s9_paired_counter_report.csv": S9_PAIRED_COUNTER_REPORT_COLUMNS,
}

__all__.extend(
    [
        "RAW_COLUMNS",
        "AGG_COLUMNS",
        "STATISTICS_COLUMNS",
        "FAILURE_COLUMNS",
        "EXACT_STATUS_COLUMNS",
        "EXACT_DROPPED_SIZE_COLUMNS",
        "DROPPED_SIZE_COLUMNS",
        "SOURCE_AUDIT_COLUMNS",
        "DONOR_AUDIT_COLUMNS",
        "CANDIDATE_GATE_COLUMNS",
        "COMPONENT_ABLATION_COLUMNS",
        "RUN_JSON_FIELDS",
        "MANIFEST_EXTRA_KEYS",
        "CLAIMS_COLUMNS",
        "S9_EXACT_STATUS_COLUMNS",
        "S9_DROPPED_SIZE_COLUMNS",
        "S9_SOURCE_AUDIT_COLUMNS",
        "S9_DONOR_AUDIT_COLUMNS",
        "S9_CANDIDATE_GATE_COLUMNS",
        "S9_COMPONENT_ABLATION_COLUMNS",
        "S9_RUN_SCHEMA",
        "S9_MANIFEST_SCHEMA",
        "S9_CLAIMS_SCHEMA",
        "RUN_SCHEMA",
        "MANIFEST_SCHEMA",
        "CLAIMS_SCHEMA",
        "S9_FILE_SCHEMAS",
    ]
)

# Additional prefix spelling used by schema tests.
V3_RAW_PREFIX = S9_RAW_PREFIX
S9_V3_RAW_PREFIX = S9_RAW_PREFIX
__all__.extend(["V3_RAW_PREFIX", "S9_V3_RAW_PREFIX"])

# Additional registry aliases for the design's short schema names.
S9_SCHEMAS["manifest"] = S9_MANIFEST_EXTRA_KEYS
S9_SCHEMAS["exact_status"] = S9_EXACT_CELL_STATUS_COLUMNS
S9_SCHEMAS["dropped_size"] = S9_EXACT_DROPPED_SIZE_COLUMNS
S9_SCHEMAS["source_audit"] = S9_SOURCE_GAME_SUMMARY_COLUMNS
S9_SCHEMAS["run_json"] = S9_RUN_JSON_FIELDS
