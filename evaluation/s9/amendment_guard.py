"""Two-stage S9 protocol amendment gate and development-log provenance.

Development requires an approved, dated v1 (``amendment.json``) and nothing
else. Confirmation and recovery require an approved v2
(``amendment_freeze.json``) whose ``parent_amendment_sha256`` is the approved
v1 file hash, plus the later ``freeze_record.json`` and its hash. v1 becomes
immutable when the first development run locks its hash; v2 becomes immutable
when the freeze record names it.

The guard fails closed before any result or Manifest write. It also owns the
append-only development log so every inspected variant, including unsuccessful
ones and read-only v3 evidence, is recorded.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import paths as s9_paths
from .config import (
    CONFIRMATORY_SEEDS,
    DEVELOPMENT_SEEDS,
    RECOVERY_SEEDS,
    RECOVERY_COMPETITOR_CLASSES,
    RECOVERY_DEV_COMPETITOR_IDS,
    RECOVERY_FINAL_COMPETITOR_IDS,
    REPORTED_SEED_RANGES,
    ROLLING_DELTA_MINUTES,
    ROLLING_GRID_METHOD_IDS,
    ROLLING_H_MINUTES,
    ROLLING_TUNING_SEEDS,
    S9_CONFIG_DIR,
    S9R_COMPETITOR_CONFIG_IDS,
    S9R_COMPETITOR_DEV_CONFIG_IDS,
    S9R_COMPETITOR_FINAL_CONFIG_IDS,
    S9R_COMPETITOR_TUNING_CONFIG_IDS,
    is_development_only_method_id,
    sha256_file,
)
from .seed_guard import (
    SeedGuardError,
    assert_disjoint_seed_sets,
    canonical_role,
    expand_seed_spec,
)

__all__ = [
    "AmendmentError",
    "AmendmentMissingError",
    "AmendmentMutationError",
    "AmendmentValidationError",
    "FreezeMissingError",
    "DevelopmentLogError",
    "SPEC_DIR",
    "AMENDMENT_V1_FILENAME",
    "AMENDMENT_V2_FILENAME",
    "FREEZE_RECORD_FILENAME",
    "CONFIRMATORY_ACCESS_FILENAME",
    "AMENDMENT_V1_PATH",
    "AMENDMENT_V2_PATH",
    "AMENDMENT_PATH",
    "AMENDMENT_FREEZE_PATH",
    "FREEZE_RECORD_PATH",
    "CONFIRMATORY_ACCESS_PATH",
    "V1_LOCK_FILENAME",
    "DEVELOPMENT_LOG_FILENAME",
    "DEVELOPMENT_LOG_COLUMNS",
    "EXPECTED_DIAGNOSTIC_ARMS",
    "EXPECTED_D2_STATUS",
    "EXPECTED_APPROVER",
    "EXPECTED_ANALYSIS_VERSION",
    "EXPECTED_PRIMARY_SIZES",
    "EXPECTED_EXACT_SIZES",
    "EXPECTED_STATS_CONFIG",
    "Amendment",
    "AmendmentBundle",
    "amendment_sha256",
    "load_amendment_json",
    "validate_v1",
    "validate_amendment_v1",
    "validate_v2",
    "validate_amendment_v2",
    "load_v1",
    "load_v2",
    "load_amendment",
    "load_and_validate_v1",
    "load_and_validate_v2",
    "require_amendment_v1",
    "require_amendment_v2",
    "require_v1",
    "require_v2",
    "require_development_amendment",
    "require_confirmatory_amendment",
    "assert_v2_allows_confirmation",
    "lock_v1",
    "assert_v1_unmodified",
    "assert_config_matches_amendment",
    "validate_config_against_amendment",
    "validate_freeze_record",
    "load_freeze_record",
    "assert_freeze_matches_v2",
    "compute_freeze_fingerprint",
    "freeze_record_sha256",
    "append_development_log",
    "read_development_log",
    "write_development_log",
    "has_development_run",
    "RECOVERY_ADDENDUM_FILENAME",
    "RECOVERY_ADDENDUM_PATH",
    "ROLLING_SELECTION_FILENAME",
    "REQUIRED_RECOVERY_ADDENDUM_FIELDS",
    "REQUIRED_COMPETITOR_FIELDS",
    "recovery_addendum_filename",
    "rolling_constants_sha256",
    "validate_recovery_addendum",
    "validate_recovery_addendum_structure",
    "load_recovery_addendum_draft",
    "assert_single_addendum",
    "require_recovery_addendum",
    "require_competitor_development_amendment",
    "config_requires_recovery_addendum",
    "assert_no_development_only_ids",
    "assert_recovery_config_matches_addendum",
    "assert_development_selection_matches",
    "assert_rolling_selection_ready",
]

SPEC_DIR = (
    s9_paths.REPO_ROOT / ".kiro" / "specs" / "s9-static-formation-recovery-v4"
)
AMENDMENT_V1_FILENAME = "amendment.json"
AMENDMENT_V2_FILENAME = "amendment_freeze.json"
FREEZE_RECORD_FILENAME = "freeze_record.json"
CONFIRMATORY_ACCESS_FILENAME = "confirmatory_access.json"
V1_LOCK_FILENAME = "amendment_v1.lock.json"
DEVELOPMENT_LOG_FILENAME = "development_log.csv"

# Canonical artifact paths (callers may override for tests/temp runs).
AMENDMENT_V1_PATH = SPEC_DIR / AMENDMENT_V1_FILENAME
AMENDMENT_V2_PATH = SPEC_DIR / AMENDMENT_V2_FILENAME
AMENDMENT_PATH = AMENDMENT_V1_PATH
AMENDMENT_FREEZE_PATH = AMENDMENT_V2_PATH
FREEZE_RECORD_PATH = s9_paths.RESULTS_V4_DIR / FREEZE_RECORD_FILENAME
CONFIRMATORY_ACCESS_PATH = (
    s9_paths.RESULTS_V4_DIR / CONFIRMATORY_ACCESS_FILENAME
)

EXPECTED_APPROVER = "Saul"
EXPECTED_D2_STATUS = "saul_approved_not_advisor_endorsed"
EXPECTED_ANALYSIS_VERSION = "s9-v1"
EXPECTED_PRIMARY_SIZES = ("500x10", "250x25")
EXPECTED_EXACT_SIZES = ("50x5", "100x10", "200x20", "250x25", "300x30")
EXPECTED_STATS_CONFIG = "evaluation/configs/s9/stats.toml"
EXPECTED_DIAGNOSTIC_ARMS = (
    "S9-Diag-Add-none",
    "S9-Diag-Add-free",
    "S9-Diag-Add-unformed",
    "S9-Diag-Add-surplus",
    "S9-Diag-Add-free_surplus",
    "S9-Diag-Add-unformed_surplus",
    "S9-Diag-Add-all",
    "S9-Diag-Sub-all",
    "S9-Diag-Sub-no_free",
    "S9-Diag-Sub-no_unformed",
    "S9-Diag-Sub-no_surplus",
    "S9-Diag-Sub-none",
)
EXPECTED_RECOVERY_METHODS = (
    "B1",
    "B2",
    "B3",
    "B4",
    "S9-Recovery-Main",
    "S9-Recovery-no_recovery",
    "S9-Recovery-no_arrival_repair",
    "Proposed",
    "S9-Recovery-NER",
    "S9-Recovery-GR",
    "S9-Recovery-BLR",
)

DEVELOPMENT_LOG_COLUMNS = (
    "timestamp_utc",
    "run_id",
    "stage",
    "method_id",
    "method_version",
    "config_id",
    "seed_range",
    "result_file",
    "source_file_inspected",
    "outcome",
    "failure_or_null_summary",
    "notes",
)

REQUIRED_V1_FIELDS = (
    "status",
    "approved_by",
    "approval_date",
    "amendment_version",
    "d2_status",
    "diagnostic_arms",
    "candidate_selection_rule",
    "source_selection_rule",
    "additive_reference_method",
    "development_seeds",
    "confirmatory_seeds",
    "recovery_seeds",
    "reported_seed_ranges",
    "primary_sizes",
    "primary_comparisons",
    "primary_family",
    "success_rule",
    "exact_sizes",
    "exact_keep_rule",
    "exact_status_rule",
    "recovery_plan",
    "recovery_reliability_gate",
    "p_roles",
    "development_output_dir",
    "confirmatory_output_dir",
    "freeze_procedure",
    "analysis_version",
    "d17_gate_preserved",
    "d31_comparator",
    "d37_determinism_rule",
    "d38_counter_scope",
    "stats_config_hash",
)

REQUIRED_V2_FIELDS = (
    "status",
    "approved_by",
    "approval_date",
    "amendment_version",
    "parent_amendment_sha256",
    "selection_path",
    "selected_method_id",
    "final_source_mask",
    "diagnostic_run_id",
    "diagnostic_complete",
    "all_zero_source_effect",
    "all_zero_source_effect_status",
    "all_zero_stop_rule_met",
    "novelty_decision",
    "alternative_mechanism_approved",
    "config_hashes",
    "method_code_hashes",
    "analysis_script_hashes",
    "recovery_time_zero_static_id",
    "freeze_record_path",
)

REQUIRED_FREEZE_FIELDS = (
    "selected_method_id",
    "pseudocode_version",
    "code_git_commit",
    "amendment_freeze_sha256",
    "config_hashes",
    "method_code_hashes",
    "analysis_script_hashes",
    "exact_grid",
    "primary_family",
    "success_rule",
    "recovery_plan",
    "first_confirmatory_access_date",
)

_FORBIDDEN_V1_OUTCOME_FIELDS = (
    "selected_candidate",
    "selected_method_id",
    "selection_path",
    "final_source_mask",
    "diagnostic_run_id",
    "diagnostic_complete",
    "all_zero_source_effect",
    "all_zero_source_effect_status",
    "alternative_mechanism_approved",
    "alternative_mechanism",
    "alternative_mechanism_evidence",
    "novelty_decision",
    "freeze_record_sha256",
    "freeze_hash",
    "config_hashes",
    "method_code_hashes",
    "analysis_script_hashes",
)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{7,64}$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class AmendmentError(RuntimeError):
    """An amendment is missing, malformed, unapproved, or inconsistent."""


class AmendmentMissingError(AmendmentError):
    """A required amendment or freeze artifact does not exist."""


class AmendmentMutationError(AmendmentError):
    """An amendment changed after its immutability point."""


class AmendmentValidationError(AmendmentError):
    """An amendment is present but fails its required-field validation."""


class FreezeMissingError(AmendmentError):
    """A protected run was requested without the R5 freeze record."""


class DevelopmentLogError(RuntimeError):
    """The development log is malformed or would be overwritten."""


@dataclass(frozen=True)
class Amendment:
    """One validated amendment file and its exact content hash."""

    path: Path
    sha256: str
    data: Mapping[str, Any]
    version: int

    @property
    def amendment_sha256(self) -> str:
        return self.sha256


@dataclass(frozen=True)
class AmendmentBundle:
    """Validated v1/v2/freeze state used to authorize a protected run."""

    v1: Amendment
    v2: Amendment
    freeze_record: Mapping[str, Any]
    freeze_record_path: Path
    freeze_record_sha256: str
    recovery_addendum: Amendment | None = None

    @property
    def recovery_addendum_path(self) -> str:
        return str(self.recovery_addendum.path) if self.recovery_addendum else ""

    @property
    def recovery_addendum_sha256(self) -> str:
        return self.recovery_addendum.sha256 if self.recovery_addendum else ""

    @property
    def v1_sha256(self) -> str:
        return self.v1.sha256

    @property
    def v2_sha256(self) -> str:
        return self.v2.sha256

    @property
    def amendment_ancestor_sha256(self) -> str:
        return self.v1.sha256


def amendment_sha256(path: str | os.PathLike[str]) -> str:
    """SHA-256 of an amendment file's exact bytes."""
    return sha256_file(path)


def _require(condition: bool, message: str, *, error: type[Exception] = AmendmentValidationError) -> None:
    if not condition:
        raise error(message)


def _require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AmendmentValidationError(f"{field} must be an object")
    return value


def _require_nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AmendmentValidationError(f"{field} must be a non-empty string")
    return value


def _require_hex64(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise AmendmentValidationError(f"{field} must be a lowercase SHA-256 hex digest")
    return value


def _require_hash_mapping(value: Any, field: str) -> Mapping[str, str]:
    mapping = _require_mapping(value, field)
    _require(bool(mapping), f"{field} may not be empty")
    for path_value, digest in mapping.items():
        _require_nonempty_string(path_value, f"{field} path")
        _require_hex64(digest, f"{field}[{path_value!r}]")
    return mapping


def _approval_date(value: Any) -> str:
    text = _require_nonempty_string(value, "approval_date")
    if not _ISO_DATE.fullmatch(text):
        raise AmendmentValidationError("approval_date must be YYYY-MM-DD")
    try:
        date.fromisoformat(text)
    except ValueError as exc:
        raise AmendmentValidationError(f"approval_date is not a real date: {text}") from exc
    return text


def _validate_approval(data: Mapping[str, Any], *, version: int) -> None:
    _require(data.get("status") == "approved", "amendment status must be 'approved'")
    _require(
        data.get("approved_by") == EXPECTED_APPROVER,
        f"approved_by must be {EXPECTED_APPROVER!r}",
    )
    _approval_date(data.get("approval_date"))
    actual_version = data.get("amendment_version")
    _require(
        isinstance(actual_version, int)
        and not isinstance(actual_version, bool)
        and actual_version == version,
        f"amendment_version must be {version}",
    )


def _normalise_repo_relative(value: Any, field: str) -> str:
    text = _require_nonempty_string(value, field)
    path = Path(text)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(s9_paths.REPO_ROOT).as_posix()
        except ValueError as exc:
            raise AmendmentValidationError(
                f"{field} must be inside the repository: {text}"
            ) from exc
    return path.as_posix()


def _validate_reported_ranges(value: Any) -> None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise AmendmentValidationError("reported_seed_ranges must be an array")
    observed: set[tuple[int, int]] = set()
    for item in value:
        if isinstance(item, Mapping):
            start = item.get("start")
            stop = item.get("stop", item.get("end"))
            if not isinstance(start, int) or not isinstance(stop, int):
                raise AmendmentValidationError(
                    "reported_seed_ranges entries need integer start/stop"
                )
            observed.add((start, stop))
        elif (
            isinstance(item, Sequence)
            and not isinstance(item, (str, bytes, bytearray))
            and len(item) == 2
            and all(isinstance(bound, int) for bound in item)
        ):
            observed.add((int(item[0]), int(item[1])))
        else:
            raise AmendmentValidationError(
                "reported_seed_ranges entries must be [start, stop] or objects"
            )
    _require(
        observed == set(REPORTED_SEED_RANGES),
        f"reported_seed_ranges must be exactly {REPORTED_SEED_RANGES}",
    )


def _validate_source_selection_rule(value: Any) -> None:
    rule = _require_mapping(value, "source_selection_rule")
    single = _require_mapping(
        rule.get("single_source_marginal_effect_mask"),
        "source_selection_rule.single_source_marginal_effect_mask",
    )
    pair = _require_mapping(
        rule.get("pair_arm_min_synergy_donor_macro"),
        "source_selection_rule.pair_arm_min_synergy_donor_macro",
    )
    single_text = json.dumps(single, sort_keys=True)
    for token in (
        "add_single_minus_none",
        "sub_all_minus_no_source",
        "enabled_at_this_size",
        "selected_in_final_mask",
    ):
        _require(
            token in single_text,
            f"single-source marginal-effect mask rule is missing {token!r}",
        )
    pair_text = json.dumps(pair, sort_keys=True)
    for token in (
        "pair_minus_a",
        "pair_minus_b",
        "synergy_min",
        "surplus",
        "final source mask",
        "either primary size",
    ):
        _require(
            token in pair_text,
            f"pair-arm min-synergy donor-macro rule is missing {token!r}",
        )


def _validate_primary(
    data: Mapping[str, Any],
) -> None:
    sizes = data.get("primary_sizes")
    _require(
        isinstance(sizes, Sequence)
        and not isinstance(sizes, (str, bytes, bytearray))
        and tuple(sizes) == EXPECTED_PRIMARY_SIZES,
        f"primary_sizes must be {EXPECTED_PRIMARY_SIZES}",
    )
    comparisons = data.get("primary_comparisons")
    _require(
        isinstance(comparisons, Sequence)
        and not isinstance(comparisons, (str, bytes, bytearray))
        and len(comparisons) == 2,
        "primary_comparisons must contain exactly two ordered comparisons",
    )
    expected_configs = {
        "500x10": "S9C_STATIC_500x10",
        "250x25": "S9C_STATIC_250x25",
    }
    seen_sizes: set[str] = set()
    for item in comparisons:
        comparison = _require_mapping(item, "primary_comparisons entry")
        size = comparison.get("size")
        _require(size in expected_configs, f"unexpected primary size {size!r}")
        seen_sizes.add(str(size))
        _require(
            comparison.get("config_id") == expected_configs[size],
            f"primary comparison config_id for {size} must be "
            f"{expected_configs[size]}",
        )
        _require(
            comparison.get("method") == "S9-Static-Main",
            "primary comparison method must be S9-Static-Main",
        )
        _require(
            comparison.get("comparator") == "B3-repair",
            "primary comparison comparator must be B3-repair (D31)",
        )
        _require(
            comparison.get("metric") == "formation_rate",
            "primary metric must be formation_rate",
        )
        _require(
            comparison.get("orientation") == "method_minus_comparator",
            "primary comparison orientation must be method_minus_comparator",
        )
    _require(
        seen_sizes == set(EXPECTED_PRIMARY_SIZES),
        "primary_comparisons must cover both primary sizes",
    )

    family = _require_mapping(data.get("primary_family"), "primary_family")
    _require(
        family.get("family_id") == "S9_PRIMARY_STATIC",
        "primary_family.family_id must be S9_PRIMARY_STATIC",
    )
    _require(
        family.get("n_tests") == 2, "primary_family.n_tests must be 2"
    )
    _require(
        family.get("metric") == "formation_rate",
        "primary_family.metric must be formation_rate",
    )
    _require(
        family.get("zero_method") == "wilcox",
        "primary_family.zero_method must be wilcox",
    )
    _require(
        family.get("holm_method") == "holm",
        "primary_family.holm_method must be holm",
    )
    _require(
        family.get("configs") == [
            "S9C_STATIC_500x10",
            "S9C_STATIC_250x25",
        ],
        "primary_family.configs must name both canonical primary config ids",
    )


def _validate_success_rule(value: Any) -> None:
    rule = _require_mapping(value, "success_rule")
    _require(
        rule.get("mean_paired_difference")
        == "strictly_positive_at_both_primary_sizes",
        "success_rule must require a strictly positive mean at both sizes",
    )
    _require(
        rule.get("holm_adjusted_p") == "< 0.05 at both primary sizes",
        "success_rule must require Holm p < 0.05 at both sizes",
    )
    _require(
        rule.get("contributing_seeds_per_size") == 100,
        "success_rule must require 100 contributing seeds per size",
    )
    _require(
        rule.get("contributing_seed_set") == "1400-1499 inclusive",
        "success_rule must require the exact 1400-1499 contributing set",
    )
    _require(
        rule.get("primary_failures_or_timeouts") == 0,
        "success_rule must require zero primary failures/timeouts",
    )


def _validate_exact_rules(data: Mapping[str, Any]) -> None:
    sizes = data.get("exact_sizes")
    _require(
        isinstance(sizes, Sequence)
        and not isinstance(sizes, (str, bytes, bytearray))
        and tuple(sizes) == EXPECTED_EXACT_SIZES,
        f"exact_sizes must be {EXPECTED_EXACT_SIZES}",
    )
    keep = _require_mapping(data.get("exact_keep_rule"), "exact_keep_rule")
    _require(keep.get("rule") == "D18", "exact_keep_rule.rule must be D18")
    confirmatory = _require_mapping(
        keep.get("confirmatory"), "exact_keep_rule.confirmatory"
    )
    _require(
        confirmatory.get("n_seeds") == 100
        and confirmatory.get("min_required") == 90
        and confirmatory.get("min_optimal") == "ceil(0.9 * n_seeds)",
        "D18 must keep 90 of 100 OPTIMAL seeds",
    )
    _require(
        confirmatory.get("dropped_sizes_visible") is True
        and confirmatory.get("dropped_size_gap_claim") is False,
        "D18 dropped sizes must stay visible and support no gap claim",
    )
    development = _require_mapping(
        keep.get("development"), "exact_keep_rule.development"
    )
    _require(
        development.get("keep_rule") == "none"
        and development.get("n_seeds") == 30
        and development.get("cell_gap_status") == "development_no_keep_rule",
        "development exact grid must use all 30 seeds without a keep rule",
    )

    status = _require_mapping(data.get("exact_status_rule"), "exact_status_rule")
    _require(
        status.get("exact") == "solver_status == 'OPTIMAL' and exact_label == 'exact'",
        "exact_status_rule.exact must require OPTIMAL and the exact label",
    )
    _require(
        tuple(status.get("non_exact", ())) == ("FEASIBLE",),
        "exact_status_rule.non_exact must be FEASIBLE",
    )
    _require(
        tuple(status.get("failed", ()))
        == ("INFEASIBLE", "UNKNOWN", "MODEL_INVALID"),
        "exact_status_rule.failed must list INFEASIBLE/UNKNOWN/MODEL_INVALID",
    )
    _require(
        status.get("non_exact_or_failed_gap") == "undefined",
        "non-exact/failed seeds must have undefined gaps",
    )
    _require(
        status.get("raw_gap_columns") == "blank_with_undefined_flags_true",
        "raw exact gap columns must stay blank with undefined flags true",
    )
    _require(
        status.get("one_solve_per_seed") is True,
        "the exact runner must perform one B5 solve per seed",
    )
    _require(
        status.get("b5_zero_gap") == "reference_identity_derived_from_formed_count",
        "B5's zero gap must be labelled a reference identity",
    )


def _validate_recovery(data: Mapping[str, Any]) -> None:
    plan = _require_mapping(data.get("recovery_plan"), "recovery_plan")
    _require(
        plan.get("config_ids") == ["S9R_p020", "S9R_p030"],
        "recovery_plan.config_ids must be S9R_p020/S9R_p030",
    )
    _require(
        plan.get("seeds") == "recovery_seeds",
        "recovery_plan must reference the recovery_seeds range",
    )
    _require(
        plan.get("cancel_probabilities") == [0.2, 0.3],
        "recovery_plan must use p=0.20 and p=0.30",
    )
    methods = plan.get("methods")
    _require(
        isinstance(methods, Sequence)
        and not isinstance(methods, (str, bytes, bytearray))
        and set(methods) == set(EXPECTED_RECOVERY_METHODS)
        and len(methods) == len(EXPECTED_RECOVERY_METHODS),
        "recovery_plan.methods must be the full pre-registered recovery set",
    )
    _require(
        plan.get("time_zero_static") == "S9-Static-Main",
        "recovery_plan.time_zero_static must be S9-Static-Main",
    )
    for key in (
        "arrival_process",
        "cancellation_process",
        "event_ordering",
        "horizon",
        "lambda",
        "event_stream",
    ):
        _require(
            key in plan and isinstance(plan[key], str) and plan[key],
            f"recovery_plan must record {key}",
        )

    gate = _require_mapping(
        data.get("recovery_reliability_gate"), "recovery_reliability_gate"
    )
    _require(
        gate.get("planned_seeds") == 200
        and gate.get("min_defined") == 168
        and gate.get("gate_rule") == "200:168",
        "recovery reliability gate must be 168 of 200 planned seeds",
    )
    _require(
        gate.get("mappings") == {"30": 25, "100": 84, "200": 168},
        "recovery gate must preserve the 30:25, 100:84, 200:168 mappings",
    )
    _require(
        gate.get("no_cell_dropped") is True,
        "recovery gate may not drop a cell",
    )

    roles = _require_mapping(data.get("p_roles"), "p_roles")
    primary = _require_mapping(roles.get("0.30"), "p_roles['0.30']")
    exploratory = _require_mapping(roles.get("0.20"), "p_roles['0.20']")
    _require(
        primary.get("family_id") == "S9_RECOVERY_PRIMARY"
        and primary.get("role") == "confirmatory"
        and primary.get("n_tests") == 4,
        "p=0.30 must be the four-test confirmatory recovery family",
    )
    _require(
        exploratory.get("family_id") == "S9_RECOVERY_EXPLORATORY"
        and exploratory.get("role") == "exploratory"
        and exploratory.get("confirmatory_claim") is False,
        "p=0.20 must be exploratory",
    )


def _validate_freeze_procedure(value: Any) -> None:
    procedure = _require_mapping(value, "freeze_procedure")
    required = procedure.get("requires")
    _require(
        isinstance(required, Sequence)
        and not isinstance(required, (str, bytes, bytearray))
        and {
            "selected_path",
            "complete_diagnostics",
            "passing_tests",
            "clean_real_git_commit",
            "approved_v2",
            "config_method_analysis_hashes",
            "exact_grid",
            "primary_family",
            "recovery_plan",
            "access_record",
        }.issubset(set(required)),
        "freeze_procedure.requires is missing required freeze preconditions",
    )
    record_text = _require_nonempty_string(
        procedure.get("freeze_record"), "freeze_procedure.freeze_record"
    )
    _require(
        "after C" in record_text and "never hashed into itself" in record_text,
        "freeze_procedure must record the post-commit, non-self-hashed rule",
    )
    guard_text = _require_nonempty_string(
        procedure.get("clean_tree_guard"),
        "freeze_procedure.clean_tree_guard",
    )
    for token in ("tracked", "untracked", "s9_development", "results_v4"):
        _require(
            token in guard_text,
            f"freeze_procedure.clean_tree_guard must mention {token}",
        )


def validate_v1(
    data: Mapping[str, Any],
    *,
    stats_path: str | os.PathLike[str] | None = None,
) -> None:
    """Validate the complete approved v1 development pre-registration."""
    _require_mapping(data, "amendment")
    for field in REQUIRED_V1_FIELDS:
        _require(field in data, f"v1 is missing required field {field!r}")
    _validate_approval(data, version=1)
    _require(
        data.get("d2_status") == EXPECTED_D2_STATUS,
        "d2_status must be saul_approved_not_advisor_endorsed",
    )
    for field in _FORBIDDEN_V1_OUTCOME_FIELDS:
        _require(
            field not in data,
            f"v1 must contain rules, not the outcome field {field!r}",
        )
    _require(
        data.get("additive_reference_method") == "S9-Diag-Add-all",
        "additive_reference_method must be S9-Diag-Add-all",
    )
    arms = data.get("diagnostic_arms")
    _require(
        isinstance(arms, Sequence)
        and not isinstance(arms, (str, bytes, bytearray))
        and tuple(arms) == EXPECTED_DIAGNOSTIC_ARMS,
        "diagnostic_arms must enumerate all twelve canonical ids exactly once",
    )
    _require(
        isinstance(data.get("candidate_selection_rule"), Mapping),
        "candidate_selection_rule must be an object",
    )
    _validate_source_selection_rule(data.get("source_selection_rule"))

    assert_disjoint_seed_sets()
    for field, expected in (
        ("development_seeds", DEVELOPMENT_SEEDS),
        ("confirmatory_seeds", CONFIRMATORY_SEEDS),
        ("recovery_seeds", RECOVERY_SEEDS),
    ):
        actual = expand_seed_spec(data.get(field), field=field)
        _require(
            tuple(actual) == tuple(expected),
            f"{field} must be exactly {expected[0]}-{expected[-1]} "
            f"({len(expected)} seeds)",
        )
    _validate_reported_ranges(data.get("reported_seed_ranges"))

    _validate_primary(data)
    _validate_success_rule(data.get("success_rule"))
    _validate_exact_rules(data)
    _validate_recovery(data)

    _require(
        _normalise_repo_relative(
            data.get("development_output_dir"), "development_output_dir"
        )
        == "evaluation/s9_development",
        "development_output_dir must be evaluation/s9_development",
    )
    _require(
        _normalise_repo_relative(
            data.get("confirmatory_output_dir"), "confirmatory_output_dir"
        )
        == "evaluation/results_v4",
        "confirmatory_output_dir must be evaluation/results_v4",
    )
    _validate_freeze_procedure(data.get("freeze_procedure"))
    _require(
        data.get("analysis_version") == EXPECTED_ANALYSIS_VERSION,
        f"analysis_version must be {EXPECTED_ANALYSIS_VERSION}",
    )

    _require(
        data.get("d17_gate_preserved") is True,
        "d17_gate_preserved must be true",
    )
    _require(
        data.get("d31_comparator") == "B3-repair",
        "d31_comparator must be B3-repair",
    )
    d37 = _require_mapping(data.get("d37_determinism_rule"), "d37_determinism_rule")
    _require(
        d37.get("float_sums") == "sorted id order"
        and d37.get("cross_process_hash_seeds") == [1, 2, 3],
        "d37_determinism_rule must preserve sorted sums and hash seeds 1/2/3",
    )
    _require(
        data.get("d38_counter_scope") == "timeout_or_worker_error",
        "d38_counter_scope must be timeout_or_worker_error",
    )
    if "d38_stop_threshold" in data:
        _require(
            data.get("d38_stop_threshold") == 20,
            "d38_stop_threshold must remain 20",
        )
    if "d38_exit_code" in data:
        _require(
            data.get("d38_exit_code") == 10,
            "d38_exit_code must remain 10",
        )

    declared_stats_hash = _require_hex64(
        data.get("stats_config_hash"), "stats_config_hash"
    )
    declared_stats_path = _normalise_repo_relative(
        data.get("stats_config", EXPECTED_STATS_CONFIG), "stats_config"
    )
    _require(
        declared_stats_path == EXPECTED_STATS_CONFIG,
        f"stats_config must be {EXPECTED_STATS_CONFIG}",
    )
    actual_stats_path = (
        Path(stats_path) if stats_path is not None else S9_CONFIG_DIR / "stats.toml"
    )
    if actual_stats_path.is_file():
        _require(
            sha256_file(actual_stats_path) == declared_stats_hash,
            "stats_config_hash does not match the frozen S9 stats config",
        )


def validate_v2(
    data: Mapping[str, Any],
    *,
    v1_sha256: str,
    stats_path: str | os.PathLike[str] | None = None,
) -> None:
    """Validate v2 and its parent hash; v2 is never created by task 3."""
    _require_mapping(data, "amendment_freeze")
    for field in REQUIRED_V2_FIELDS:
        _require(field in data, f"v2 is missing required field {field!r}")
    _validate_approval(data, version=2)
    _require_hex64(v1_sha256, "v1_sha256")
    _require(
        data.get("parent_amendment_sha256") == v1_sha256,
        "v2 parent_amendment_sha256 does not match the approved v1 file hash",
        error=AmendmentMutationError,
    )
    _require(
        "freeze_record_sha256" not in data and "freeze_hash" not in data,
        "v2 may not contain a freeze-record hash",
    )
    _require(
        data.get("diagnostic_complete") is True,
        "v2 requires diagnostic_complete=true",
    )
    _require_nonempty_string(data.get("diagnostic_run_id"), "diagnostic_run_id")
    _require(
        data.get("all_zero_source_effect_status") == "measured",
        "v2 all_zero_source_effect_status must be measured",
    )
    _require(
        isinstance(data.get("all_zero_source_effect"), bool),
        "v2 all_zero_source_effect must be a measured boolean",
    )
    _require(
        isinstance(data.get("alternative_mechanism_approved"), bool),
        "v2 alternative_mechanism_approved must be boolean",
    )
    expected_stop = bool(data["all_zero_source_effect"]) and not bool(
        data["alternative_mechanism_approved"]
    )
    _require(
        data.get("all_zero_stop_rule_met") is expected_stop,
        "v2 all_zero_stop_rule_met must equal "
        "all_zero_source_effect AND NOT alternative_mechanism_approved",
    )
    if data["alternative_mechanism_approved"]:
        _require_nonempty_string(
            data.get("alternative_mechanism"), "alternative_mechanism"
        )
        _require_nonempty_string(
            data.get("alternative_mechanism_evidence"),
            "alternative_mechanism_evidence",
        )

    novelty = data.get("novelty_decision")
    _require(
        novelty in {"not_required", "pending", "proceed", "reframe", "stop"},
        "v2 novelty_decision is invalid",
    )
    selection_path = data.get("selection_path")
    _require(
        selection_path in {"candidate", "fallback"},
        "v2 selection_path must be candidate or fallback",
    )
    selected = _require_nonempty_string(
        data.get("selected_method_id"), "selected_method_id"
    )
    if selection_path == "fallback":
        _require(
            selected in {"S9-B3-repair", "B3-repair"},
            "fallback selected_method_id must name B3-repair",
        )
        _require_nonempty_string(
            data.get("fallback_decision"), "fallback_decision"
        )
    else:
        _require(
            selected.startswith("S9-"),
            "candidate selected_method_id must be an S9 method id",
        )

    mask = data.get("final_source_mask")
    if isinstance(mask, Mapping):
        mask_values = mask.get("sources")
    else:
        mask_values = mask
    _require(
        isinstance(mask_values, Sequence)
        and not isinstance(mask_values, (str, bytes, bytearray))
        and set(mask_values).issubset({"free", "unformed", "surplus"})
        and len(mask_values) == len(set(mask_values)),
        "final_source_mask must be a duplicate-free subset of "
        "free/unformed/surplus",
    )
    _require(
        data.get("recovery_time_zero_static_id") == "S9-Static-Main",
        "recovery_time_zero_static_id must be S9-Static-Main",
    )
    freeze_record_path = _require_nonempty_string(
        data.get("freeze_record_path"), "freeze_record_path"
    )
    _require(
        Path(freeze_record_path).name == FREEZE_RECORD_FILENAME,
        "freeze_record_path must name freeze_record.json",
    )

    _require_hash_mapping(data.get("config_hashes"), "config_hashes")
    _require_hash_mapping(data.get("method_code_hashes"), "method_code_hashes")
    _require_hash_mapping(
        data.get("analysis_script_hashes"), "analysis_script_hashes"
    )
    if "stats_config_hash" in data:
        declared = _require_hex64(
            data.get("stats_config_hash"), "stats_config_hash"
        )
        actual_stats_path = (
            Path(stats_path)
            if stats_path is not None
            else S9_CONFIG_DIR / "stats.toml"
        )
        if actual_stats_path.is_file():
            _require(
                sha256_file(actual_stats_path) == declared,
                "v2 stats_config_hash does not match the frozen stats config",
            )


def load_amendment_json(
    path: str | os.PathLike[str], *, missing_message: str | None = None
) -> dict[str, Any]:
    """Load a JSON amendment object, raising a typed missing/parse error."""
    amendment_path = Path(path)
    if not amendment_path.is_file():
        raise AmendmentMissingError(
            missing_message or f"required amendment is missing: {amendment_path}"
        )
    try:
        payload = json.loads(amendment_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AmendmentValidationError(
            f"invalid amendment JSON in {amendment_path}: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise AmendmentValidationError(
            f"amendment must be a JSON object: {amendment_path}"
        )
    return dict(payload)


def load_v1(
    path: str | os.PathLike[str] | None = None,
    *,
    spec_dir: str | os.PathLike[str] | None = None,
    stats_path: str | os.PathLike[str] | None = None,
) -> Amendment:
    """Load and validate approved v1."""
    if path is None:
        base = Path(spec_dir) if spec_dir is not None else SPEC_DIR
        path = base / AMENDMENT_V1_FILENAME
    amendment_path = Path(path)
    data = load_amendment_json(
        amendment_path,
        missing_message=(
            "approved v1 development amendment is missing: "
            f"{amendment_path}; no development run may start"
        ),
    )
    validate_v1(data, stats_path=stats_path)
    return Amendment(
        path=amendment_path,
        sha256=amendment_sha256(amendment_path),
        data=data,
        version=1,
    )


def load_v2(
    path: str | os.PathLike[str] | None = None,
    *,
    spec_dir: str | os.PathLike[str] | None = None,
    v1_sha256: str,
    stats_path: str | os.PathLike[str] | None = None,
) -> Amendment:
    """Load and validate approved v2 against the v1 ancestor hash."""
    if path is None:
        base = Path(spec_dir) if spec_dir is not None else SPEC_DIR
        path = base / AMENDMENT_V2_FILENAME
    amendment_path = Path(path)
    data = load_amendment_json(
        amendment_path,
        missing_message=(
            "approved v2 freeze amendment is missing: "
            f"{amendment_path}; no confirmatory run may start"
        ),
    )
    validate_v2(data, v1_sha256=v1_sha256, stats_path=stats_path)
    return Amendment(
        path=amendment_path,
        sha256=amendment_sha256(amendment_path),
        data=data,
        version=2,
    )


# Short aliases used by runner code.
require_v1 = load_v1
require_v2 = load_v2
validate_amendment_v1 = validate_v1
validate_amendment_v2 = validate_v2


def _lock_path(development_dir: str | os.PathLike[str]) -> Path:
    return Path(development_dir) / V1_LOCK_FILENAME


def _read_lock(path: Path) -> Mapping[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AmendmentMutationError(f"invalid v1 lock file {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise AmendmentMutationError(f"invalid v1 lock file {path}")
    return payload


def lock_v1(
    amendment: Amendment,
    *,
    run_id: str,
    development_dir: str | os.PathLike[str] = s9_paths.S9_DEVELOPMENT_DIR,
) -> Path:
    """Lock v1 to the first development run, or verify the existing lock."""
    if not run_id:
        raise AmendmentError("run_id is required to lock v1 for development")
    dev_dir = Path(development_dir)
    lock_path = _lock_path(dev_dir)
    existing = _read_lock(lock_path)
    if existing is not None:
        if existing.get("amendment_sha256") != amendment.sha256:
            raise AmendmentMutationError(
                "approved v1 changed after the first development run; "
                "the pre-registration is immutable"
            )
        return lock_path
    payload = {
        "amendment_path": str(amendment.path),
        "amendment_sha256": amendment.sha256,
        "amendment_version": 1,
        "first_development_run_id": run_id,
        "locked_utc": datetime.now(timezone.utc).isoformat(),
    }
    return s9_paths.atomic_write_json(
        lock_path,
        payload,
        role="development",
        development_root=dev_dir,
        overwrite=False,
    )


def assert_v1_unmodified(
    amendment: Amendment,
    *,
    development_dir: str | os.PathLike[str] = s9_paths.S9_DEVELOPMENT_DIR,
) -> bool:
    """Verify an existing v1 lock still matches the presented v1."""
    lock_path = _lock_path(development_dir)
    existing = _read_lock(lock_path)
    if existing is None:
        if has_development_run(development_dir):
            raise AmendmentMutationError(
                "development outputs exist but the v1 lock is missing; "
                "cannot prove the pre-registration is unchanged"
            )
        return True
    if existing.get("amendment_sha256") != amendment.sha256:
        raise AmendmentMutationError(
            "approved v1 changed after the first development run"
        )
    return True


def require_development_amendment(
    *,
    spec_dir: str | os.PathLike[str] | None = None,
    development_dir: str | os.PathLike[str] | None = None,
    v1_path: str | os.PathLike[str] | None = None,
    stats_path: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    lock: bool = False,
) -> Amendment:
    """Require approved/dated v1 before any development result write.

    Passing ``run_id`` (or ``lock=True``) records the v1 hash in the
    development lock. Later calls refuse a mutated v1. Read-only validation
    without a run id never creates a lock.
    """
    dev_dir = (
        Path(development_dir)
        if development_dir is not None
        else s9_paths.S9_DEVELOPMENT_DIR
    )
    amendment = load_v1(v1_path, spec_dir=spec_dir, stats_path=stats_path)
    assert_v1_unmodified(amendment, development_dir=dev_dir)
    if lock or run_id is not None:
        if not run_id:
            raise AmendmentError("lock=True requires a run_id")
        lock_v1(amendment, run_id=run_id, development_dir=dev_dir)
    return amendment


def validate_freeze_record(
    record: Mapping[str, Any],
    *,
    v2_sha256: str | None = None,
) -> None:
    """Validate the post-C freeze record; it never contains its own hash."""
    _require_mapping(record, "freeze_record")
    for field in REQUIRED_FREEZE_FIELDS:
        _require(field in record, f"freeze_record is missing {field!r}")
    _require(
        "freeze_record_sha256" not in record and "freeze_hash" not in record,
        "freeze_record may not contain its own hash",
    )
    _require_nonempty_string(
        record.get("selected_method_id"), "freeze_record.selected_method_id"
    )
    _require_nonempty_string(
        record.get("pseudocode_version"), "freeze_record.pseudocode_version"
    )
    commit = _require_nonempty_string(
        record.get("code_git_commit"), "freeze_record.code_git_commit"
    )
    _require(
        commit not in {"uncommitted", "unknown"} and bool(_GIT_COMMIT.fullmatch(commit)),
        "freeze_record.code_git_commit must be a real git commit",
    )
    _require_hex64(
        record.get("amendment_freeze_sha256"),
        "freeze_record.amendment_freeze_sha256",
    )
    if v2_sha256 is not None:
        _require(
            record.get("amendment_freeze_sha256") == v2_sha256,
            "freeze_record does not name the approved v2 hash",
            error=AmendmentMutationError,
        )
    _require_hash_mapping(record.get("config_hashes"), "config_hashes")
    _require_hash_mapping(record.get("method_code_hashes"), "method_code_hashes")
    _require_hash_mapping(
        record.get("analysis_script_hashes"), "analysis_script_hashes"
    )
    _approval_date(record.get("first_confirmatory_access_date"))


def load_freeze_record(
    path: str | os.PathLike[str],
    *,
    v2_sha256: str | None = None,
) -> dict[str, Any]:
    """Load and validate a freeze record."""
    freeze_path = Path(path)
    if not freeze_path.is_file():
        raise FreezeMissingError(
            f"R5 freeze record is missing: {freeze_path}; "
            "no confirmatory run may start"
        )
    data = load_amendment_json(freeze_path)
    validate_freeze_record(data, v2_sha256=v2_sha256)
    return data


def assert_freeze_matches_v2(
    record: Mapping[str, Any], v2_sha256: str
) -> bool:
    """Require the freeze record to name the approved v2 hash."""
    _require(
        record.get("amendment_freeze_sha256") == v2_sha256,
        "freeze record does not match the approved v2 amendment",
        error=AmendmentMutationError,
    )
    return True


def compute_freeze_fingerprint(record: Mapping[str, Any]) -> str:
    """Hash the frozen study identity used by post-access refusal."""
    payload = {
        key: record.get(key)
        for key in (
            "selected_method_id",
            "pseudocode_version",
            "amendment_freeze_sha256",
            "config_hashes",
            "method_code_hashes",
            "analysis_script_hashes",
            "exact_grid",
            "primary_family",
            "success_rule",
            "recovery_plan",
        )
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def freeze_record_sha256(path: str | os.PathLike[str]) -> str:
    """SHA-256 of the freeze-record file (stored only in later artifacts)."""
    return sha256_file(path)


def _resolve_freeze_path(
    v2_data: Mapping[str, Any],
    *,
    results_dir: Path,
    freeze_path: str | os.PathLike[str] | None,
) -> Path:
    if freeze_path is not None:
        return Path(freeze_path)
    declared = Path(str(v2_data["freeze_record_path"]))
    if declared.is_absolute():
        return declared
    if results_dir.resolve() == s9_paths.RESULTS_V4_DIR.resolve():
        if len(declared.parts) == 1:
            return results_dir / declared.name
        return s9_paths.REPO_ROOT / declared
    return results_dir / declared.name


def assert_v2_allows_confirmation(data: Mapping[str, Any]) -> bool:
    """Refuse every confirmatory path when v2 records a stop/pending state."""
    if data.get("all_zero_stop_rule_met") is True:
        raise AmendmentError(
            "all_zero_stop_rule_met=true: no candidate or fallback "
            "confirmatory run is allowed"
        )
    if data.get("novelty_decision") == "pending":
        raise AmendmentError(
            "novelty_decision is pending; record Saul's decision before freeze"
        )
    if data.get("confirmatory_allowed") is False:
        raise AmendmentError("v2 records confirmatory_allowed=false")
    if data.get("selection_path") == "candidate":
        mask = data.get("final_source_mask")
        mask_values = mask.get("sources") if isinstance(mask, Mapping) else mask
        if not mask_values:
            raise AmendmentError(
                "source-based candidate has no selected source; "
                "it cannot enter a confirmatory run"
            )
        if data.get("novelty_decision") not in {"proceed", "not_required"}:
            raise AmendmentError(
                "candidate novelty_decision must be proceed or not_required "
                "before confirmation"
            )
    return True


def require_confirmatory_amendment(
    *,
    spec_dir: str | os.PathLike[str] | None = None,
    results_dir: str | os.PathLike[str] | None = None,
    development_dir: str | os.PathLike[str] | None = None,
    v1_path: str | os.PathLike[str] | None = None,
    v2_path: str | os.PathLike[str] | None = None,
    freeze_path: str | os.PathLike[str] | None = None,
    access_path: str | os.PathLike[str] | None = None,
    stats_path: str | os.PathLike[str] | None = None,
    require_recovery_addendum: bool = True,
    recovery_addendum_refs: Sequence[tuple[str, str]] | None = None,
) -> AmendmentBundle:
    """Require v1 + addendum + approved v2 + matching freeze for protected access.

    A true all-zero stop, a pending novelty decision, or a source-based
    candidate with no selected source refuses every confirmatory path.

    Every final confirmatory run (static, exact, and recovery) also requires
    the active, approved, terminal recovery addendum named by v2 through
    ``active_recovery_addendum_path`` / ``active_recovery_addendum_sha256``.
    ``recovery_addendum_refs`` lets a caller declare which addendum it
    believes is active; any reference that differs from v2's is a mixed
    addendum and is refused. ``require_recovery_addendum=False`` exists only
    for tests of the v1/v2/freeze chain in isolation; the runner never passes
    it.
    """
    spec = Path(spec_dir) if spec_dir is not None else SPEC_DIR
    results = (
        Path(results_dir) if results_dir is not None else s9_paths.RESULTS_V4_DIR
    )
    dev_dir = (
        Path(development_dir)
        if development_dir is not None
        else s9_paths.S9_DEVELOPMENT_DIR
    )
    v1 = load_v1(v1_path, spec_dir=spec, stats_path=stats_path)
    assert_v1_unmodified(v1, development_dir=dev_dir)
    v2 = load_v2(
        v2_path,
        spec_dir=spec,
        v1_sha256=v1.sha256,
        stats_path=stats_path,
    )
    assert_v2_allows_confirmation(v2.data)

    addendum: Amendment | None = None
    if require_recovery_addendum:
        addendum = _require_addendum_named_by_v2(
            v2.data,
            v1_sha256=v1.sha256,
            spec_dir=spec,
            refs=recovery_addendum_refs,
        )

    resolved_freeze_path = _resolve_freeze_path(
        v2.data, results_dir=results, freeze_path=freeze_path
    )
    freeze = load_freeze_record(resolved_freeze_path, v2_sha256=v2.sha256)
    freeze_hash = freeze_record_sha256(resolved_freeze_path)

    resolved_access_path = (
        Path(access_path)
        if access_path is not None
        else results / CONFIRMATORY_ACCESS_FILENAME
    )
    if resolved_access_path.is_file():
        access = load_amendment_json(resolved_access_path)
        if access.get("freeze_record_sha256") != freeze_hash:
            raise AmendmentMutationError(
                "freeze record changed after confirmatory access; "
                "a new amendment and fresh seed range are required"
            )

    return AmendmentBundle(
        v1=v1,
        v2=v2,
        freeze_record=freeze,
        freeze_record_path=resolved_freeze_path,
        freeze_record_sha256=freeze_hash,
        recovery_addendum=addendum,
    )


def assert_config_matches_amendment(
    config: Any,
    amendment: Amendment | Mapping[str, Any],
    *,
    role: str | None = None,
    output_dir: str | os.PathLike[str] | None = None,
) -> bool:
    """Refuse a config whose seeds, output root, family, or stats differ v1.

    ``config`` may be an ``S9Config`` or a mapping with ``seeds``,
    ``seed_role``/``role``, ``config_ids``, ``stats_sha256``, and optionally
    ``output_dir``/``output_root``.
    """
    data = amendment.data if isinstance(amendment, Amendment) else amendment
    if isinstance(config, Mapping):
        seeds = config.get("seeds")
        config_role = role or config.get("seed_role") or config.get("role")
        config_ids = config.get("config_ids")
        if config_ids is None and config.get("config_id") is not None:
            config_ids = (config.get("config_id"),)
        stats_sha = config.get("stats_sha256") or config.get("stats_config_sha256")
        config_output = (
            output_dir
            if output_dir is not None
            else config.get("output_dir")
            or config.get("output_root")
            or config.get("output_directory")
        )
        raw_config: Mapping[str, Any] = config
    else:
        seeds = getattr(config, "seeds", None)
        config_role = role or getattr(config, "seed_role", None)
        config_ids = getattr(config, "config_ids", None)
        stats_sha = getattr(config, "stats_sha256", None)
        config_output = output_dir
        raw_value = getattr(config, "raw", {})
        raw_config = raw_value if isinstance(raw_value, Mapping) else {}
        if config_output is None:
            config_output = (
                raw_config.get("output_dir")
                or raw_config.get("output_root")
                or raw_config.get("output_directory")
            )
        if stats_sha is None:
            stats_sha = raw_config.get("stats_config_sha256") or raw_config.get(
                "stats_config_hash"
            )

    if config_role is None or seeds is None:
        raise AmendmentError("config must declare an explicit seed role and list")
    role_name = canonical_role(config_role)
    field = f"{role_name}_seeds"
    if field not in data:
        raise AmendmentError(f"v1 is missing {field}")
    expected_seeds = expand_seed_spec(data[field], field=field)
    tuning_ids = set(S9R_COMPETITOR_TUNING_CONFIG_IDS)
    if config_ids and set(config_ids) <= tuning_ids:
        # S9R_TUNE_p030 is the pre-registered 1300-1309 subset of v1's
        # development seeds; it may be neither wider nor different.
        _require(
            role_name == "development"
            and tuple(seeds) == tuple(ROLLING_TUNING_SEEDS)
            and set(seeds) <= set(expected_seeds),
            "S9R_TUNE_p030 must use exactly development seeds 1300-1309",
            error=AmendmentError,
        )
    elif tuple(seeds) != tuple(expected_seeds):
        raise AmendmentError(
            f"config seed list differs from the approved {field} list"
        )

    if config_output is not None:
        expected_root = (
            "evaluation/s9_development"
            if role_name == "development"
            else "evaluation/results_v4"
        )
        actual_root = _normalise_repo_relative(config_output, "config output_dir")
        if actual_root != expected_root:
            raise AmendmentError(
                f"config output root {actual_root!r} differs from v1 "
                f"{expected_root!r}"
            )

    if stats_sha is not None:
        if stats_sha != data.get("stats_config_hash"):
            raise AmendmentError("config statistics hash differs from v1")

    if config_ids:
        ids = tuple(config_ids)
        primary_ids = {"S9C_STATIC_500x10", "S9C_STATIC_250x25"}
        family = data.get("primary_family", {})
        if primary_ids.intersection(ids):
            if not isinstance(family, Mapping) or family.get("configs") != [
                "S9C_STATIC_500x10",
                "S9C_STATIC_250x25",
            ]:
                raise AmendmentError(
                    "primary config ids do not match v1 primary_family"
                )
            family_override = raw_config.get("primary_family")
            if family_override is not None and family_override != family:
                raise AmendmentError("config primary_family differs from v1")
            family_id_override = raw_config.get("family_id")
            if family_id_override is not None and family_id_override != family.get(
                "family_id"
            ):
                raise AmendmentError(
                    "config family_id differs from v1 primary_family"
                )
    return True


validate_config_against_amendment = assert_config_matches_amendment


# ---------------------------------------------------------------------------
# Append-only development log
# ---------------------------------------------------------------------------
def _development_log_path(
    path: str | os.PathLike[str] | None,
) -> Path:
    return (
        Path(path)
        if path is not None
        else s9_paths.S9_DEVELOPMENT_DIR / DEVELOPMENT_LOG_FILENAME
    )


def _format_seed_range(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) == 2
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        lo, hi = int(value[0]), int(value[1])
        if hi < lo:
            raise DevelopmentLogError("seed_range stop is below start")
        return f"{lo}-{hi}"
    seeds = expand_seed_spec(value, field="seed_range")
    if not seeds:
        return ""
    if len(seeds) > 1 and tuple(seeds) == tuple(
        range(min(seeds), max(seeds) + 1)
    ):
        return f"{min(seeds)}-{max(seeds)}"
    return ",".join(str(seed) for seed in seeds)


def _authorize_development_log_path(path: Path) -> Path:
    resolved = s9_paths.resolve_path(path)
    s9_paths.assert_not_v3_results(resolved)
    if s9_paths.is_within(resolved, s9_paths.S9_DEVELOPMENT_DIR):
        return s9_paths.assert_output_path(resolved, role="development")
    # Tests and read-only audits may use a temporary log path. It still may
    # not be a v3 results path, and it must be named development_log.csv.
    if resolved.name != DEVELOPMENT_LOG_FILENAME:
        raise DevelopmentLogError(
            f"development log must be named {DEVELOPMENT_LOG_FILENAME}: {resolved}"
        )
    return resolved


def append_development_log(
    entry: Mapping[str, Any] | None = None,
    *,
    path: str | os.PathLike[str] | None = None,
    timestamp_utc: str | None = None,
    run_id: str | None = None,
    stage: str | None = None,
    method_id: str | None = None,
    method_version: str | None = None,
    config_id: str | None = None,
    seed_range: Any = None,
    result_file: str | None = None,
    source_file_inspected: str | None = None,
    outcome: str | None = None,
    failure_or_null_summary: str | None = None,
    notes: str | None = None,
) -> Path:
    """Append one development-log row, creating the header only once.

    Unsuccessful, null, and failed variants use the same call as successful
    ones; ``outcome`` is required and ``failure_or_null_summary`` records the
    reason. A read-only v3 result inspection uses ``stage=v3_evidence`` and
    must name ``source_file_inspected``.
    """
    log_path = _authorize_development_log_path(_development_log_path(path))
    values: dict[str, Any] = dict(entry or {})
    supplied = {
        "timestamp_utc": timestamp_utc,
        "run_id": run_id,
        "stage": stage,
        "method_id": method_id,
        "method_version": method_version,
        "config_id": config_id,
        "seed_range": seed_range,
        "result_file": result_file,
        "source_file_inspected": source_file_inspected,
        "outcome": outcome,
        "failure_or_null_summary": failure_or_null_summary,
        "notes": notes,
    }
    for key, value_ in supplied.items():
        if value_ is not None:
            values[key] = value_

    unknown = set(values) - set(DEVELOPMENT_LOG_COLUMNS)
    if unknown:
        raise DevelopmentLogError(
            f"unknown development-log fields: {sorted(unknown)}"
        )
    for required in ("run_id", "stage", "method_id", "config_id", "outcome"):
        if not isinstance(values.get(required), str) or not values[required].strip():
            raise DevelopmentLogError(
                f"development-log field {required!r} is required"
            )
    if values["stage"] == "v3_evidence":
        if not values.get("source_file_inspected"):
            raise DevelopmentLogError(
                "stage=v3_evidence requires source_file_inspected"
            )
    values["seed_range"] = _format_seed_range(values.get("seed_range"))
    values.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
    for column in DEVELOPMENT_LOG_COLUMNS:
        values.setdefault(column, "")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    if not write_header:
        with log_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            try:
                header = tuple(next(reader))
            except StopIteration:
                header = ()
        if header != DEVELOPMENT_LOG_COLUMNS:
            raise DevelopmentLogError(
                f"existing development log has a different schema: {log_path}"
            )

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(DEVELOPMENT_LOG_COLUMNS),
        extrasaction="raise",
        lineterminator="\n",
    )
    if write_header:
        writer.writeheader()
    writer.writerow({column: values[column] for column in DEVELOPMENT_LOG_COLUMNS})
    with log_path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(buffer.getvalue())
        handle.flush()
        os.fsync(handle.fileno())
    return log_path


def read_development_log(
    path: str | os.PathLike[str] | None = None,
) -> list[dict[str, str]]:
    """Read the development log, refusing a changed schema."""
    log_path = _development_log_path(path)
    if not log_path.is_file():
        return []
    with log_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != DEVELOPMENT_LOG_COLUMNS:
            raise DevelopmentLogError(
                f"development log schema mismatch: {log_path}"
            )
        return [dict(row) for row in reader]


def has_development_run(
    development_dir: str | os.PathLike[str] = s9_paths.S9_DEVELOPMENT_DIR,
) -> bool:
    """True when a non-v3-evidence development run/log entry already exists."""
    dev_dir = Path(development_dir)
    runs_dir = dev_dir / s9_paths.RUNS_DIRNAME
    if runs_dir.is_dir() and any(runs_dir.iterdir()):
        return True
    log_path = dev_dir / DEVELOPMENT_LOG_FILENAME
    if log_path.is_file():
        try:
            rows = read_development_log(log_path)
        except DevelopmentLogError:
            return True
        return any(row.get("stage") != "v3_evidence" for row in rows)
    return False


def load_amendment(
    path: str | os.PathLike[str],
    *,
    v1_sha256: str | None = None,
    stats_path: str | os.PathLike[str] | None = None,
) -> Amendment:
    """Load either amendment version and validate it.

    v2 requires the caller to supply the approved v1 hash so its parent link
    can be verified; v1 is self-contained.
    """
    amendment_path = Path(path)
    data = load_amendment_json(amendment_path)
    version = data.get("amendment_version")
    if version == 1:
        validate_v1(data, stats_path=stats_path)
    elif version == 2:
        if v1_sha256 is None:
            raise AmendmentError(
                "loading v2 requires the approved v1 SHA-256 parent hash"
            )
        validate_v2(data, v1_sha256=v1_sha256, stats_path=stats_path)
    else:
        raise AmendmentValidationError(
            f"unknown amendment_version in {amendment_path}: {version!r}"
        )
    return Amendment(
        path=amendment_path,
        sha256=amendment_sha256(amendment_path),
        data=data,
        version=int(version),
    )


# Compatibility aliases for callers that prefer explicit validation names.
load_and_validate_v1 = load_v1
load_and_validate_v2 = load_v2
require_amendment_v1 = load_v1
require_amendment_v2 = load_v2
write_development_log = append_development_log


# ---------------------------------------------------------------------------
# Recovery-competitor addendum (R1.11-R1.15, R11.16-R11.26)
# ---------------------------------------------------------------------------
# The addendum supplements v1; it never edits it. A draft (any status other
# than "approved") can be read and structurally validated but authorizes
# nothing: every guard below that authorizes a run refuses it before any write.
RECOVERY_ADDENDUM_FILENAME = "amendment_recovery.json"
RECOVERY_ADDENDUM_PATH = SPEC_DIR / RECOVERY_ADDENDUM_FILENAME
ROLLING_SELECTION_FILENAME = "rolling_selection.json"
RECOVERY_ADDENDUM_TYPE = "recovery_competitor_addendum"
RECOVERY_SUPPLEMENT_STATEMENT = "supplements, and does not replace, amendment.json"
_ADDENDUM_FILENAME_RE = re.compile(r"^amendment_recovery(?:_v(\d+))?\.json$")
_SEED_RANGE_RE = re.compile(r"^(\d+)-(\d+)$")

REQUIRED_RECOVERY_ADDENDUM_FIELDS = (
    "amendment_type",
    "amendment_version",
    "status",
    "approved_by",
    "approval_date",
    "parent_amendment_path",
    "parent_amendment_sha256",
    "supersedes_path",
    "supersedes_sha256",
    "active",
    "supplement_statement",
    "competitor_methods",
    "development_to_final_id_map",
    "development_selection_record",
    "parameter_selection",
    "families",
    "recovery_config_ids",
    "recovery_config_sha256",
    "recovery_output_ids",
    "recovery_output_dirs",
    "analysis_version",
)
REQUIRED_COMPETITOR_FIELDS = (
    "development_method_id",
    "final_method_id",
    "mechanism_class",
    "mechanism_definition",
    "development_time_zero_method_id",
    "development_time_zero_static_target",
    "final_time_zero_static_id",
    "development_selection_record_path",
    "development_selection_record_sha256",
    "direct_effect",
    "arrival_behavior",
    "cancellation_behavior",
    "objective",
    "kickoff_frozen_rule",
    "feasibility_rule",
    "donor_rule",
    "parameters",
    "runtime_timeout_rule",
    "method_role",
    "donor_audit",
    "required_regression_tests",
)
_RECOVERY_CONFIG_GROUPS = {
    "development": S9R_COMPETITOR_DEV_CONFIG_IDS,
    "rolling_tuning": S9R_COMPETITOR_TUNING_CONFIG_IDS,
    "final": S9R_COMPETITOR_FINAL_CONFIG_IDS,
}
_ROLLING_SELECTION_FIELDS = (
    "selected_h_minutes",
    "selected_delta_minutes",
    "grid_runs",
    "tuning_config_id",
    "tuning_config_sha256",
    "selection_metric",
    "tie_break",
    "grid_eligibility",
    "selected_constants_sha256",
    "development_selection_record_path",
    "development_selection_record_sha256",
    "utc_timestamp",
    "development_report_path",
)


def recovery_addendum_filename(version: int) -> str:
    """``amendment_recovery.json`` for version 1, ``_v{n}`` for later ones."""
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise AmendmentValidationError("addendum version must be an integer >= 1")
    if version == 1:
        return RECOVERY_ADDENDUM_FILENAME
    return f"amendment_recovery_v{version}.json"


def rolling_constants_sha256(selected_h_minutes: int, selected_delta_minutes: int) -> str:
    """Canonical digest of the selected rolling constants.

    The module constants ``SELECTED_H_MINUTES`` / ``SELECTED_DELTA_MINUTES``
    and ``rolling_selection.json`` must both hash to this value.
    """
    payload = json.dumps(
        {
            "SELECTED_DELTA_MINUTES": selected_delta_minutes,
            "SELECTED_H_MINUTES": selected_h_minutes,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _repo_file(relative: str) -> Path:
    return s9_paths.REPO_ROOT / relative


def _parse_seed_range(value: Any, field: str) -> tuple[int, int]:
    match = _SEED_RANGE_RE.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise AmendmentValidationError(f"{field} must be a 'first-last' seed range")
    return int(match.group(1)), int(match.group(2))


def _validate_competitor_methods(data: Mapping[str, Any], *, approved: bool) -> list[Mapping[str, Any]]:
    entries = data.get("competitor_methods")
    _require(
        isinstance(entries, Sequence)
        and not isinstance(entries, (str, bytes, bytearray)),
        "competitor_methods must be a list",
    )
    entries = list(entries)
    required = list(RECOVERY_COMPETITOR_CLASSES)
    classes = [
        entry.get("mechanism_class") if isinstance(entry, Mapping) else None
        for entry in entries
    ]
    optional = ["Ramjattan"] if classes[len(required):] == ["Ramjattan"] else []
    _require(
        classes == required + optional,
        "competitor_methods must be LQ-Greedy, CPSAT, Rolling in canonical "
        "order (plus Ramjattan only when a verified source is recorded)",
    )
    record = _require_mapping(
        data.get("development_selection_record"), "development_selection_record"
    )
    record_sha = _require_hex64(
        record.get("sha256"), "development_selection_record.sha256"
    )
    record_path = _require_nonempty_string(
        record.get("path"), "development_selection_record.path"
    )
    for entry in entries:
        _require_mapping(entry, "competitor_methods entry")
        name = entry["mechanism_class"]
        for field in REQUIRED_COMPETITOR_FIELDS:
            _require(field in entry, f"competitor {name} is missing {field!r}")
        _require(
            entry["final_method_id"] == f"S9-Recovery-{name}"
            and entry["development_method_id"] == f"S9D-Recovery-{name}",
            f"competitor {name} must use canonical S9D-/S9- Recovery ids",
        )
        _require(
            entry["final_time_zero_static_id"] == "S9-Static-Main",
            f"competitor {name} final_time_zero_static_id must be S9-Static-Main",
        )
        _require(
            entry["development_time_zero_method_id"]
            == record.get("method_id")
            and entry["development_time_zero_static_target"]
            == record.get("static_target"),
            f"competitor {name} development time-zero fields must match "
            "development_selection_record",
        )
        _require(
            entry["development_selection_record_path"] == record_path
            and entry["development_selection_record_sha256"] == record_sha,
            f"competitor {name} selection-record binding differs from the "
            "addendum record",
        )
        _require(
            entry["direct_effect"] == "BaselineHandler(B3)",
            f"competitor {name} direct_effect must be BaselineHandler(B3)",
        )
        _require(
            entry["method_role"] == "mechanism_competitor",
            f"competitor {name} method_role must be mechanism_competitor",
        )
        _require(
            entry["donor_audit"] in {"applicable", "not_applicable"},
            f"competitor {name} donor_audit must be applicable or not_applicable",
        )
        _require_mapping(entry["parameters"], f"competitor {name} parameters")
        for field in (
            "mechanism_definition",
            "arrival_behavior",
            "cancellation_behavior",
            "objective",
            "kickoff_frozen_rule",
            "feasibility_rule",
            "donor_rule",
            "runtime_timeout_rule",
        ):
            _require_nonempty_string(entry[field], f"competitor {name} {field}")
        tests = entry["required_regression_tests"]
        _require(
            isinstance(tests, list)
            and bool(tests)
            and all(isinstance(t, str) and t for t in tests),
            f"competitor {name} required_regression_tests must be a non-empty list",
        )
        if name == "LQ-Greedy":
            _require(
                entry["parameters"] == {},
                "LQ-Greedy has no tunable parameter (parameters must be {})",
            )
        if name == "CPSAT":
            params = entry["parameters"]
            for key in (
                "cpsat_max_time_s",
                "cpsat_max_deterministic_time",
                "cpsat_num_workers",
                "cpsat_interleave_search",
                "cost_scale",
                "solver_seed_behavior",
                "parent_config_path",
            ):
                _require(key in params, f"CPSAT parameters must record {key!r}")
            _require_hex64(
                params.get("parent_config_sha256"), "CPSAT parent_config_sha256"
            )
            _require(
                params.get("independently_tuned_solver_limit") is False,
                "CPSAT may not introduce an independently tuned solver limit",
            )
        if name == "Rolling":
            grid = entry.get("parameter_selection_grid")
            _require(
                isinstance(grid, Mapping)
                and list(grid.get("rolling_grid_method_ids", ()))
                == list(ROLLING_GRID_METHOD_IDS)
                and list(grid.get("H_minutes", ())) == list(ROLLING_H_MINUTES)
                and list(grid.get("Delta_minutes", ())) == list(ROLLING_DELTA_MINUTES),
                "Rolling must record the nine fixed-H/Delta grid ids and both "
                "grids, not a pre-selected pair",
            )
        if name == "Ramjattan":
            _require_nonempty_string(
                entry.get("source_register_entry"), "Ramjattan source_register_entry"
            )
            _require_nonempty_string(entry.get("source_doi"), "Ramjattan source_doi")
    return entries


def _expected_pairs(entries: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    return [["S9-Recovery-Main", entry["final_method_id"]] for entry in entries]


def validate_recovery_addendum_structure(
    data: Mapping[str, Any], *, v1_sha256: str
) -> None:
    """Structural schema check shared by drafts and approved addenda.

    This never authorizes anything. ``validate_recovery_addendum`` adds the
    approval requirements and is what every run guard calls.
    """
    _require_mapping(data, "recovery addendum")
    for field in REQUIRED_RECOVERY_ADDENDUM_FIELDS:
        _require(field in data, f"recovery addendum is missing {field!r}")
    _require(
        data["amendment_type"] == RECOVERY_ADDENDUM_TYPE,
        f"amendment_type must be {RECOVERY_ADDENDUM_TYPE!r}",
    )
    version = data["amendment_version"]
    _require(
        isinstance(version, int) and not isinstance(version, bool) and version >= 1,
        "amendment_version must be an integer >= 1",
    )
    _require_nonempty_string(data["status"], "status")
    _require(isinstance(data["active"], bool), "active must be a boolean")
    _require(
        data["supplement_statement"] == RECOVERY_SUPPLEMENT_STATEMENT,
        "supplement_statement must state that the addendum supplements v1",
    )
    _require(
        data["parent_amendment_sha256"] == _require_hex64(
            v1_sha256, "v1_sha256"
        ),
        "parent_amendment_sha256 does not match the approved v1 file hash",
        error=AmendmentMutationError,
    )
    _require_nonempty_string(data["parent_amendment_path"], "parent_amendment_path")
    if version == 1:
        _require(
            data["supersedes_path"] is None and data["supersedes_sha256"] is None,
            "the initial addendum may not supersede another",
        )
    else:
        _require_nonempty_string(data["supersedes_path"], "supersedes_path")
        _require_hex64(data["supersedes_sha256"], "supersedes_sha256")
    _require_nonempty_string(data["analysis_version"], "analysis_version")

    entries = _validate_competitor_methods(data, approved=data["status"] == "approved")
    excluded = data.get("excluded_competitor_classes", [])
    _require(isinstance(excluded, list), "excluded_competitor_classes must be a list")
    if not any(e.get("mechanism_class") == "Ramjattan" for e in entries):
        _require(
            any(
                isinstance(item, Mapping)
                and item.get("class") == "Ramjattan"
                and item.get("status") == "excluded_unverified"
                for item in excluded
            ),
            "the Ramjattan class must be recorded as excluded_unverified "
            "unless a verified competitor entry exists",
        )

    mapping = _require_mapping(
        data["development_to_final_id_map"], "development_to_final_id_map"
    )
    for dev_id, final_id in mapping.items():
        _require(
            isinstance(dev_id, str)
            and dev_id.startswith("S9D-Recovery-")
            and final_id == "S9-Recovery-" + dev_id[len("S9D-Recovery-"):],
            f"invalid development-to-final id mapping {dev_id!r}: {final_id!r}",
        )
    for entry in entries:
        _require(
            mapping.get(entry["development_method_id"]) == entry["final_method_id"],
            f"development_to_final_id_map must map {entry['development_method_id']}",
        )

    record = _require_mapping(
        data["development_selection_record"], "development_selection_record"
    )
    record_file = _repo_file(
        _normalise_repo_relative(record.get("path"), "development_selection_record.path")
    )
    if record_file.is_file():
        _require(
            sha256_file(record_file) == record.get("sha256"),
            "development selection record changed after it was bound",
            error=AmendmentMutationError,
        )
    elif data["status"] == "approved":
        raise AmendmentMissingError(
            f"development selection record is missing: {record_file}"
        )

    selection = _require_mapping(data["parameter_selection"], "parameter_selection")
    _require(
        selection.get("development_method_id") == "S9D-Recovery-Rolling"
        and selection.get("tuning_config_id") == "S9R_TUNE_p030"
        and list(selection.get("rolling_grid_method_ids", ()))
        == list(ROLLING_GRID_METHOD_IDS)
        and selection.get("cancel_prob") == 0.30
        and list(selection.get("H_minutes", ())) == list(ROLLING_H_MINUTES)
        and list(selection.get("Delta_minutes", ())) == list(ROLLING_DELTA_MINUTES),
        "parameter_selection must record the S9D rolling id, S9R_TUNE_p030, "
        "the nine grid ids, p=0.30, and both grids",
    )
    first, last = _parse_seed_range(
        selection.get("development_seed_subset"),
        "parameter_selection.development_seed_subset",
    )
    _require(
        (first, last) == (ROLLING_TUNING_SEEDS[0], ROLLING_TUNING_SEEDS[-1]),
        "rolling parameter selection may use only seeds 1300-1309",
    )
    _require(
        selection.get("selection_metric") == "mean_per_seed_recovery_rate"
        and list(selection.get("tie_break", ()))
        == ["lower mean runtime_s", "smaller H", "smaller Delta"],
        "parameter_selection must name the metric and the deterministic tie-break",
    )
    _require(
        selection.get("pre_selection_allowed_config_ids") == ["S9R_TUNE_p030"]
        and selection.get("full_development_requires_selection_artifact") is True,
        "S9R_TUNE_p030 must be the only config allowed before rolling selection",
    )
    artifact = _require_mapping(
        selection.get("rolling_selection_artifact"), "rolling_selection_artifact"
    )
    _require(
        list(artifact.get("required_fields", ())) == list(_ROLLING_SELECTION_FIELDS),
        "rolling_selection_artifact must list the literal required fields",
    )
    for field in ("eligibility_rule", "all_ineligible_rule", "final_evaluation_plan"):
        _require_nonempty_string(selection.get(field), f"parameter_selection.{field}")
    _require_mapping(
        selection.get("module_constant_binding"), "module_constant_binding"
    )

    families = _require_mapping(data["families"], "families")
    _require(
        list(families) == ["S9_RECOVERY_MECHANISM", "S9_RECOVERY_RUNTIME"],
        "families must hold exactly S9_RECOVERY_MECHANISM and S9_RECOVERY_RUNTIME",
    )
    pairs = _expected_pairs(entries)
    for family_id, metric in (
        ("S9_RECOVERY_MECHANISM", "recovery_rate"),
        ("S9_RECOVERY_RUNTIME", "runtime_s"),
    ):
        family = _require_mapping(families[family_id], family_id)
        _require(
            family.get("config_id") == "S9R_FINAL_p030"
            and family.get("metric") == metric
            and family.get("probability") == 0.30,
            f"{family_id} must use S9R_FINAL_p030 at p=0.30 on {metric}",
        )
        _require(
            family.get("ordered_pairs") == pairs,
            f"{family_id} ordered_pairs must be the exact final-id pair list",
        )
        _require_nonempty_string(
            family.get("pair_success_rule"), f"{family_id}.pair_success_rule"
        )
    _require_nonempty_string(
        families["S9_RECOVERY_MECHANISM"].get("family_success_rule"),
        "S9_RECOVERY_MECHANISM.family_success_rule",
    )

    config_ids = _require_mapping(data["recovery_config_ids"], "recovery_config_ids")
    _require(
        {key: tuple(value) for key, value in config_ids.items()}
        == _RECOVERY_CONFIG_GROUPS,
        "recovery_config_ids must list the development, rolling_tuning, and "
        "final competitor config ids",
    )
    config_hashes = _require_mapping(
        data["recovery_config_sha256"], "recovery_config_sha256"
    )
    paths = _require_mapping(
        data.get("recovery_config_paths"), "recovery_config_paths"
    )
    _require(
        set(paths) == set(_RECOVERY_CONFIG_GROUPS)
        and set(config_hashes) == set(paths.values()),
        "recovery_config_sha256 must have exactly one entry per config path",
    )
    for path_key, digest in config_hashes.items():
        _require(
            digest is None or (isinstance(digest, str) and _HEX64.fullmatch(digest)),
            f"recovery_config_sha256[{path_key!r}] must be null (draft) or SHA-256",
        )
    output_dirs = _require_mapping(data["recovery_output_dirs"], "recovery_output_dirs")
    _require(
        output_dirs.get("development") == "evaluation/s9_development"
        and output_dirs.get("final") == "evaluation/results_v4",
        "recovery_output_dirs must be evaluation/s9_development and "
        "evaluation/results_v4",
    )
    output_ids = _require_mapping(data["recovery_output_ids"], "recovery_output_ids")
    _require(
        set(output_ids) == {"development", "final"}
        and list(output_ids["final"]) == list(S9R_COMPETITOR_FINAL_CONFIG_IDS),
        "recovery_output_ids must name the development and final output ids",
    )
    # No tuning or evidence seed from the protected confirmatory/recovery ranges.
    _require(
        "1400" not in json.dumps(selection) and "1500" not in json.dumps(selection),
        "parameter_selection may not reference seeds 1400 or above",
    )


def validate_recovery_addendum(data: Mapping[str, Any], *, v1_sha256: str) -> None:
    """Full validation: structure plus the approval requirements.

    A draft (status other than ``approved``) is refused here, so it cannot
    authorize any dependent run.
    """
    status = data.get("status") if isinstance(data, Mapping) else None
    _require(
        status == "approved",
        f"recovery addendum status is {status!r}, not 'approved': a draft "
        "refuses every dependent run",
    )
    validate_recovery_addendum_structure(data, v1_sha256=v1_sha256)
    _require(
        data.get("approved_by") == EXPECTED_APPROVER,
        f"approved_by must be {EXPECTED_APPROVER!r}",
    )
    _approval_date(data.get("approval_date"))
    _require(data.get("active") is True, "an approved addendum must be active=true")
    for path_key, digest in data["recovery_config_sha256"].items():
        _require_hex64(digest, f"recovery_config_sha256[{path_key!r}]")


def load_recovery_addendum_draft(
    path: str | os.PathLike[str] | None = None, *, v1_sha256: str
) -> Amendment:
    """Read and structurally validate a draft. The result authorizes nothing."""
    addendum_path = Path(path) if path is not None else RECOVERY_ADDENDUM_PATH
    data = load_amendment_json(addendum_path)
    validate_recovery_addendum_structure(data, v1_sha256=v1_sha256)
    return Amendment(
        path=addendum_path,
        sha256=amendment_sha256(addendum_path),
        data=data,
        version=int(data["amendment_version"]),
    )


def _resolve_recovery_chain(
    spec_dir: Path, *, v1_sha256: str
) -> list[Amendment]:
    """Approved addenda in ``spec_dir`` ordered by version, chain-verified."""
    approved: list[Amendment] = []
    if spec_dir.is_dir():
        for candidate in sorted(spec_dir.iterdir()):
            match = _ADDENDUM_FILENAME_RE.fullmatch(candidate.name)
            if match is None:
                continue
            data = load_amendment_json(candidate)
            if data.get("status") != "approved":
                continue  # drafts are never members of the chain
            validate_recovery_addendum(data, v1_sha256=v1_sha256)
            version = int(match.group(1) or 1)
            _require(
                data["amendment_version"] == version,
                f"{candidate.name} declares amendment_version "
                f"{data['amendment_version']}, expected {version}",
            )
            approved.append(
                Amendment(
                    path=candidate,
                    sha256=amendment_sha256(candidate),
                    data=data,
                    version=version,
                )
            )
    approved.sort(key=lambda item: item.version)
    for index, item in enumerate(approved):
        _require(
            item.version == index + 1,
            "recovery addendum versions must be contiguous from 1; "
            f"found {[a.version for a in approved]}",
        )
        if index == 0:
            continue
        previous = approved[index - 1]
        _require(
            item.data["supersedes_sha256"] == previous.sha256
            and Path(str(item.data["supersedes_path"])).name == previous.path.name,
            f"{item.path.name} does not name the exact prior addendum "
            f"{previous.path.name} and hash",
            error=AmendmentMutationError,
        )
    return approved


def assert_single_addendum(refs: Sequence[tuple[str, str]]) -> tuple[str, str]:
    """Exactly one addendum path and hash per run; mixing is refused."""
    _require(len(refs) > 0, "the run names no recovery addendum", error=AmendmentMissingError)
    cleaned: list[tuple[str, str]] = []
    for ref in refs:
        _require(
            isinstance(ref, tuple) and len(ref) == 2,
            "an addendum reference must be a (path, sha256) pair",
        )
        path_text, digest = ref
        _require_nonempty_string(path_text, "recovery addendum path")
        _require_hex64(digest, "recovery addendum sha256")
        cleaned.append((Path(path_text).name, digest))
    _require(
        len(set(cleaned)) == 1,
        f"the run mixes recovery addenda: {sorted(set(cleaned))}",
    )
    return refs[0]


def require_recovery_addendum(
    *,
    v1_sha256: str,
    addendum_path: str | os.PathLike[str] | None,
    addendum_sha256: str | None,
    spec_dir: str | os.PathLike[str] | None = None,
) -> Amendment:
    """Return the approved, unmutated, terminal addendum a run names.

    Refuses (before any write) a missing path or hash, a missing file, a
    draft or otherwise unapproved status, a hash mismatch, a broken
    supersession chain, and a non-terminal member of the chain.
    """
    _require(
        bool(addendum_path) and bool(addendum_sha256),
        "a run must name exactly one recovery addendum path and SHA-256",
        error=AmendmentMissingError,
    )
    _require_hex64(addendum_sha256, "recovery addendum sha256")
    base = Path(spec_dir) if spec_dir is not None else SPEC_DIR
    name = Path(str(addendum_path)).name
    _require(
        _ADDENDUM_FILENAME_RE.fullmatch(name) is not None,
        f"{name!r} is not a recovery addendum file name",
    )
    path = base / name
    data = load_amendment_json(
        path,
        missing_message=f"required recovery addendum is missing: {path}",
    )
    validate_recovery_addendum(data, v1_sha256=v1_sha256)
    actual = amendment_sha256(path)
    _require(
        actual == addendum_sha256,
        "recovery addendum SHA-256 differs from the hash the run named "
        "(the approved file was mutated or the wrong file was named)",
        error=AmendmentMutationError,
    )
    chain = _resolve_recovery_chain(base, v1_sha256=v1_sha256)
    _require(
        bool(chain) and chain[-1].sha256 == actual,
        f"{name} is not the terminal member of the recovery addendum chain; "
        "name the active superseding addendum",
    )
    return chain[-1]


def _require_addendum_named_by_v2(
    v2_data: Mapping[str, Any],
    *,
    v1_sha256: str,
    spec_dir: Path,
    refs: Sequence[tuple[str, str]] | None,
) -> Amendment:
    path_text = v2_data.get("active_recovery_addendum_path")
    digest = v2_data.get("active_recovery_addendum_sha256")
    _require(
        isinstance(path_text, str) and bool(path_text) and isinstance(digest, str),
        "v2 does not name the active recovery addendum "
        "(active_recovery_addendum_path/sha256); every final confirmatory run "
        "requires it",
        error=AmendmentMissingError,
    )
    assert_single_addendum([(path_text, digest), *(refs or ())])
    return require_recovery_addendum(
        v1_sha256=v1_sha256,
        addendum_path=path_text,
        addendum_sha256=digest,
        spec_dir=spec_dir,
    )


def require_competitor_development_amendment(
    *,
    addendum_path: str | os.PathLike[str] | None,
    addendum_sha256: str | None,
    addendum_refs: Sequence[tuple[str, str]] | None = None,
    spec_dir: str | os.PathLike[str] | None = None,
    development_dir: str | os.PathLike[str] | None = None,
    v1_path: str | os.PathLike[str] | None = None,
    stats_path: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    lock: bool = False,
) -> tuple[Amendment, Amendment]:
    """Approved v1 plus exactly one approved terminal addendum.

    The addendum is validated first, so a refusal happens before the v1 lock
    or any other write. Returns ``(v1, addendum)``.
    """
    spec = Path(spec_dir) if spec_dir is not None else SPEC_DIR
    v1 = load_v1(v1_path, spec_dir=spec, stats_path=stats_path)
    refs = [(str(addendum_path or ""), str(addendum_sha256 or "")), *(addendum_refs or ())]
    _require(
        bool(addendum_path) and bool(addendum_sha256),
        "a competitor development run must name one recovery addendum path "
        "and SHA-256",
        error=AmendmentMissingError,
    )
    assert_single_addendum(refs)
    addendum = require_recovery_addendum(
        v1_sha256=v1.sha256,
        addendum_path=addendum_path,
        addendum_sha256=addendum_sha256,
        spec_dir=spec,
    )
    require_development_amendment(
        spec_dir=spec,
        development_dir=development_dir,
        v1_path=v1_path,
        stats_path=stats_path,
        run_id=run_id,
        lock=lock,
    )
    return v1, addendum


def config_requires_recovery_addendum(
    config_ids: Sequence[str], method_ids: Sequence[str]
) -> bool:
    """True for any competitor-inclusive recovery config.

    Historical v1-only configs (``S9R_p020``/``S9R_p030`` without competitor
    ids, and every diagnostic, candidate, and ablation config) return False and
    keep requiring only approved v1.
    """
    competitor_ids = (
        set(RECOVERY_DEV_COMPETITOR_IDS)
        | set(RECOVERY_FINAL_COMPETITOR_IDS)
        | set(ROLLING_GRID_METHOD_IDS)
        | {"S9D-Recovery-Ramjattan", "S9-Recovery-Ramjattan"}
    )
    return bool(set(config_ids) & set(S9R_COMPETITOR_CONFIG_IDS)) or bool(
        set(method_ids) & competitor_ids
    )


def assert_no_development_only_ids(method_ids: Sequence[str]) -> None:
    """Protected/final runs reject every ``S9D-`` id, grid ids included."""
    bad = [m for m in method_ids if is_development_only_method_id(m)]
    _require(
        not bad,
        f"development-only id(s) are refused in a protected/final run: {bad}",
        error=AmendmentError,
    )


def assert_recovery_config_matches_addendum(
    addendum: Amendment | Mapping[str, Any],
    *,
    config_ids: Sequence[str],
    method_ids: Sequence[str],
    config_path: str | None = None,
    config_sha256: str | None = None,
) -> str:
    """Refuse a competitor config whose ids, methods, or hash differ from the
    addendum. Returns the config group (development/rolling_tuning/final)."""
    data = addendum.data if isinstance(addendum, Amendment) else addendum
    ids = tuple(config_ids)
    _require(bool(ids), "config declares no config id", error=AmendmentError)
    groups = {
        group
        for group, members in _RECOVERY_CONFIG_GROUPS.items()
        if set(ids) <= set(members)
    }
    _require(
        len(groups) == 1,
        f"config ids {ids} are not one recorded competitor config group; "
        "historical v1-only ids cannot carry competitor methods",
        error=AmendmentError,
    )
    group = groups.pop()
    recorded = tuple(data["recovery_config_ids"][group])
    _require(
        set(ids) <= set(recorded),
        f"config ids {ids} differ from the addendum's {recorded}",
        error=AmendmentError,
    )
    s9_methods = [m for m in method_ids if m.startswith(("S9-", "S9D-"))]
    grid = set(ROLLING_GRID_METHOD_IDS)
    final_ids = {e["final_method_id"] for e in data["competitor_methods"]}
    if group == "development":
        bad = [
            m for m in s9_methods
            if not m.startswith("S9D-Recovery-") or m in grid
        ]
        _require(
            not bad,
            "a competitor development config may name only S9D-Recovery-* "
            f"ids outside the rolling grid (refused: {bad})",
            error=AmendmentError,
        )
    elif group == "rolling_tuning":
        _require(
            set(method_ids) == grid and len(method_ids) == len(grid),
            "S9R_TUNE_p030 must contain exactly the nine rolling grid ids",
            error=AmendmentError,
        )
    else:
        assert_no_development_only_ids(method_ids)
        missing = sorted(final_ids - set(method_ids))
        _require(
            not missing,
            f"a final competitor config must include final ids {missing}",
            error=AmendmentError,
        )
    if config_path is not None or config_sha256 is not None:
        path_key = data["recovery_config_paths"][group]
        _require(
            config_path is not None and Path(config_path).as_posix().endswith(path_key),
            f"config path differs from the addendum's {path_key}",
            error=AmendmentError,
        )
        _require(
            data["recovery_config_sha256"].get(path_key) == config_sha256,
            "config SHA-256 differs from the addendum's recorded hash",
            error=AmendmentMutationError,
        )
    return group


def assert_development_selection_matches(
    addendum: Amendment | Mapping[str, Any],
    *,
    registry_static_targets: Mapping[str, str] | None = None,
) -> bool:
    """The task-12 selection record still matches the addendum binding.

    When ``registry_static_targets`` is supplied, every development competitor
    id and rolling grid id must resolve to the addendum's recorded static
    target; a change to the target or record needs a superseding addendum.
    """
    data = addendum.data if isinstance(addendum, Amendment) else addendum
    record = data["development_selection_record"]
    record_file = _repo_file(record["path"])
    if not record_file.is_file():
        raise AmendmentMissingError(f"development selection record is missing: {record_file}")
    if sha256_file(record_file) != record["sha256"]:
        raise AmendmentMutationError(
            "development selection record changed; a superseding addendum "
            "and new development run ids are required"
        )
    if json.loads(record_file.read_text(encoding="utf-8")).get("method_id") != record["method_id"]:
        raise AmendmentMutationError("selection record method_id differs from the addendum")
    if registry_static_targets is not None:
        for method_id, target in registry_static_targets.items():
            _require(
                target == record["static_target"],
                f"{method_id} resolves to {target!r}, not the recorded "
                f"development static target {record['static_target']!r}",
                error=AmendmentMutationError,
            )
    return True


def assert_rolling_selection_ready(
    addendum: Amendment | Mapping[str, Any],
    *,
    selection_path: str | os.PathLike[str] | None = None,
    module_constants: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    """Gate for full-development ``S9R_COMP_*`` runs.

    Requires a complete ``rolling_selection.json`` whose selected H/Delta,
    ``selected_constants_sha256``, and selection-record hash match the module
    constants and the addendum. Module constants are mandatory: without them
    the match cannot be proven, so the guard fails closed.
    """
    data = addendum.data if isinstance(addendum, Amendment) else addendum
    path = (
        Path(selection_path)
        if selection_path is not None
        else s9_paths.S9_DEVELOPMENT_DIR / ROLLING_SELECTION_FILENAME
    )
    if not path.is_file():
        raise AmendmentMissingError(
            "rolling_selection.json is missing; only S9R_TUNE_p030 may run "
            "before rolling selection"
        )
    artifact = load_amendment_json(path)
    for field in _ROLLING_SELECTION_FIELDS:
        _require(field in artifact, f"rolling_selection.json is missing {field!r}")
    selected_h = artifact["selected_h_minutes"]
    selected_delta = artifact["selected_delta_minutes"]
    _require(
        selected_h in ROLLING_H_MINUTES and selected_delta in ROLLING_DELTA_MINUTES,
        "selected H/Delta is outside the registered grid",
    )
    selection = data["parameter_selection"]
    record = data["development_selection_record"]
    _require(
        artifact["tuning_config_id"] == selection["tuning_config_id"]
        and artifact["selection_metric"] == selection["selection_metric"]
        and list(artifact["tie_break"]) == list(selection["tie_break"]),
        "rolling_selection.json differs from the addendum's selection rule",
    )
    _require(
        artifact["development_selection_record_path"] == record["path"]
        and artifact["development_selection_record_sha256"] == record["sha256"],
        "rolling_selection.json names a different development selection record",
        error=AmendmentMutationError,
    )
    _require(
        artifact["selected_constants_sha256"]
        == rolling_constants_sha256(selected_h, selected_delta),
        "selected_constants_sha256 does not match the selected H/Delta",
        error=AmendmentMutationError,
    )
    _require(
        module_constants is not None
        and module_constants.get("SELECTED_H_MINUTES") == selected_h
        and module_constants.get("SELECTED_DELTA_MINUTES") == selected_delta,
        "module constants SELECTED_H_MINUTES/SELECTED_DELTA_MINUTES do not "
        "match rolling_selection.json (or were not supplied)",
        error=AmendmentMutationError,
    )
    return artifact
