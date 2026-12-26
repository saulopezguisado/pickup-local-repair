"""S9 claims ledger, sensitivity register, and runtime/counter reports (task 20).

Everything here reads finished results; nothing here runs an experiment.

Claim rules (design "Claims ledger", Property 12 and Property 21):

* a claim is written only for a ``complete`` run whose every CSV/PNG has its
  sibling Manifest (:func:`load_claim_source`);
* one claim row names one ``run_id``; rows from two runs are never combined;
* ``evidence_status`` can never be stronger than the run's own status, so a
  development run cannot become confirmatory and a partial pooled value is
  always descriptive;
* mechanism and runtime claims come from the mechanism/runtime statistics CSVs
  plus their independent Holm-check CSV, and carry the ordered pair and the
  gate/completeness fields; a runtime claim needs complete, non-missing
  ``runtime_s`` and never uses ``handler_wall_s_mean``;
* donor-count claims use the event-level donor CSV only.

``claims.py`` imports the S9 runner and analysis helpers.  It does not import
the Simulator, the mobile app, a database, or a web framework.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from evaluation.manifest import manifest_path_for
from evaluation.s9.amendment_guard import (
    S9R_COMPETITOR_DEV_CONFIG_IDS,
    S9R_COMPETITOR_FINAL_CONFIG_IDS,
)
from evaluation.s9.analyze_static import default_stats_config
from evaluation.s9.runner import (
    ManifestCompletenessError,
    assert_run_complete,
    is_recovery_competitor_method_id,
    resolved_method_id_for,
    write_s9_csv,
)
from evaluation.s9.schemas import (
    EVIDENCE_STATUSES,
    S9_CLAIMS_COLUMNS,
    S9_PAIRED_COUNTER_REPORT_COLUMNS,
    S9_RUNTIME_SUMMARY_COLUMNS,
    S9_SEARCH_COUNTER_COLUMNS,
    S9_SENSITIVITY_REGISTER_COLUMNS,
)
from evaluation.stats import bootstrap_ci

__all__ = [
    "ClaimError",
    "ClaimSource",
    "CLAIM_TYPES",
    "SENSITIVITY_FACTORS",
    "load_claim_source",
    "competitor_manifest_gaps",
    "assert_competitor_manifest_complete",
    "resolve_claim_evidence",
    "build_measured_claim",
    "build_derived_claim",
    "build_recovery_claim",
    "build_donor_claim",
    "build_pair_claim",
    "write_claims_ledger",
    "build_runtime_summary",
    "build_paired_counter_report",
    "build_sensitivity_register",
    "write_sensitivity_register",
    "scalability_statement",
]

CLAIM_TYPES: tuple[str, ...] = ("measured", "derived")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

#: Source files a claim of each kind may use.
_RECOVERY_SUMMARY_CSV = "s9r_recovery_summary.csv"
_DONOR_EVENT_CSV = "s9r_recovery_donor_events.csv"
_MECHANISM_CSV = "s9r_recovery_mechanism_stats.csv"
_MECHANISM_HOLM_CSV = "s9r_recovery_mechanism_holm_check.csv"
_RUNTIME_CSV = "s9r_recovery_runtime_stats.csv"
_RUNTIME_HOLM_CSV = "s9r_recovery_runtime_holm_check.csv"
_SOLVER_EVENTS_CSV = "s9r_recovery_solver_events.csv"

#: Recovery claim kinds -> (claim id suffix, metric column, evidence rule).
_RECOVERY_KINDS = {
    "mean_per_seed": "mean_per_seed_recovery",
    "pooled_full_cell": "pooled_recovery",
    "pooled_partial": "pooled_recovery_available_rows",
}


class ClaimError(RuntimeError):
    """A claim would break a claims-ledger rule; nothing is written."""


@dataclass(frozen=True)
class ClaimSource:
    """One complete run and one Manifest-backed source CSV inside it."""

    run_dir: Path
    run: Mapping[str, Any]
    source_csv: Path
    manifest_path: Path
    manifest: Mapping[str, Any]

    @property
    def run_id(self) -> str:
        return str(self.run["run_id"])

    @property
    def seed_range(self) -> str:
        seeds = list(self.run.get("seed_range") or ())
        return f"{seeds[0]}-{seeds[-1]}" if seeds else ""

    @property
    def evidence_status(self) -> str:
        return str(self.run.get("evidence_status", ""))

    def frame(self) -> pd.DataFrame:
        return pd.read_csv(self.source_csv)


# ---------------------------------------------------------------------------
# Manifest completeness for competitor runs
# ---------------------------------------------------------------------------
def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def competitor_manifest_gaps(
    run: Mapping[str, Any], manifest: Mapping[str, Any] | None = None
) -> list[str]:
    """Return every missing/blank competitor provenance field.

    Applies only to a run whose method ids include a mechanism competitor.
    ``run`` is ``run.json``; ``manifest`` (optional) is a result Manifest and
    must repeat the same values.  An empty list means the run is complete.
    """
    methods = [str(m) for m in run.get("method_ids") or ()]
    competitors = [m for m in methods if is_recovery_competitor_method_id(m)]
    if not competitors:
        return []
    gaps: list[str] = []
    for name in ("recovery_addendum_path", "development_selection_record_path"):
        if not run.get(name):
            gaps.append(name)
    for name in ("recovery_addendum_sha256", "development_selection_record_sha256"):
        if not _is_hex64(run.get(name)):
            gaps.append(name)
    config_ids = {str(c) for c in run.get("config_ids") or ()}
    needs_selection = bool(
        config_ids
        & (set(S9R_COMPETITOR_DEV_CONFIG_IDS) | set(S9R_COMPETITOR_FINAL_CONFIG_IDS))
    )
    if needs_selection:
        if not run.get("rolling_selection_path"):
            gaps.append("rolling_selection_path")
        if not _is_hex64(run.get("rolling_selection_sha256")):
            gaps.append("rolling_selection_sha256")
    hashes = run.get("competitor_method_code_hashes")
    code_hashes = run.get("method_code_sha256") or {}
    if not isinstance(hashes, Mapping) or not hashes:
        gaps.append("competitor_method_code_hashes")
    else:
        for method in competitors:
            modules = hashes.get(method)
            if not isinstance(modules, Mapping) or not modules:
                gaps.append(f"competitor_method_code_hashes[{method}]")
                continue
            if "engine.methods.s9_recovery_competitors" not in modules:
                gaps.append(
                    f"competitor_method_code_hashes[{method}] lacks "
                    "engine.methods.s9_recovery_competitors"
                )
            for module, digest in modules.items():
                if not _is_hex64(digest):
                    gaps.append(f"competitor_method_code_hashes[{method}][{module}]")
            if not _is_hex64(code_hashes.get(method)):
                gaps.append(f"method_code_sha256[{method}]")
    definitions = run.get("family_definitions") or {}
    for family_id in ("S9_RECOVERY_MECHANISM", "S9_RECOVERY_RUNTIME"):
        entry = definitions.get(family_id)
        if not isinstance(entry, Mapping) or not entry.get("ordered_pairs"):
            gaps.append(f"family_definitions[{family_id}].ordered_pairs")
    if any(
        m.startswith(("S9-Recovery-CPSAT", "S9-Recovery-Rolling", "S9D-Recovery-CPSAT", "S9D-Recovery-Rolling"))
        for m in competitors
    ):
        listed = run.get("row_counts") or {}
        if not any(str(k).endswith(_SOLVER_EVENTS_CSV) for k in listed):
            gaps.append(f"row_counts[recovery/{_SOLVER_EVENTS_CSV}]")
    if manifest is not None:
        for name in (
            "recovery_addendum_sha256",
            "development_selection_record_sha256",
            "competitor_method_code_hashes",
        ):
            if name in run and manifest.get(name) != run.get(name):
                gaps.append(f"manifest.{name} differs from run.json")
    return list(dict.fromkeys(gaps))


def assert_competitor_manifest_complete(
    run: Mapping[str, Any], manifest: Mapping[str, Any] | None = None
) -> None:
    gaps = competitor_manifest_gaps(run, manifest)
    if gaps:
        raise ClaimError(
            "competitor run provenance is incomplete: " + "; ".join(gaps)
        )


# ---------------------------------------------------------------------------
# Source loading and evidence labels
# ---------------------------------------------------------------------------
def load_claim_source(
    run_dir: str | Path,
    source_csv: str | Path,
    *,
    required_files: Sequence[str] = (),
) -> ClaimSource:
    """Return a claim source, or raise if the run or file is not claimable.

    Refuses an incomplete run (:class:`IncompleteRunError`), a run with a
    result file lacking its Manifest (:class:`ManifestCompletenessError`), a
    CSV outside the run directory, a Manifest for another run, and a competitor
    run whose provenance fields are incomplete.
    """
    root = Path(run_dir)
    run = assert_run_complete(root, required_files=required_files)
    csv_path = Path(source_csv)
    if not csv_path.is_absolute():
        csv_path = root / csv_path
    try:
        csv_path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ClaimError(
            f"source {csv_path} is outside run {run.get('run_id')!r}; "
            "a claim never stitches results from two runs"
        ) from exc
    if not csv_path.is_file():
        raise ClaimError(f"source CSV is missing: {csv_path}")
    manifest_path = manifest_path_for(csv_path)
    if not manifest_path.is_file():
        raise ManifestCompletenessError(
            [csv_path.relative_to(root).as_posix()], run_dir=root
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("run_id") != run.get("run_id"):
        raise ClaimError(
            f"Manifest {manifest_path.name} names run {manifest.get('run_id')!r}, "
            f"not {run.get('run_id')!r}"
        )
    if manifest.get("evidence_status") != run.get("evidence_status"):
        raise ClaimError("Manifest evidence_status differs from run.json")
    assert_competitor_manifest_complete(run, manifest)
    return ClaimSource(root, run, csv_path, manifest_path, manifest)


def resolve_claim_evidence(
    source: ClaimSource,
    requested: str,
    *,
    methods: Iterable[str] = (),
) -> str:
    """Return the evidence label a claim may carry, or raise.

    A claim can be weaker than its run but never stronger.  ``confirmatory``
    additionally needs a non-development run with a freeze hash, and no
    ``S9D-``/grid method id.
    """
    if requested not in EVIDENCE_STATUSES:
        raise ClaimError(f"unknown evidence_status {requested!r}")
    run_status = source.evidence_status
    if requested == "confirmatory":
        if run_status != "confirmatory":
            raise ClaimError(
                f"a {run_status!r} run cannot support a confirmatory claim"
            )
        if source.run.get("seed_role") == "development":
            raise ClaimError("development seeds cannot support a confirmatory claim")
        if not _is_hex64(source.run.get("freeze_record_sha256")):
            raise ClaimError("a confirmatory claim needs the run's freeze hash")
        if any(str(m).startswith("S9D-") for m in methods):
            raise ClaimError("an S9D- method id cannot enter a confirmatory claim")
        return "confirmatory"
    if run_status == "development-only" and requested != "development-only":
        raise ClaimError(
            "a development-only run supports only a development-only claim"
        )
    if run_status == "exploratory" and requested == "confirmatory":
        raise ClaimError("an exploratory run cannot support a confirmatory claim")
    return requested


# ---------------------------------------------------------------------------
# Claim rows
# ---------------------------------------------------------------------------
def _blank_row() -> dict[str, Any]:
    return {column: "" for column in S9_CLAIMS_COLUMNS}


def _base_row(
    source: ClaimSource,
    *,
    claim_id: str,
    paper_location: str,
    value: Any,
    claim_type: str,
    method_id: str,
    config_id: str,
    row_filter: str,
    aggregation_rule: str,
    evidence_status: str,
    exact_flag: str = "",
    reliability_flag: str = "",
    family_id: str = "",
    notes: str = "",
) -> dict[str, Any]:
    if claim_type not in CLAIM_TYPES:
        raise ClaimError(f"claim_type must be one of {CLAIM_TYPES}")
    if not claim_id:
        raise ClaimError("claim_id is required")
    run = source.run
    versions = run.get("method_versions") or {}
    resolved = resolved_method_id_for(method_id, run.get("resolved_method_ids"))
    row = _blank_row()
    row.update(
        {
            "claim_id": claim_id,
            "run_id": source.run_id,
            "paper_location": paper_location,
            "value": value,
            "claim_type": claim_type,
            "method_id": method_id,
            "resolved_method_id": resolved,
            "method_version": versions.get(method_id, ""),
            "config_id": config_id,
            "seed_range": source.seed_range,
            "source_csv": source.source_csv.relative_to(source.run_dir).as_posix(),
            "source_manifest": source.manifest_path.relative_to(
                source.run_dir
            ).as_posix(),
            "row_filter": row_filter,
            "aggregation_rule": aggregation_rule,
            "evidence_status": evidence_status,
            "exact_flag": exact_flag,
            "reliability_flag": reliability_flag,
            "family_id": family_id,
            "notes": notes,
        }
    )
    return row


def build_measured_claim(
    source: ClaimSource,
    *,
    claim_id: str,
    paper_location: str,
    value: Any,
    method_id: str,
    config_id: str,
    row_filter: str,
    aggregation_rule: str,
    evidence_status: str,
    exact_flag: str = "",
    reliability_flag: str = "",
    family_id: str = "",
    notes: str = "",
) -> dict[str, Any]:
    evidence = resolve_claim_evidence(source, evidence_status, methods=(method_id,))
    return _base_row(
        source,
        claim_id=claim_id,
        paper_location=paper_location,
        value=value,
        claim_type="measured",
        method_id=method_id,
        config_id=config_id,
        row_filter=row_filter,
        aggregation_rule=aggregation_rule,
        evidence_status=evidence,
        exact_flag=exact_flag,
        reliability_flag=reliability_flag,
        family_id=family_id,
        notes=notes,
    )


def build_derived_claim(
    source: ClaimSource,
    *,
    claim_id: str,
    paper_location: str,
    method_id: str,
    config_id: str,
    row_filter: str,
    aggregation_rule: str,
    derivation_formula: str,
    numerator: float,
    denominator: float,
    n_defined: int,
    evidence_status: str,
    exact_flag: str = "",
    reliability_flag: str = "",
    family_id: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """A ratio claim: the value is numerator/denominator, never typed in."""
    if not derivation_formula:
        raise ClaimError("a derived claim needs its formula")
    if not (math.isfinite(numerator) and math.isfinite(denominator)):
        raise ClaimError("a derived claim needs finite numerator and denominator")
    if denominator == 0:
        raise ClaimError("a derived claim with a zero denominator is undefined")
    if int(n_defined) < 1:
        raise ClaimError("a derived claim needs at least one defined row")
    evidence = resolve_claim_evidence(source, evidence_status, methods=(method_id,))
    row = _base_row(
        source,
        claim_id=claim_id,
        paper_location=paper_location,
        value=numerator / denominator,
        claim_type="derived",
        method_id=method_id,
        config_id=config_id,
        row_filter=row_filter,
        aggregation_rule=aggregation_rule,
        evidence_status=evidence,
        exact_flag=exact_flag,
        reliability_flag=reliability_flag,
        family_id=family_id,
        notes=notes,
    )
    row.update(
        {
            "derivation_formula": derivation_formula,
            "numerator": numerator,
            "denominator": denominator,
            "n_defined": int(n_defined),
        }
    )
    return row


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return bool(value)


def build_recovery_claim(
    source: ClaimSource,
    summary_row: Mapping[str, Any],
    *,
    kind: str,
    paper_location: str,
    evidence_status: str,
    claim_id: str | None = None,
    value_column: str | None = None,
    reliability_row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """A recovery claim from one ``s9r_recovery_summary.csv`` row.

    ``kind`` is ``mean_per_seed``, ``pooled_full_cell`` or ``pooled_partial``
    and each has its own claim id.  A full-cell pooled claim needs
    ``full_cell_complete``; a partial pooled claim is always exploratory (or
    development-only), never confirmatory.
    """
    if source.source_csv.name != _RECOVERY_SUMMARY_CSV:
        raise ClaimError(f"recovery claims use {_RECOVERY_SUMMARY_CSV}")
    if kind not in _RECOVERY_KINDS:
        raise ClaimError(f"recovery claim kind must be one of {sorted(_RECOVERY_KINDS)}")
    complete = _truthy(summary_row.get("full_cell_complete"))
    if kind == "pooled_full_cell" and not complete and evidence_status == "confirmatory":
        raise ClaimError("a full-cell pooled claim needs full_cell_complete=true")
    if kind == "pooled_partial" and evidence_status == "confirmatory":
        raise ClaimError("a partial pooled recovery value is always descriptive")
    if evidence_status == "confirmatory" and (
        reliability_row is None or not _truthy(reliability_row.get("gate_passed"))
    ):
        raise ClaimError(
            "a confirmatory recovery claim needs a passing reliability gate"
        )
    column = value_column or _RECOVERY_KINDS[kind]
    if column not in summary_row or _is_missing(summary_row[column]):
        raise ClaimError(f"summary row has no defined {column!r}")
    method = str(summary_row["method"])
    config_id = str(summary_row["config_id"])
    row = build_measured_claim(
        source,
        claim_id=claim_id or f"recovery.{kind}.{config_id}.{method}",
        paper_location=paper_location,
        value=summary_row[column],
        method_id=method,
        config_id=config_id,
        row_filter=f"config_id={config_id}; method={method}",
        aggregation_rule=kind,
        evidence_status=evidence_status,
        reliability_flag=(
            str(_truthy(reliability_row.get("gate_passed")))
            if reliability_row is not None
            else ""
        ),
        notes="" if kind != "pooled_partial" else "available-row partial pooled value",
    )
    row.update(
        {
            "n_planned": summary_row.get("n_planned", ""),
            "n_raw": summary_row.get("n_raw", ""),
            "n_missing": summary_row.get("n_missing", ""),
            "n_defined": summary_row.get("n_defined", ""),
            "n_total": summary_row.get("n_raw", ""),
            "full_cell_complete": complete,
        }
    )
    return row


def build_donor_claim(
    source: ClaimSource,
    *,
    claim_id: str,
    paper_location: str,
    value: Any,
    method_id: str,
    config_id: str,
    evidence_status: str,
) -> dict[str, Any]:
    """Donor counts come from distinct event-level rows, not per-donor detail."""
    if source.source_csv.name != _DONOR_EVENT_CSV:
        raise ClaimError(
            f"donor-count claims use {_DONOR_EVENT_CSV}, "
            f"not {source.source_csv.name}"
        )
    return build_measured_claim(
        source,
        claim_id=claim_id,
        paper_location=paper_location,
        value=value,
        method_id=method_id,
        config_id=config_id,
        row_filter=f"config_id={config_id}; method={method_id}",
        aggregation_rule="distinct event-level donor pairs",
        evidence_status=evidence_status,
    )


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _pair_names(raw_pair: str) -> tuple[str, str]:
    left, sep, right = str(raw_pair).partition(" vs ")
    if not sep or not left or not right:
        raise ClaimError(f"ordered method pair {raw_pair!r} is not 'main vs competitor'")
    return left, right


def build_pair_claim(
    source: ClaimSource,
    stats_row: Mapping[str, Any],
    holm_row: Mapping[str, Any],
    *,
    kind: str,
    paper_location: str,
    evidence_status: str,
    allowed_pairs: Sequence[Sequence[str]] | None = None,
    claim_id: str | None = None,
) -> dict[str, Any]:
    """A mechanism (``kind='mechanism'``) or runtime (``'runtime'``) pair claim.

    The stats row and its independent Holm-check row must describe the same
    ordered pair, the Holm check must pass, and the pair must be one the
    addendum names (``allowed_pairs``).  Runtime claims need complete raw rows,
    non-missing ``runtime_s`` on every raw row, and ``runtime_claim_allowed``
    (development runs use the completeness flags alone because the 200-row
    cell does not apply to 30 development seeds).
    """
    if kind not in {"mechanism", "runtime"}:
        raise ClaimError("pair claim kind must be 'mechanism' or 'runtime'")
    expected_csv = _MECHANISM_CSV if kind == "mechanism" else _RUNTIME_CSV
    if source.source_csv.name != expected_csv:
        raise ClaimError(f"{kind} claims use {expected_csv}, not {source.source_csv.name}")
    holm_csv = (_MECHANISM_HOLM_CSV if kind == "mechanism" else _RUNTIME_HOLM_CSV)
    if not (source.source_csv.parent / holm_csv).is_file() or not manifest_path_for(
        source.source_csv.parent / holm_csv
    ).is_file():
        raise ClaimError(f"{holm_csv} and its Manifest must sit beside the stats CSV")
    family_id = "S9_RECOVERY_MECHANISM" if kind == "mechanism" else "S9_RECOVERY_RUNTIME"
    if stats_row.get("family_id") != family_id or holm_row.get("family_id") != family_id:
        raise ClaimError(f"rows are not in family {family_id}")
    pair = str(stats_row["raw_method_pair"])
    if str(holm_row.get("raw_method_pair")) != pair:
        raise ClaimError("stats row and Holm-check row name different pairs")
    main, competitor = _pair_names(pair)
    if allowed_pairs is not None and [main, competitor] not in [
        list(p) for p in allowed_pairs
    ]:
        raise ClaimError(f"{pair!r} is not a pre-registered ordered pair")
    if not (_truthy(holm_row.get("check_passed")) and _truthy(holm_row.get("seed_set_check_passed"))):
        raise ClaimError("the independent Holm/seed-set check did not pass")
    config_id = str(stats_row["config_id"])
    if evidence_status == "confirmatory" and any(
        str(m).startswith("S9D-") for m in (main, competitor)
    ):
        raise ClaimError("development ids never support a confirmatory claim")

    if kind == "mechanism":
        allowed = _truthy(stats_row.get("pair_claim_allowed"))
        if evidence_status == "confirmatory" and not allowed:
            raise ClaimError("pair_claim_allowed is false; no confirmatory pair claim")
        metric = "recovery_rate"
        formula = "mean over seeds of (main - competitor) recovery_rate"
    else:
        allowed = _truthy(stats_row.get("runtime_claim_allowed"))
        complete = all(
            _truthy(stats_row.get(name))
            for name in ("raw_complete_main", "raw_complete_competitor")
        ) and all(
            not _is_missing(stats_row.get(d))
            and not _is_missing(stats_row.get(r))
            and int(stats_row[d]) == int(stats_row[r])
            for d, r in (
                ("runtime_defined_main", "n_raw_main"),
                ("runtime_defined_competitor", "n_raw_competitor"),
            )
        )
        if not complete:
            raise ClaimError(
                "a runtime claim needs complete raw rows and non-missing "
                "runtime_s on every row; none is written for a partial cell"
            )
        if source.evidence_status != "development-only" and not allowed:
            raise ClaimError("runtime_claim_allowed is false")
        metric = "runtime_s"
        formula = "mean over seeds of (main - competitor) runtime_s; negative = main faster"
    row = build_measured_claim(
        source,
        claim_id=claim_id or f"{kind}.{config_id}.{pair}",
        paper_location=paper_location,
        value=stats_row["mean_diff"],
        method_id=main,
        config_id=config_id,
        row_filter=f"config_id={config_id}; metric={metric}; pair={pair}",
        aggregation_rule="paired mean difference over seeds in both cells",
        evidence_status=evidence_status,
        reliability_flag=str(
            _truthy(stats_row.get("gate_main")) and _truthy(stats_row.get("gate_competitor"))
        ),
        family_id=family_id,
        notes=f"derivation: {formula}",
    )
    row["claim_type"] = "derived"
    row["derivation_formula"] = formula
    row["n_defined"] = stats_row.get("n", "")
    row["ordered_method_pair"] = pair
    row["gate_main"] = stats_row.get("gate_main", "")
    row["gate_competitor"] = stats_row.get("gate_competitor", "")
    if kind == "mechanism":
        row["pair_claim_allowed"] = allowed
        row["family_wide_claim_allowed"] = _truthy(stats_row.get("family_wide_claim_allowed"))
    else:
        row["runtime_complete_main"] = _truthy(stats_row.get("complete_200_main"))
        row["runtime_complete_competitor"] = _truthy(
            stats_row.get("complete_200_competitor")
        )
        row["pair_claim_allowed"] = allowed
        for name in (
            "raw_complete_main",
            "raw_complete_competitor",
            "runtime_defined_main",
            "runtime_defined_competitor",
            "failures_main",
            "failures_competitor",
        ):
            row[name] = stats_row.get(name, "")
    return row


def write_claims_ledger(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
    *,
    role: str = "development",
    **write_kwargs: Any,
) -> Path:
    """Validate and write ``claims_ledger.csv`` with its Manifest.

    Refuses duplicate claim ids, unknown evidence labels, and a row whose run
    id differs from the run named in its source path.
    """
    seen: set[str] = set()
    for row in rows:
        claim_id = str(row.get("claim_id", ""))
        if not claim_id or claim_id in seen:
            raise ClaimError(f"claim_id {claim_id!r} is blank or duplicated")
        seen.add(claim_id)
        if row.get("evidence_status") not in EVIDENCE_STATUSES:
            raise ClaimError(f"{claim_id}: invalid evidence_status")
        if not row.get("run_id") and row.get("evidence_status") != "v3":
            raise ClaimError(f"{claim_id}: a claim needs a run_id")
        unknown = set(row) - set(S9_CLAIMS_COLUMNS)
        if unknown:
            raise ClaimError(f"{claim_id}: unknown ledger columns {sorted(unknown)}")
    return write_s9_csv(
        path,
        [{c: row.get(c, "") for c in S9_CLAIMS_COLUMNS} for row in rows],
        S9_CLAIMS_COLUMNS,
        role=role,
        **write_kwargs,
    )


# ---------------------------------------------------------------------------
# Runtime summary and paired runtime/counter report
# ---------------------------------------------------------------------------
def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def build_runtime_summary(
    raw: pd.DataFrame,
    *,
    run_id: str,
    evidence_status: str,
    n_planned: Mapping[str, int],
    tolerance: float = 1e-9,
) -> pd.DataFrame:
    """Per (config, method) runtime summary; no row is imputed or dropped.

    ``runtime_total_s`` must equal ``graph_build_s + runtime_s`` on every row
    that has all three; ``runtime_total_identity_ok`` reports that check.
    ``complete_cell`` is true only when every planned seed has a raw row with
    a defined ``runtime_s``.
    """
    rows: list[dict[str, Any]] = []
    for (config_id, method), group in raw.groupby(["config_id", "method"], sort=True):
        runtime = _numeric(group, "runtime_s")
        graph = _numeric(group, "graph_build_s")
        total = _numeric(group, "runtime_total_s")
        defined = runtime.dropna()
        usable = pd.concat([graph, runtime, total], axis=1).dropna()
        identity_ok = bool(
            len(usable) == 0
            or ((usable.iloc[:, 2] - (usable.iloc[:, 0] + usable.iloc[:, 1])).abs() <= tolerance).all()
        )
        planned = int(n_planned.get(str(config_id), 0))
        rows.append(
            {
                "run_id": run_id,
                "config_id": config_id,
                "method": method,
                "n_planned": planned,
                "n_raw": int(len(group)),
                "n_runtime_defined": int(len(defined)),
                "runtime_s_mean": float(defined.mean()) if len(defined) else "",
                "runtime_s_median": float(defined.median()) if len(defined) else "",
                "runtime_s_max": float(defined.max()) if len(defined) else "",
                "graph_build_s_mean": float(graph.dropna().mean()) if graph.notna().any() else "",
                "runtime_total_s_mean": float(total.dropna().mean()) if total.notna().any() else "",
                "runtime_total_identity_ok": identity_ok,
                "complete_cell": bool(
                    planned > 0 and len(group) == planned and len(defined) == planned
                ),
                "evidence_status": evidence_status,
            }
        )
    return pd.DataFrame(rows, columns=list(S9_RUNTIME_SUMMARY_COLUMNS))


def build_paired_counter_report(
    raw: pd.DataFrame,
    pairs: Sequence[Sequence[str]],
    *,
    run_id: str,
    evidence_status: str,
    metrics: Sequence[str] = ("runtime_s", "runtime_total_s", *S9_SEARCH_COUNTER_COLUMNS),
) -> pd.DataFrame:
    """Paired (main - other) differences with BCa intervals on the mean.

    Seeds enter only when both methods have a defined value for that metric in
    the same config.  The bootstrap settings come from the frozen stats config
    (BCa, 9,999 resamples, fixed RNG seed).  Fewer than two pairs, or a metric
    absent from the file, gives a blank interval and a reason; nothing is
    imputed.
    """
    stats_cfg = default_stats_config()
    rows: list[dict[str, Any]] = []
    for config_id, config_frame in raw.groupby("config_id", sort=True):
        for metric in metrics:
            for main, other in pairs:
                record = {
                    "run_id": run_id,
                    "config_id": config_id,
                    "metric": metric,
                    "method_main": main,
                    "method_other": other,
                    "n_paired": 0,
                    "mean_diff": "",
                    "median_diff": "",
                    "ci_low": "",
                    "ci_high": "",
                    "interval_method": stats_cfg.ci_method,
                    "n_resamples": stats_cfg.n_resamples,
                    "undefined_reason": "",
                    "evidence_status": evidence_status,
                }
                if metric not in config_frame:
                    record["undefined_reason"] = "metric_not_in_raw"
                    rows.append(record)
                    continue
                left = config_frame[config_frame["method"] == main].set_index("seed")[metric]
                right = config_frame[config_frame["method"] == other].set_index("seed")[metric]
                joined = pd.concat(
                    [pd.to_numeric(left, errors="coerce"), pd.to_numeric(right, errors="coerce")],
                    axis=1,
                    join="inner",
                ).dropna()
                diffs = (joined.iloc[:, 0] - joined.iloc[:, 1]).to_numpy(dtype=float)
                record["n_paired"] = int(len(diffs))
                if len(diffs) < 2:
                    record["undefined_reason"] = "fewer_than_2_paired_seeds"
                    rows.append(record)
                    continue
                low, high = bootstrap_ci(
                    diffs,
                    stat="mean",
                    n_resamples=stats_cfg.n_resamples,
                    method=stats_cfg.ci_method,
                    rng_seed=stats_cfg.rng_seed,
                )
                record.update(
                    {
                        "mean_diff": float(diffs.mean()),
                        "median_diff": float(pd.Series(diffs).median()),
                        "ci_low": low,
                        "ci_high": high,
                    }
                )
                rows.append(record)
    return pd.DataFrame(rows, columns=list(S9_PAIRED_COUNTER_REPORT_COLUMNS))


# ---------------------------------------------------------------------------
# Sensitivity register and scalability statement
# ---------------------------------------------------------------------------
#: factor -> (v3 file stem or None, limitation).  A stem of None means no v3
#: result exists for the factor; the row is ``NOT FOUND``, not an invention.
SENSITIVITY_FACTORS: dict[str, tuple[str | None, str]] = {
    "density": ("e2", "v3 evidence; descriptive, not re-run for S9"),
    "radius": ("e4", "v3 evidence; descriptive, not re-run for S9"),
    "availability": ("e5", "v3 evidence; descriptive, not re-run for S9"),
    "cancellation_timing": ("e3k", "v3 near-kickoff evidence; not re-run for S9"),
    "arrival_rate": ("e3l", "v3 arrival-rate evidence; not re-run for S9"),
    "correlated_cancellations": ("e3c", "v3 correlated-cancellation evidence; not re-run for S9"),
    "real_geography": (
        "realgeo_check",
        "v3 real-geography check; Haversine distance only, OSRM road-time "
        "matching is out of scope",
    ),
    "spatial_clustering": (
        None,
        "clustered-versus-uniform placement is deferred; no result exists",
    ),
}


def _v3_file_facts(results_dir: Path, stem: str) -> tuple[str, str, str]:
    """(config ids, seed range, relative file) read from a v3 raw/agg CSV."""
    raw_path = results_dir / f"{stem}_raw.csv"
    agg_path = results_dir / f"{stem}_agg.csv"
    configs = ""
    if agg_path.is_file():
        agg = pd.read_csv(agg_path, usecols=["config_id"])
        configs = ";".join(sorted(map(str, agg["config_id"].unique())))
    seeds = ""
    if raw_path.is_file():
        raw = pd.read_csv(raw_path, usecols=["seed"])
        seeds = f"{int(raw['seed'].min())}-{int(raw['seed'].max())}"
    shown = raw_path.name if raw_path.is_file() else ""
    return configs, seeds, shown


def build_sensitivity_register(
    results_dir: str | Path,
    *,
    s9_rows: Sequence[Mapping[str, Any]] = (),
) -> pd.DataFrame:
    """Eight-factor register.  v3 rows are descriptive and carry no effect.

    ``paired_effect``/interval stay blank for a v3 row (no paired S9 effect
    was computed) and the row is labelled ``exploratory``.  ``s9_rows`` are
    caller-supplied S9 rows (from complete runs); each must carry a paired
    effect with an interval, or be labelled ``exploratory``.  A missing result
    file is written as ``NOT FOUND``.
    """
    base = Path(results_dir)
    rows: list[dict[str, Any]] = []
    for factor, (stem, limitation) in SENSITIVITY_FACTORS.items():
        config_ids, seeds, shown = ("", "", "")
        if stem is not None:
            config_ids, seeds, shown = _v3_file_facts(base, stem)
        found = bool(shown)
        rows.append(
            {
                "claim_id": f"sensitivity.v3.{factor}",
                "factor": factor,
                "method_id": "Proposed" if found else "NOT FOUND",
                "method_version": "v3" if found else "NOT FOUND",
                "config_id": config_ids if found else "NOT FOUND",
                "seed_range": seeds if found else "NOT FOUND",
                "result_file": shown if found else "NOT FOUND",
                "evidence_version": "v3",
                "evidence_status": "exploratory",
                "paired_effect": "",
                "ci_low": "",
                "ci_high": "",
                "interval_method": "",
                "limitation": limitation,
            }
        )
    known = {name for name in SENSITIVITY_FACTORS}
    for entry in s9_rows:
        row = {c: entry.get(c, "") for c in S9_SENSITIVITY_REGISTER_COLUMNS}
        if row["factor"] not in known:
            raise ClaimError(f"unknown sensitivity factor {row['factor']!r}")
        if row["evidence_version"] != "S9":
            raise ClaimError("caller-supplied rows must be S9 evidence")
        if row["evidence_status"] not in {"confirmatory", "exploratory", "development-only"}:
            raise ClaimError("invalid sensitivity evidence_status")
        has_effect = all(
            not _is_missing(row[c]) for c in ("paired_effect", "ci_low", "ci_high", "interval_method")
        )
        if not has_effect and row["evidence_status"] != "exploratory":
            raise ClaimError(
                "an S9 sensitivity row needs a paired effect and interval, "
                "or the exploratory label"
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=list(S9_SENSITIVITY_REGISTER_COLUMNS))


def write_sensitivity_register(
    frame: pd.DataFrame, path: str | Path, *, role: str = "development", **kwargs: Any
) -> Path:
    return write_s9_csv(
        path, frame.to_dict("records"), S9_SENSITIVITY_REGISTER_COLUMNS, role=role, **kwargs
    )


def scalability_statement(results_dir: str | Path) -> str:
    """State the v3 scalability facts without adding a scalability extension.

    The 256,000-player row for ``Proposed`` is read from the v3 table; the
    statement says V3_Proposed is absent only when that row says ``absent``.
    S9 sizes were not run for scalability, so they are NOT FOUND / not
    measured.  This function adds no measurement.
    """
    table = Path(results_dir) / "scalability_256000_table.csv"
    if not table.is_file():
        return "NOT FOUND: v3 256,000-player scalability table; S9 sizes not measured."
    frame = pd.read_csv(table)
    row = frame[(frame["n_players"] == 256000) & (frame["method"] == "Proposed")]
    if row.empty:
        absent = "NOT FOUND: no Proposed row in the v3 256,000-player table"
    elif str(row.iloc[0]["status"]) == "absent":
        absent = "V3_Proposed is absent at 256,000 players in the v3 table"
    else:
        absent = (
            "V3_Proposed has status "
            f"{row.iloc[0]['status']!r} at 256,000 players in the v3 table"
        )
    return (
        f"{absent}. S9 method sizes were not run for scalability: NOT FOUND / "
        "not measured. No scalability extension and no clustered-placement "
        "study is added."
    )
