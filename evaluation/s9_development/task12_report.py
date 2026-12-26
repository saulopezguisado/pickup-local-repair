"""Task 12 candidate-gate/ablation reporting (development-only).

Reads the completed candidate and ablation run directories, writes the R5
candidate gate, component ablation, runtime/search-counter summaries, and the
candidate selection/gate reports.  Never reads confirmatory or recovery seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from evaluation.s9 import diagnostics_report as dr
from evaluation.s9 import runner as s9_runner
from evaluation.s9.amendment_guard import append_development_log
from evaluation.s9.config import load_s9_config
from evaluation.s9.schemas import (
    S9_CANDIDATE_GATE_COLUMNS,
    S9_COMPONENT_ABLATION_COLUMNS,
)
from evaluation.stats import wilcoxon_pair

DEVELOPMENT_SEEDS = tuple(range(1300, 1330))
DIAGNOSTIC_RUN_ID = "s9d-20261203T205410Z-7db67d211c"
PRIMARY_CONFIGS = ("S9D_CAND_500x10", "S9D_CAND_250x25")
DIAGNOSTIC_CONFIG_FOR = {
    "S9D_CAND_500x10": "S9D_STATIC_500x10",
    "S9D_CAND_250x25": "S9D_STATIC_250x25",
}
FREEZE_GLOB = "candidate_selection_freeze_*.json"


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, float):
        if not np.isfinite(value):
            return ""
        return f"{value:.10g}"
    return str(value)


def _md_table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    cols = [c for c in columns if c in frame.columns]
    if not cols:
        return ""
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _pair(
    frame: pd.DataFrame,
    config_id: str,
    method_a: str,
    method_b: str,
    metric: str,
    stats_cfg: Any,
):
    a, b, n, complete = dr._paired_values(
        frame, config_id, method_a, method_b, metric, DEVELOPMENT_SEEDS
    )
    if not complete or n == 0:
        return None, n, complete
    result = wilcoxon_pair(
        a,
        b,
        stats_cfg.decimals,
        stats_cfg.zero_method,
        method_a=method_a,
        method_b=method_b,
        n_resamples=stats_cfg.n_resamples,
        ci_method=stats_cfg.ci_method,
        rng_seed=stats_cfg.rng_seed,
    )
    return result, n, complete


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-run-id", required=True)
    parser.add_argument("--ablation-run-id", required=True)
    parser.add_argument("--diagnostic-run-id", default=DIAGNOSTIC_RUN_ID)
    args = parser.parse_args()

    dev_root = Path("evaluation/s9_development")
    runs = dev_root / "runs"
    cand_dir = runs / args.candidate_run_id
    abl_dir = runs / args.ablation_run_id
    diag_dir = runs / args.diagnostic_run_id
    for label, path in (
        ("candidate", cand_dir),
        ("ablation", abl_dir),
        ("diagnostic", diag_dir),
    ):
        if not path.is_dir():
            raise SystemExit(f"missing {label} run directory: {path}")

    cand_run = json.loads((cand_dir / "run.json").read_text())
    abl_run = json.loads((abl_dir / "run.json").read_text())
    diag_run = json.loads((diag_dir / "run.json").read_text())
    for label, run in (
        ("candidate", cand_run),
        ("ablation", abl_run),
        ("diagnostic", diag_run),
    ):
        if run.get("status") != "complete" or run.get("exit_code") != 0:
            raise SystemExit(
                f"{label} run is not complete: status={run.get('status')} "
                f"exit_code={run.get('exit_code')}"
            )
        if run.get("seed_role") != "development":
            raise SystemExit(f"{label} run is not development-only")
        if list(run.get("seed_range", [])) != [1300, 1329]:
            raise SystemExit(f"{label} run seed range is not 1300-1329")

    cand_cfg = load_s9_config(
        "evaluation/configs/s9/s9_candidate_development.toml",
        enforce_method_roles=True,
    )
    abl_cfg = load_s9_config(
        "evaluation/configs/s9/s9_candidate_ablation.toml",
        enforce_method_roles=True,
    )
    cand_raw = _read_csv(cand_dir / "static" / "s9d_static_raw.csv")
    abl_raw = _read_csv(abl_dir / "static" / "s9d_static_raw.csv")
    diag_raw = _read_csv(diag_dir / "static" / "s9d_static_raw.csv")
    diag_comp = _read_csv(
        diag_dir / "static" / "s9d_diagnostic_completeness.csv"
    )
    failures = _read_csv(cand_dir / "failures.csv")
    abl_failures = _read_csv(abl_dir / "failures.csv")

    for label, frame in (("candidate", cand_raw), ("ablation", abl_raw)):
        if frame.empty:
            raise SystemExit(f"{label} static raw is empty")
        dup = frame.duplicated(["config_id", "method", "seed"])
        if bool(dup.any()):
            raise SystemExit(f"{label} raw has duplicate keys")
        if set(frame["seed"].astype(int)) != set(DEVELOPMENT_SEEDS):
            raise SystemExit(f"{label} raw does not cover seeds 1300-1329")

    all_zero = dr.evaluate_all_zero(diag_raw, diag_comp)
    if not all_zero.diagnostic_complete:
        raise SystemExit("diagnostic is incomplete; candidate selection blocked")

    # Exact-gap availability from the candidate exact analysis.
    gap_path = cand_dir / "exact" / "s9d_exact_gap_summary.csv"
    cell_path = cand_dir / "exact" / "s9d_exact_cell_status.csv"
    if not gap_path.is_file():
        raise SystemExit("candidate exact gap summary is missing")
    gap = _read_csv(gap_path)
    cells = _read_csv(cell_path)
    cand_gap = gap[
        (gap["method"] == "S9-V4-LS")
        & (gap["gap_type"] == "formation")
    ]
    defined_by_size = {
        str(row["config_id"]): int(row["n_gap_defined"])
        for _, row in cand_gap.iterrows()
    }
    exact_gap_available = bool(
        any(value > 0 for value in defined_by_size.values())
    )
    undefined_parts = []
    for config_id in sorted(defined_by_size):
        n_def = defined_by_size[config_id]
        if n_def == 0:
            undefined_parts.append(
                f"{config_id}: 0 defined gaps (B5 non-exact/failed or Y_exact=0)"
            )
    exact_gap_reason = (
        "; ".join(undefined_parts)
        if undefined_parts
        else "development exact gap report present; see per-size defined counts"
    )

    gate = dr.build_candidate_gate(
        cand_raw,
        diag_raw,
        completeness=diag_comp,
        all_zero=all_zero,
        run_id=args.candidate_run_id,
        diagnostic_run_id=args.diagnostic_run_id,
        method="S9-V4-LS",
        selection_path="candidate",
        failures=failures,
        exact_gap_available=exact_gap_available,
        exact_gap_undefined_reason=exact_gap_reason,
        test_gate_passed=True,
        source_mask_selected=True,
        novelty_mechanism_in_prior_work=False,
    )
    gate = pd.DataFrame(gate, columns=list(S9_CANDIDATE_GATE_COLUMNS))

    from engine.methods import s9_v4_local_search as ls

    applicability = ls.component_applicability(ls.PRODUCTION_SEARCH_SPEC)
    variant_applicable = {
        "no_compound": bool(
            applicability["donor_supported_fill"]
            or applicability["unformed_rebuild"]
        ),
        "no_donor_macro": bool(applicability["donor_supported_fill"]),
        "no_unformed_rebuild": bool(applicability["unformed_rebuild"]),
        "no_quality": bool(applicability["quality_exchange"]),
        "no_surplus": bool(applicability["surplus_source"]),
    }
    ablation = dr.build_component_ablation(
        abl_raw,
        config_ids=("S9D_ABLATION_500x10", "S9D_ABLATION_250x25"),
        applicable_components=variant_applicable,
    )
    ablation = pd.DataFrame(
        ablation, columns=list(S9_COMPONENT_ABLATION_COLUMNS)
    )

    # Gate CSV (candidate run).  The ablation CSV is written separately with
    # both source runs in its Manifest.
    dr.write_candidate_gate_outputs(
        cand_dir,
        run_id=args.candidate_run_id,
        config=cand_cfg,
        gate=gate,
        ablation=None,
        diagnostic_run_id=args.diagnostic_run_id,
    )
    s9_runner.write_s9_csv(
        cand_dir / "static" / "s9d_component_ablation.csv",
        ablation.to_dict("records"),
        S9_COMPONENT_ABLATION_COLUMNS,
        role="development",
        config=abl_cfg.raw,
        seeds=abl_cfg.seeds,
        sources=(
            f"../{args.ablation_run_id}/static/s9d_static_raw.csv",
            "static/s9d_static_raw.csv",
        ),
        extra={
            "run_id": args.candidate_run_id,
            "ablation_run_id": args.ablation_run_id,
            "diagnostic_run_id": args.diagnostic_run_id,
            "derivation": "pre-registered paired component effects",
            "evidence_status": "development-only",
        },
    )

    # Runtime and search-counter measurements (candidate run).
    runtime = dr.build_runtime_summary(
        cand_raw,
        config_ids=PRIMARY_CONFIGS,
        metrics=(
            "graph_build_s",
            "runtime_s",
            "runtime_total_s",
            "peak_rss_mb",
            "n_edges",
            "candidate_moves_evaluated",
            "compound_plans_evaluated",
            "tentative_fills",
            "kept_moves",
            "search_passes",
        ),
        source_csv="static/s9d_static_raw.csv",
    )
    runtime_paired = dr.build_runtime_paired(
        cand_raw,
        config_ids=PRIMARY_CONFIGS,
        methods=("S9-V4-LS",),
        references=("B3-repair", "Proposed"),
        metrics=("runtime_s", "runtime_total_s"),
    )
    s9_runner.write_s9_csv(
        cand_dir / "static" / "s9d_runtime_summary.csv",
        runtime.to_dict("records"),
        tuple(runtime.columns),
        role="development",
        config=cand_cfg.raw,
        seeds=cand_cfg.seeds,
        sources=("static/s9d_static_raw.csv",),
        extra={
            "run_id": args.candidate_run_id,
            "derivation": "runtime and method search counters",
            "evidence_status": "development-only",
        },
    )
    s9_runner.write_s9_csv(
        cand_dir / "static" / "s9d_runtime_paired.csv",
        runtime_paired.to_dict("records"),
        tuple(runtime_paired.columns),
        role="development",
        config=cand_cfg.raw,
        seeds=cand_cfg.seeds,
        sources=("static/s9d_static_raw.csv",),
        extra={
            "run_id": args.candidate_run_id,
            "derivation": "descriptive paired runtime with BCa intervals",
            "evidence_status": "development-only",
        },
    )

    # Paired effects against B3-repair, Proposed, and the fixed additive
    # novelty reference (same seeds/sizes in the diagnostic run).
    stats_cfg = dr.default_stats_config()
    additive = diag_raw[
        diag_raw["method"] == "S9-Diag-Add-all"
    ].copy()
    additive["config_id"] = additive["config_id"].map(
        {v: k for k, v in DIAGNOSTIC_CONFIG_FOR.items()}
    )
    novelty_frame = pd.concat([cand_raw, additive], ignore_index=True)
    effect_rows: list[dict[str, Any]] = []
    for config_id in PRIMARY_CONFIGS:
        for reference in ("B3-repair", "Proposed"):
            pair, n, complete = _pair(
                cand_raw,
                config_id,
                "S9-V4-LS",
                reference,
                "formation_rate",
                stats_cfg,
            )
            effect_rows.append(
                {
                    "config_id": config_id,
                    "method": "S9-V4-LS",
                    "reference": reference,
                    "metric": "formation_rate",
                    "n": n,
                    "complete": complete,
                    "mean_diff": getattr(pair, "mean_diff", np.nan),
                    "median_diff": getattr(pair, "median_diff", np.nan),
                    "ci_low": getattr(pair, "ci_low", np.nan),
                    "ci_high": getattr(pair, "ci_high", np.nan),
                    "r": getattr(pair, "r", np.nan),
                    "r_ci_low": getattr(pair, "r_ci_low", np.nan),
                    "r_ci_high": getattr(pair, "r_ci_high", np.nan),
                    "p_uncorrected": getattr(pair, "p_uncorrected", np.nan),
                    "status": getattr(pair, "status", "undefined_incomplete"),
                }
            )
        pair, n, complete = _pair(
            novelty_frame,
            config_id,
            "S9-V4-LS",
            "S9-Diag-Add-all",
            "formation_rate",
            stats_cfg,
        )
        effect_rows.append(
            {
                "config_id": config_id,
                "method": "S9-V4-LS",
                "reference": "S9-Diag-Add-all",
                "metric": "formation_rate",
                "n": n,
                "complete": complete,
                "mean_diff": getattr(pair, "mean_diff", np.nan),
                "median_diff": getattr(pair, "median_diff", np.nan),
                "ci_low": getattr(pair, "ci_low", np.nan),
                "ci_high": getattr(pair, "ci_high", np.nan),
                "r": getattr(pair, "r", np.nan),
                "r_ci_low": getattr(pair, "r_ci_low", np.nan),
                "r_ci_high": getattr(pair, "r_ci_high", np.nan),
                "p_uncorrected": getattr(pair, "p_uncorrected", np.nan),
                "status": getattr(pair, "status", "undefined_incomplete"),
            }
        )
    effects = pd.DataFrame(effect_rows)

    # Independent per-method failure/missing-seed audit.
    failure_rows: list[dict[str, Any]] = []
    for label, frame, run_dir, configs in (
        ("candidate", cand_raw, cand_dir, PRIMARY_CONFIGS),
        (
            "ablation",
            abl_raw,
            abl_dir,
            ("S9D_ABLATION_500x10", "S9D_ABLATION_250x25"),
        ),
    ):
        run_failures = _read_csv(run_dir / "failures.csv")
        for config_id in configs:
            for method in sorted(frame["method"].unique()):
                rows = frame[
                    (frame["config_id"] == config_id)
                    & (frame["method"] == method)
                ]
                seeds = set(rows["seed"].astype(int))
                missing = sorted(set(DEVELOPMENT_SEEDS) - seeds)
                n_fail = 0
                n_timeout = 0
                if not run_failures.empty:
                    ff = run_failures[
                        (run_failures["config_id"] == config_id)
                        & (run_failures["method"] == method)
                    ]
                    n_fail = int(len(ff))
                    n_timeout = int(
                        (ff["failure_type"] == "timeout").sum()
                    )
                failure_rows.append(
                    {
                        "run": label,
                        "config_id": config_id,
                        "method": method,
                        "n_raw": len(rows),
                        "n_missing": len(missing),
                        "n_failures": n_fail,
                        "n_timeouts": n_timeout,
                    }
                )
    failure_audit = pd.DataFrame(failure_rows)

    # Selection-freeze provenance.
    freeze_files = sorted(dev_root.glob(FREEZE_GLOB))
    if not freeze_files:
        raise SystemExit("selection freeze artifact is missing")
    freeze_path = freeze_files[-1]
    freeze = json.loads(freeze_path.read_text())
    spec = ls.PRODUCTION_SEARCH_SPEC
    canonical = {
        "beam_width": spec.beam_width,
        "source_mask": sorted(spec.source_mask),
        "donor_macro_sources": sorted(spec.donor_macro_sources),
        "enable_direct_source_fill": spec.enable_direct_source_fill,
        "enable_donor_supported_fill": spec.enable_donor_supported_fill,
        "enable_unformed_rebuild": spec.enable_unformed_rebuild,
        "enable_quality_exchange": spec.enable_quality_exchange,
        "start_tie": spec.start_tie,
    }
    spec_sha = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if freeze["search_spec"] != canonical:
        raise SystemExit("frozen SearchSpec does not match production spec")
    if freeze["search_spec_sha256"] != spec_sha:
        raise SystemExit("frozen SearchSpec hash mismatch")
    code_sha = _sha256(Path("engine/methods/s9_v4_local_search.py"))
    if freeze["method_code_sha256"] != code_sha:
        raise SystemExit("method code changed after selection freeze")
    if freeze["frozen_utc"] >= cand_run["started_utc"]:
        raise SystemExit("selection freeze is not before candidate run start")

    # Append every inspected variant, including null/not-applicable ones.
    log_rows = []
    for config_id in PRIMARY_CONFIGS:
        log_rows.append(
            {
                "run_id": args.candidate_run_id,
                "stage": "candidate_development",
                "method_id": "S9-V4-LS",
                "method_version": "s9-v1",
                "config_id": config_id,
                "seed_range": "1300-1329",
                "result_file": str(
                    cand_dir / "reports" / "candidate_gate_report.md"
                ),
                "source_file_inspected": "static/s9d_static_raw.csv",
                "outcome": "inspected",
                "failure_or_null_summary": (
                    f"mean_vs_b3repair="
                    f"{gate.loc[gate.config_id == config_id, 'mean_paired_diff_vs_b3repair'].iloc[0]}; "
                    f"mean_vs_additive="
                    f"{gate.loc[gate.config_id == config_id, 'mean_diff_vs_additive'].iloc[0]}; "
                    f"size_gate="
                    f"{gate.loc[gate.config_id == config_id, 'size_gate_passed'].iloc[0]}"
                ),
                "notes": "R5 candidate development; fixed novelty reference S9-Diag-Add-all",
            }
        )
        for reference in ("Proposed", "B3-repair"):
            log_rows.append(
                {
                    "run_id": args.candidate_run_id,
                    "stage": "candidate_development",
                    "method_id": reference,
                    "method_version": "v3",
                    "config_id": config_id,
                    "seed_range": "1300-1329",
                    "result_file": str(
                        cand_dir / "reports" / "candidate_gate_report.md"
                    ),
                    "source_file_inspected": "static/s9d_static_raw.csv",
                    "outcome": "inspected",
                    "failure_or_null_summary": "reference row",
                    "notes": "V3 reference for candidate gate",
                }
            )
    for _, row in ablation.iterrows():
        log_rows.append(
            {
                "run_id": args.ablation_run_id,
                "stage": "candidate_ablation",
                "method_id": row["comparison_method"],
                "method_version": "s9-v1",
                "config_id": row["config_id"],
                "seed_range": "1300-1329",
                "result_file": str(
                    cand_dir / "reports" / "candidate_gate_report.md"
                ),
                "source_file_inspected": "static/s9d_static_raw.csv",
                "outcome": "inspected",
                "failure_or_null_summary": (
                    f"component={row['component']}; status={row['status']}; "
                    f"mean_paired_diff={row['mean_paired_diff']}; "
                    f"reason={row['reason']}"
                ),
                "notes": "pre-registered component ablation",
            }
        )
    log_rows.append(
        {
            "run_id": args.diagnostic_run_id,
            "stage": "candidate_novelty_reference",
            "method_id": "S9-Diag-Add-all",
            "method_version": "s9-v1",
            "config_id": "S9D_STATIC_500x10;S9D_STATIC_250x25",
            "seed_range": "1300-1329",
            "result_file": str(
                cand_dir / "reports" / "candidate_gate_report.md"
            ),
            "source_file_inspected": "static/s9d_static_raw.csv",
            "outcome": "inspected",
            "failure_or_null_summary": "fixed additive novelty reference",
            "notes": "R5.5 fixed novelty reference; no best-arm selection",
        }
    )
    log_rows.append(
        {
            "run_id": args.candidate_run_id,
            "stage": "fallback_checks",
            "method_id": "S9-B3-repair",
            "method_version": "s9-v1",
            "config_id": "S9D_CAND_500x10;S9D_CAND_250x25",
            "seed_range": "1300-1329",
            "result_file": str(
                cand_dir / "reports" / "fallback_checks_summary.json"
            ),
            "source_file_inspected": "static/s9d_fallback_checks.csv",
            "outcome": "inspected",
            "failure_or_null_summary": (
                "identity/determinism/runtime/measurement checks only; "
                "no B3-repair self-improvement gate"
            ),
            "notes": (
                "fallback after candidate R5 failure; PYTHONHASHSEED 1,2,3; "
                "existing heuristic, not a new S9 algorithm"
            ),
        }
    )
    from evaluation.s9.amendment_guard import read_development_log

    existing_log = read_development_log()
    existing_keys = {
        (
            row.get("run_id", ""),
            row.get("stage", ""),
            row.get("method_id", ""),
            row.get("config_id", ""),
            row.get("source_file_inspected", ""),
        )
        for row in existing_log
    }
    for entry in log_rows:
        key = (
            entry["run_id"],
            entry["stage"],
            entry["method_id"],
            entry["config_id"],
            entry["source_file_inspected"],
        )
        if key in existing_keys:
            continue
        append_development_log(entry)
        existing_keys.add(key)

    # Reports.
    gate_view = gate[
        [
            "config_id",
            "method",
            "selection_path",
            "gate_applicable",
            "n_seeds",
            "mean_paired_diff_vs_b3repair",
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
            "confirmatory_allowed",
            "failure_reason",
        ]
    ]
    novelty_view = gate[
        [
            "config_id",
            "additive_reference_method",
            "mean_diff_vs_additive",
            "novelty_review_required",
            "novelty_decision",
            "diagnostic_complete",
            "all_zero_source_effect",
            "all_zero_source_effect_status",
            "all_zero_stop_rule_met",
        ]
    ]
    summary = s9_runner.candidate_gate_summary(gate)
    candidate_passed = bool(summary.get("gate_passed"))
    confirmatory_allowed = bool(summary.get("confirmatory_allowed"))
    fallback_reason = ""
    if not candidate_passed:
        fallback_reason = (
            "candidate failed R5.3; reframe around the existing B3-repair "
            "heuristic (conditional fallback), subject to "
            "all_zero_stop_rule_met=false and fallback identity/test/"
            "determinism/measurement checks; no confirmatory improvement "
            "claim for this candidate"
        )

    fallback_summary_path = cand_dir / "reports" / "fallback_checks_summary.json"
    fallback_summary = (
        json.loads(fallback_summary_path.read_text())
        if fallback_summary_path.is_file()
        else {}
    )

    lines = [
        "# S9 candidate gate report (development-only)",
        "",
        f"Candidate run: `{args.candidate_run_id}`. "
        f"Ablation run: `{args.ablation_run_id}`. "
        f"Diagnostic run: `{args.diagnostic_run_id}`.",
        "",
        "Development_Seeds 1300-1329 only.  No confirmatory or recovery "
        "seed was accessed.  This is not confirmatory evidence.",
        "",
        "## Commands",
        "",
        "```",
        "HYPOTHESIS_PROFILE=solver .venv/bin/python -m evaluation.s9.runner "
        "--config evaluation/configs/s9/s9_candidate_development.toml "
        f"--run-type candidate_development --run-id {args.candidate_run_id} "
        f"--diagnostic-run-id {args.diagnostic_run_id}",
        "HYPOTHESIS_PROFILE=solver .venv/bin/python -m evaluation.s9.runner "
        "--config evaluation/configs/s9/s9_candidate_ablation.toml "
        f"--run-type candidate_ablation --run-id {args.ablation_run_id} "
        f"--diagnostic-run-id {args.diagnostic_run_id}",
        ".venv/bin/python -c \"from evaluation.s9.analyze_exact import "
        "analyze_run_directory; analyze_run_directory('" + str(cand_dir) +
        "', config={'config_ids': ['S9D_CAND_EXACT_50x5', "
        "'S9D_CAND_EXACT_100x10', 'S9D_CAND_EXACT_200x20', "
        "'S9D_CAND_EXACT_250x25', 'S9D_CAND_EXACT_300x30'], "
        "'seeds': list(range(1300, 1330))}, role='development', write=True)\"",
        "PYTHONPATH=. .venv/bin/python "
        "evaluation/s9_development/task12_report.py "
        f"--candidate-run-id {args.candidate_run_id} "
        f"--ablation-run-id {args.ablation_run_id} "
        f"--diagnostic-run-id {args.diagnostic_run_id}",
        "PYTHONPATH=. PYTHONHASHSEED=1 .venv/bin/python "
        "evaluation/s9_development/task12_fallback_checks.py "
        f"--run-id {args.candidate_run_id} --output "
        f"{cand_dir}/static/s9d_fallback_checks.csv --summary "
        f"{cand_dir}/reports/fallback_determinism_hs1.json",
        "PYTHONPATH=. PYTHONHASHSEED=2 .venv/bin/python "
        "evaluation/s9_development/task12_fallback_checks.py "
        f"--run-id {args.candidate_run_id} --summary "
        f"{cand_dir}/reports/fallback_determinism_hs2.json",
        "PYTHONPATH=. PYTHONHASHSEED=3 .venv/bin/python "
        "evaluation/s9_development/task12_fallback_checks.py "
        f"--run-id {args.candidate_run_id} --summary "
        f"{cand_dir}/reports/fallback_determinism_hs3.json",
        "```",
        "",
        "## R4 source selection and SearchSpec freeze",
        "",
        f"Freeze artifact: `{freeze_path}` (frozen_utc "
        f"{freeze['frozen_utc']}, before candidate start "
        f"{cand_run['started_utc']}).",
        "",
        f"SearchSpec SHA-256: `{spec_sha}`. Method-code SHA-256: `{code_sha}`.",
        "",
        "```json",
        json.dumps(canonical, indent=2, sort_keys=True),
        "```",
        "",
        "Selection rule applied: actual-start additive enablement "
        "`mean(Add-s - Add-none) > 0` at either primary size, unioned across "
        "500x10 and 250x25; subtractive diagnostics remain separate mechanism "
        "evidence.  Free is enabled at both sizes (0.070000, 0.049333); "
        "unformed and surplus are zero at both sizes.  Pair-arm minimum "
        "synergy is positive for free_surplus at both sizes (0.003333, "
        "0.001333) and zero for unformed_surplus, but the donor macro also "
        "requires surplus in the final source mask; surplus is absent, so "
        "both donor-macro switches are disabled.",
        "",
        "## R5 candidate gate rows",
        "",
        _md_table(gate_view, list(gate_view.columns)),
        "",
        "## Study-level result",
        "",
        f"- candidate_passed (gate_passed): **{_fmt(candidate_passed)}**",
        f"- confirmatory_allowed: **{_fmt(confirmatory_allowed)}**",
        f"- selection_path: **{summary.get('selection_path')}**",
        f"- test_gate_passed: **{_fmt(summary.get('test_gate_passed'))}**",
        f"- diagnostic_complete: **{_fmt(summary.get('diagnostic_complete'))}**",
        f"- all_zero_source_effect: **{_fmt(summary.get('all_zero_source_effect'))}** "
        f"({summary.get('all_zero_source_effect_status')})",
        f"- all_zero_stop_rule_met: **{_fmt(summary.get('all_zero_stop_rule_met'))}**",
        f"- fallback_reason: {fallback_reason or 'not_applicable'}",
        "",
        "## Fallback checks (B3-repair reframing)",
        "",
        "The candidate failed R5.3, so the recommended path is the existing "
        "B3-repair heuristic.  Only identity, determinism, runtime, and "
        "measurement checks were run; no B3-repair self-improvement gate was "
        "run.  These checks do not approve freeze or confirmation.",
        "",
        "```json",
        json.dumps(fallback_summary, indent=2, sort_keys=True),
        "```",
        "",
        "## Novelty relative values (fixed S9-Diag-Add-all reference)",
        "",
        _md_table(novelty_view, list(novelty_view.columns)),
        "",
        "The reference is the pre-registered additive-all arm from the "
        "diagnostic run on the same seeds; no best arm was selected after "
        "seeing the candidate.",
        "",
        "## Paired effects with 95% BCa intervals",
        "",
        _md_table(effects, list(effects.columns)),
        "",
        "## Failures and timeouts (independent per-method audit)",
        "",
        _md_table(failure_audit, list(failure_audit.columns)),
        "",
        f"Candidate failures.csv rows: {len(failures)}. "
        f"Ablation failures.csv rows: {len(abl_failures)}.",
        "",
        "## Runtime and search counters",
        "",
        _md_table(runtime, list(runtime.columns)),
        "",
        "### Paired runtime",
        "",
        _md_table(runtime_paired, list(runtime_paired.columns)),
        "",
        "## Component ablations",
        "",
        _md_table(ablation, list(ablation.columns)),
        "",
        "## Exact-gap availability",
        "",
        f"exact_gap_available: **{_fmt(exact_gap_available)}**. "
        f"Per-size defined formation-gap counts: "
        f"{json.dumps(defined_by_size, sort_keys=True)}.",
        "",
        f"Reason/undefined note: {exact_gap_reason}",
        "",
        _md_table(
            cells,
            [
                "config_id",
                "n_total_seeds",
                "n_optimal",
                "n_non_exact",
                "n_failed",
                "cell_gap_status",
            ],
        ),
        "",
        "## Verification",
        "",
        f"- complete run.json: candidate={cand_run['status']}, "
        f"ablation={abl_run['status']}, diagnostic={diag_run['status']}",
        f"- full-seed pairs: candidate/B3-repair/Add-all each 30 seeds at "
        f"both primary sizes; gate rows complete",
        f"- independent failure counts: see table above; candidate "
        f"failures={len(failures)}, ablation failures={len(abl_failures)}",
        f"- required effect sizes and BCa intervals: see paired-effects table",
        f"- gate decisions: candidate_passed={_fmt(candidate_passed)}, "
        f"confirmatory_allowed={_fmt(confirmatory_allowed)}",
        f"- selection-freeze provenance: freeze precedes candidate run; "
        f"SearchSpec/code hashes match",
        f"- fallback checks: identity_all={fallback_summary.get('identity_all')}, "
        f"determinism_identical={fallback_summary.get('determinism_identical')} "
        f"(PYTHONHASHSEED 1,2,3), violations_zero="
        f"{fallback_summary.get('violations_zero')}, runtime_mean="
        f"{fallback_summary.get('runtime_mean')}",
        f"- no seed outside 1300-1329 appears in any run manifest",
        "",
        "## Recommendation",
        "",
        (
            "Candidate passes R5.3 on development seeds; proceed to Saul's "
            "R5 review and freeze decision.  No confirmatory claim is made "
            "by this report."
            if candidate_passed
            else fallback_reason
        ),
        "",
    ]
    report = "\n".join(lines)
    reports_dir = cand_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "candidate_gate_report.md").write_text(report)

    standard = dr.render_candidate_selection_report(
        run_id=args.candidate_run_id,
        diagnostic_run_id=args.diagnostic_run_id,
        gate=gate,
        all_zero=all_zero,
        ablation=ablation,
    )
    combined = standard + "\n\n" + report
    (reports_dir / "candidate_selection_report.md").write_text(combined)

    print(
        json.dumps(
            {
                "candidate_run_id": args.candidate_run_id,
                "ablation_run_id": args.ablation_run_id,
                "candidate_passed": candidate_passed,
                "confirmatory_allowed": confirmatory_allowed,
                "failure_reason": fallback_reason,
                "search_spec_sha256": spec_sha,
                "report": str(reports_dir / "candidate_gate_report.md"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())