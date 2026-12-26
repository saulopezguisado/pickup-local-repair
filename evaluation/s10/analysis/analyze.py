"""Single entry point of the S10 analysis (design P6).

``PYTHONPATH=. .venv/bin/python -m evaluation.s10.analysis.analyze <subcommand> --run-dir <dir>``

Registered here: ``final`` (the main tables on Final_Seeds 1700 to 1899) and ``dev-timing`` (timing of a
smoke or pilot run, R8.7). Tasks 10 and 11 register ``dev-shares``, ``identity``, ``repro`` and
``diagnostic``.

Every refusal happens before any file is written: a second run id (R17.7), a development, repro or
diagnostic run given to the final tables (R15.6, R20.7), an incomplete run, scripts that differ from the
hashes recorded in S10_Amendment_V2 (R16.11), or a planned Replication with neither a Raw_Row nor a
failure row (R19.1).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from evaluation.s10 import constants as C
from evaluation.s10.analysis.baseline_change import build_change_from_baseline
from evaluation.s10.analysis.common import (
    AnalysisError,
    Plan,
    RunData,
    ScriptHashError,
    check_completeness,
    excluded_failures,
    load_run,
    split_seed_blocks,
)
from evaluation.s10.analysis.extension import (
    build_extension_analysis,
    extension_seeds_from_v2,
    run_dev_shares,
    write_extension_outputs,
)
from evaluation.s10.analysis.families import build_all_families
from evaluation.s10.analysis.figures import write_factor_figures
from evaluation.s10.analysis.rules import build_reading_rules
from evaluation.s10.analysis.tables import (
    build_arrivals_cancellations,
    build_counters,
    build_eligibility_network,
    build_factor_tables,
    build_overlaps,
    build_rolling_status,
)
from evaluation.s10.analysis.reliability import build_method_order, build_reliability, build_summary
from evaluation.s10.analysis.timing import (
    build_failures_table,
    build_projection,
    build_slow_list,
    build_timing,
)
from evaluation.s10.outputs import ManifestContext, OutputWriter
from evaluation.s9.analyze_static import default_stats_config
from evaluation.stats import StatsConfig

__all__ = ["check_script_hashes", "main", "run_dev_timing", "run_final", "run_report"]

ANALYSIS_DIR = "analysis"


def check_script_hashes(v2: Mapping[str, Any], repo_root: str | Path = C.REPO_ROOT) -> dict[str, str]:
    """Refuse unless every file under ``evaluation/s10/analysis/`` has the SHA-256 recorded in V2 (R16.11)."""
    from evaluation.s10.guards.freeze import s10_file_hashes

    recorded = v2.get("analysis_script_sha256")
    if not isinstance(recorded, Mapping) or not recorded:
        raise ScriptHashError("S10_Amendment_V2 records no analysis_script_sha256; final tables are refused")
    current = s10_file_hashes(repo_root)["analysis"]
    problems = [f"{p}: changed" for p in sorted(recorded) if p in current and current[p] != recorded[p]]
    problems += [f"{p}: recorded but absent" for p in sorted(set(recorded) - set(current))]
    problems += [f"{p}: present but not recorded" for p in sorted(set(current) - set(recorded))]
    if problems:
        raise ScriptHashError("analysis scripts differ from S10_Amendment_V2 (R16.11): " + "; ".join(problems))
    return dict(current)


def _cancel_probs() -> dict[str, float]:
    """``cancel_prob`` of each Cell from its own resolved config (the S9 summary leaves it empty)."""
    from evaluation.s10.config import load_cells

    return {c.config_id: float(c.sim_params.cancel_prob) for c in load_cells("pilot")}


def _plan_for(run: RunData, plan: Optional[Plan]) -> Plan:
    if plan is not None:
        return plan
    if tuple(run.cells) != tuple(C.CELL_IDS):
        raise AnalysisError(
            f"run {run.run_id!r} lists {len(run.cells)} Cells; the final study has all 21 in one run id (R17.5)"
        )
    return Plan.final()


def _completeness_table(raw_final: pd.DataFrame, failures: pd.DataFrame, plan: Plan) -> pd.DataFrame:
    fail = excluded_failures(failures)
    records = []
    for cell in plan.cells:
        for method in plan.methods(cell):
            n_raw = int(((raw_final["config_id"] == cell) & (raw_final["method"] == method)).sum()) if not raw_final.empty else 0
            raw_seeds = (
                set(raw_final.loc[(raw_final["config_id"] == cell) & (raw_final["method"] == method), "seed"].astype(int))
                if not raw_final.empty
                else set()
            )
            f = fail[(fail["config_id"] == cell) & (fail["method"] == method)] if not fail.empty else fail
            fail_seeds = {int(s) for s in pd.to_numeric(f["seed"], errors="coerce").dropna()} & set(plan.planned_seeds)
            only = fail_seeds - raw_seeds
            records.append(
                {
                    "config_id": cell,
                    "method": method,
                    "n_planned": plan.n_planned,
                    "n_raw": n_raw,
                    "n_failure_only": len(only),
                    "n_unaccounted": plan.n_planned - len(raw_seeds & set(plan.planned_seeds)) - len(only),
                }
            )
    return pd.DataFrame.from_records(records)


def _context(run: RunData, plan: Plan, hashes: Mapping[str, str], v2_sha: str, label: str) -> ManifestContext:
    return ManifestContext(
        run_id=run.run_id,
        run_type=run.run_type,
        config_ids=tuple(plan.cells),
        amendment_v2_sha256=v2_sha,
        analysis_script_sha256=dict(hashes),
        evidence_label=label,
        seeds=tuple(plan.planned_seeds),
    )


def _write(writer: OutputWriter, name: str, frame: pd.DataFrame, sources: Sequence[Path], *, label: str, row_filter: str, derivation: str) -> Path:
    return writer.write_csv(
        f"{ANALYSIS_DIR}/{name}",
        frame.to_dict(orient="records"),
        list(frame.columns),
        sources=list(sources),
        row_filter=row_filter,
        derivation=derivation,
        evidence_label=label,
    )


def run_final(
    run_dir: str | Path,
    *,
    v2: Optional[Mapping[str, Any]],
    v2_sha256: str = "",
    plan: Optional[Plan] = None,
    stats_cfg: Optional[StatsConfig] = None,
    repo_root: str | Path = C.REPO_ROOT,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    enforce_hashes: bool = True,
    strict_header: bool = True,
    cancel_probs: Optional[Mapping[str, float]] = None,
    extension_seeds_by_cell: Optional[Mapping[str, Sequence[int]]] = None,
) -> list[Path]:
    """Write the main Final_Seeds tables of one complete final run. Returns the CSV paths written.

    The ``*_extended.csv`` tables are written for the Cells that V2 gives Extension_Seeds
    (``extension_seeds_by_cell`` overrides V2 in tests).
    """
    run = load_run(run_dir, allowed_run_types=("final",), strict_header=strict_header)
    if enforce_hashes:
        if v2 is None:
            raise ScriptHashError("the final analysis needs S10_Amendment_V2 (R16.11)")
        hashes = check_script_hashes(v2, repo_root)
    else:
        hashes = {}
    the_plan = _plan_for(run, plan)
    cfg = stats_cfg if stats_cfg is not None else default_stats_config()

    raw_final, raw_ext = split_seed_blocks(run.raw)
    check_completeness(raw_final, run.failures, the_plan)
    if cancel_probs is None:
        try:
            cancel_probs = _cancel_probs()
        except Exception:  # a test plan with Cell ids outside Table 1
            cancel_probs = {}

    reliability = build_reliability(raw_final, run.failures, the_plan, cancel_probs=cancel_probs)
    sources = [*run.raw_files, run.run_dir / "failures.csv"]
    summary = build_summary(
        raw_final, run.failures, the_plan, reliability, cancel_probs=cancel_probs, source_csv=str(run.run_dir / "raw")
    )
    order = build_method_order(summary, the_plan)
    family_stats, family_holm = build_all_families(raw_final, reliability, the_plan, cfg)
    reading_rules = build_reading_rules(raw_final, family_stats, the_plan, cfg)
    ext_seeds = dict(extension_seeds_by_cell) if extension_seeds_by_cell is not None else extension_seeds_from_v2(v2)
    extension = (
        build_extension_analysis(
            pd.concat([raw_final, raw_ext], ignore_index=True), run.failures, the_plan, ext_seeds, reliability, family_stats, cfg
        )
        if ext_seeds is not None
        else None
    )
    change = build_change_from_baseline(raw_final, the_plan, cfg)
    timing = build_timing(raw_final, the_plan)
    slow = build_slow_list(run.raw, run.failures)
    failures_table = build_failures_table(run.failures)
    completeness = _completeness_table(raw_final, run.failures, the_plan)

    writer = OutputWriter(
        run.run_dir,
        _context(run, the_plan, hashes, v2_sha256, "exploratory"),
        development_root=development_root,
        results_root=results_root,
        repo_dir=repo_root,
    )
    seed_rule = (
        f"seed in {the_plan.planned_seeds[0]}..{the_plan.planned_seeds[-1]}; "
        f"{len(raw_ext)} Extension_Seed rows dropped before any count"
    )
    out = [
        _write(writer, "s10_completeness.csv", completeness, sources, label="descriptive", row_filter=seed_rule,
               derivation="planned Replications versus Raw_Rows and failure rows (R19.1)"),
        _write(writer, "s10_reliability.csv", reliability, sources, label="exploratory", row_filter=seed_rule,
               derivation="S9 build_recovery_reliability per Cell; gate 168 of 200 (R12.1, R12.5)"),
        _write(writer, "s10_summary.csv", summary, sources, label="exploratory", row_filter=seed_rule,
               derivation="S9 build_recovery_summary per Cell plus S10 columns (R10.3 to R10.5, R8.12)"),
        _write(writer, "s10_method_order.csv", order, sources, label="descriptive", row_filter=seed_rule,
               derivation="order by Mean_Per_Seed_Recovery, ties by method id (R11.12)"),
        _write(writer, "s10_family_stats.csv", family_stats, sources, label="exploratory", row_filter=seed_rule,
               derivation="LR minus each other method; Holm within the Cell_Family only (R11.1 to R11.7)"),
        _write(writer, "s10_family_holm_check.csv", family_holm, sources, label="exploratory", row_filter=seed_rule,
               derivation="independent Holm recomputation, tolerance 1e-15 (R11.7)"),
        _write(writer, "s10_change_from_baseline.csv", change, sources, label="descriptive", row_filter=seed_rule,
               derivation="Cell minus Baseline_Cell, same method, paired by seed; uncorrected p (R11.8 to R11.10)"),
        _write(writer, "s10_timing.csv", timing, sources, label="descriptive", row_filter=seed_rule,
               derivation="mean and maximum runtime_s and replication_wall_s (R8.12)"),
        _write(writer, "s10_slow_replications.csv", slow, sources, label="descriptive", row_filter="all rows of the run",
               derivation="runtime_s above 150 s and every timeout (R8.9, R8.11)"),
        _write(writer, "s10_failures_table.csv", failures_table, sources, label="descriptive", row_filter="every failure row",
               derivation="failures.csv by Cell, method, seed and reason (R17.8, R17.9)"),
        _write(writer, "s10_reading_rules.csv", reading_rules, sources, label="exploratory", row_filter=seed_rule,
               derivation="decision tables of R21.2 to R21.8 applied as written; one row per Cell, rule and pair (R21.9)"),
    ]
    counters = build_counters(raw_final, the_plan)
    eligibility = build_eligibility_network(raw_final, the_plan, cfg)
    arrivals = build_arrivals_cancellations(raw_final, the_plan, cancel_probs=cancel_probs)
    overlaps = build_overlaps(raw_final, the_plan)
    rolling = build_rolling_status(raw_final, the_plan)
    out.extend(
        [
            _write(writer, "s10_counters.csv", counters, sources, label="descriptive", row_filter=seed_rule,
                   derivation="totals of every Counter per Cell and method with its unit (R9.18)"),
            _write(writer, "s10_eligibility_network.csv", eligibility, sources, label="descriptive", row_filter=seed_rule,
                   derivation="eligible edges per Cell, paired difference from the Baseline_Cell with BCa (R5.16)"),
            _write(writer, "s10_arrivals_cancellations.csv", arrivals, sources, label="descriptive", row_filter=seed_rule,
                   derivation="arrivals, arrivals per initial player and cancellations per Cell (R3.11, R7.6)"),
            _write(writer, "s10_overlaps.csv", overlaps, sources, label="descriptive", row_filter=seed_rule,
                   derivation="Same_Pitch_Overlap_Pairs per Cell (R3.9)"),
            _write(writer, "s10_rolling_solver_status.csv", rolling, sources, label="descriptive", row_filter=seed_rule,
                   derivation="Rolling solves by status per Cell from the solver trace (R4.8)"),
        ]
    )
    factor_tables = build_factor_tables(change, the_plan, raw_final)
    factor_paths: dict[str, Path] = {}
    for slug, table in factor_tables.items():
        factor_paths[slug] = _write(
            writer, f"s10_factor_{slug}.csv", table, sources, label="descriptive", row_filter=seed_rule,
            derivation="change from the Baseline_Cell for the Cells of one factor (R18.8)",
        )
        out.append(factor_paths[slug])
    # The PNGs (figures/) are not in the returned CSV list; each has its Manifest beside it.
    write_factor_figures(writer, factor_tables, factor_paths, row_filter=seed_rule)
    if extension is not None:
        out.extend(write_extension_outputs(writer, extension, sources, row_filter=f"{seed_rule}; extension seeds kept"))
    return out


def run_dev_timing(
    run_dir: str | Path,
    *,
    plan: Optional[Plan] = None,
    repo_root: str | Path = C.REPO_ROOT,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    strict_header: bool = True,
    planned_seeds_by_cell: Optional[Mapping[str, int]] = None,
    mean_shadow_wall_s: Optional[float] = None,
    gate_time_s: Optional[float] = None,
) -> list[Path]:
    """Timing of a smoke or pilot run: measured means and maxima, slow list, projection (R8.7, R8.8, R8.9)."""
    run = load_run(run_dir, allowed_run_types=("smoke", "pilot"), strict_header=strict_header)
    the_plan = plan or Plan(cells=tuple(run.cells), planned_seeds=tuple(sorted(set(run.raw["seed"].astype(int)))) or C.FINAL_SEEDS)
    # The projection is for the final plan: 200 seeds per Cell unless told otherwise.
    seeds_by_cell = dict(planned_seeds_by_cell or {c: len(C.FINAL_SEEDS) for c in the_plan.cells})
    timing = build_timing(run.raw, the_plan)
    slow = build_slow_list(run.raw, run.failures)
    projection = build_projection(
        run.raw,
        run.reference,
        the_plan,
        planned_seeds_by_cell=seeds_by_cell,
        mean_shadow_wall_s=mean_shadow_wall_s,
        gate_time_s=gate_time_s,
    )
    writer = OutputWriter(
        run.run_dir,
        _context(run, the_plan, {}, "", "development"),
        development_root=development_root,
        results_root=results_root,
        repo_dir=repo_root,
    )
    sources = [*run.raw_files, run.run_dir / "failures.csv"]
    return [
        _write(writer, "s10_timing.csv", timing, sources, label="development", row_filter="every Raw_Row of the run",
               derivation="mean and maximum runtime_s and replication_wall_s (R8.7)"),
        _write(writer, "s10_slow_replications.csv", slow, sources, label="development", row_filter="every row of the run",
               derivation="runtime_s above 150 s and every timeout (R8.9)"),
        _write(writer, "s10_projection.csv", projection, sources, label="development", row_filter="every Raw_Row of the run",
               derivation="design P7 projection from measured values; label estimate (R8.8)"),
    ]


def run_report(
    run_dir: str | Path,
    *,
    v1: Optional[Mapping[str, Any]] = None,
    v2: Optional[Mapping[str, Any]] = None,
    freeze_record: Optional[Mapping[str, Any]] = None,
    v1_commit: str = "",
    diagnostic_dir: Optional[str | Path] = None,
    stream_timing_csv: Optional[str | Path] = None,
    repo_root: str | Path = C.REPO_ROOT,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    today: Optional[str] = None,
    write_package: bool = True,
    v2_scripts: Optional[Sequence[str]] = None,
) -> list[Path]:
    """Ledger, report and package manifest of a final run whose tables exist (R13, R18.9 to R18.11, R19.5)."""
    from evaluation.s10.analysis.claims import build_ledger, claims_from_tables, write_ledger
    from evaluation.s10.analysis.package import write_package_manifest
    from evaluation.s10.analysis.report import write_report

    run = load_run(run_dir, allowed_run_types=("final",), strict_header=False)
    scripts = v2_scripts if v2_scripts is not None else (list(v2.get("analysis_script_sha256", {})) if v2 else None)
    claims = claims_from_tables(run.run_dir, run_type="final")
    rows, _ = build_ledger(claims, run.run_dir, v2_scripts=scripts, today=today, strict=True)
    writer = OutputWriter(
        run.run_dir,
        _context(run, Plan(cells=tuple(run.cells), planned_seeds=C.FINAL_SEEDS), {}, "", "descriptive"),
        development_root=development_root,
        results_root=results_root,
        repo_dir=repo_root,
    )
    sources = sorted((run.run_dir / ANALYSIS_DIR).glob("*.csv"))
    written = [write_ledger(writer, rows, sources=sources, run_type="final")]
    written.append(
        write_report(
            run.run_dir,
            development_root=development_root,
            results_root=results_root,
            run_json=run.run_json,
            v1=v1,
            v2=v2,
            freeze_record=freeze_record,
            diagnostic_dir=diagnostic_dir,
            stream_timing_csv=stream_timing_csv,
            v1_commit=v1_commit,
        )
    )
    if write_package:
        written.append(
            write_package_manifest(
                repo_root, run_dir=run.run_dir, v2=v2, development_root=development_root, results_root=results_root,
                out_path=Path(results_root) / "package_manifest.json",
            )
        )
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.s10.analysis.analyze")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("final", "dev-timing", "dev-shares", "report"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "final":
            from evaluation.s10.guards.amendments import load_v2

            try:
                v2, v2_sha = load_v2()
            except Exception as exc:  # no V2: refuse
                raise ScriptHashError(f"cannot read S10_Amendment_V2: {exc}") from exc
            written = run_final(args.run_dir, v2=v2, v2_sha256=v2_sha)
        elif args.command == "report":
            import json

            from evaluation.s10.guards.amendments import load_v2
            from evaluation.s10.guards.freeze import load_freeze_record

            try:
                v2, _ = load_v2()
            except Exception as exc:
                raise ScriptHashError(f"cannot read S10_Amendment_V2: {exc}") from exc
            v1_path = C.REPO_ROOT / C.SPEC_DIR_REL / "amendment_s10_v1.json"
            v1 = json.loads(v1_path.read_text(encoding="utf-8")) if v1_path.is_file() else None
            try:
                freeze = load_freeze_record()
            except Exception:
                freeze = None
            written = run_report(args.run_dir, v1=v1, v2=v2, freeze_record=freeze)
        elif args.command == "dev-shares":
            written = run_dev_shares(args.run_dir)
        else:
            written = run_dev_timing(args.run_dir)
    except AnalysisError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return exc.exit_code
    for path in written:
        print(path)
    return C.EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
