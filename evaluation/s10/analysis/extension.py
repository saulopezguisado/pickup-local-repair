"""Extension size, pilot shares and the extension analysis (R12.7, R12.12 to R12.15, R21.5; design P6, D1, D11).

* ``extension_plan(q)`` is the one size function N of R12.12. S10_Amendment_V2 and the analysis both use it.
* ``dev-shares`` reads a pilot run and writes, per Cell and method, the share of Pilot_Seeds with
  ``lost_games > 0`` and the projected Defined_Seeds out of 200, then q, N and the Extension_Seeds per Cell.
  Every projected number is an estimate from 30 seeds.
* The extension analysis uses all Final_Run_Seeds of a Cell that has Extension_Seeds, with the threshold applied
  as at least 168 Defined_Seeds out of the Cell's planned Final_Run_Seeds. It writes files named ``*_extended.csv``,
  labelled ``exploratory`` and shown beside the 168-of-200 result. It never feeds the 168-of-200 label (R12.11).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from evaluation.s10 import constants as C
from evaluation.s10.analysis.common import AnalysisError, Plan, excluded_failures, load_run
from evaluation.s10.analysis.families import build_cell_family, cell_family_specs
from evaluation.s10.analysis.rules import build_reading_rules, churn_per_restored_game
from evaluation.s10.guards.seeds import extension_seeds_for
from evaluation.s10.outputs import ManifestContext, OutputWriter
from evaluation.s9.analyze_recovery import recovery_defined_frame
from evaluation.s9.analyze_static import default_stats_config
from evaluation.stats import StatsConfig

__all__ = [
    "THRESHOLD_DEFINED",
    "MARGIN_Z",
    "BASE_N",
    "MAX_N",
    "STEP_N",
    "ExtensionPlan",
    "extension_plan",
    "extension_size",
    "build_pilot_shares",
    "build_extension_sizes",
    "v2_extension_fields",
    "run_dev_shares",
    "extension_seeds_from_v2",
    "build_extension_reliability",
    "build_extension_analysis",
    "write_extension_outputs",
    "EXTENSION_NOTE",
]

#: R12.12: 168 Defined_Seeds, the 1.28 margin, multiples of 50 from 200 to 600.
THRESHOLD_DEFINED = 168
MARGIN_Z = 1.28
BASE_N = 200
MAX_N = 600
STEP_N = 50
ANALYSIS_DIR = "analysis"

EXTENSION_NOTE = (
    "Extension analysis (exploratory, R12.14, R12.15). Rule: all Final_Run_Seeds of the Cell (1700 to 1899 plus "
    "its Extension_Seeds from 1900); a method meets the threshold with at least 168 Defined_Seeds out of the "
    "Cell's planned Final_Run_Seeds, a missing Replication counts against it and nothing is imputed. It is reported "
    "beside, and never replaces, the 168-of-200 result on Final_Seeds."
)

OUT_OF_REACH = "none, threshold out of reach"
MET_AT_200 = "none, projected threshold met at 200"


# ---------------------------------------------------------------------------------------
# R12.12 size function
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExtensionPlan:
    """Result of the R12.12 rule for one q (an estimate: q comes from 30 pilot seeds)."""

    q: float
    n_total: int
    reachable: bool
    extension_seeds: tuple[int, ...]
    reason: str
    label: str = "estimate"


def _meets(n: int, q: float) -> bool:
    nq = n * q
    return nq - MARGIN_Z * math.sqrt(nq * (1.0 - q)) >= THRESHOLD_DEFINED


def extension_plan(q: float) -> ExtensionPlan:
    """The smallest multiple of 50 in 200 to 600 with N q - 1.28 sqrt(N q (1 - q)) >= 168 (R12.12).

    When none exists, including q = 0, N is 200, the Cell has no Extension_Seeds and ``reachable`` is False
    (R12.13, D11). When N is 200 the projected threshold is met without extension and there are no
    Extension_Seeds either.
    """
    value = float(q)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"q must be a share in [0, 1], got {q!r}")
    for n in range(BASE_N, MAX_N + 1, STEP_N):
        if value > 0.0 and _meets(n, value):
            seeds = extension_seeds_for(n)
            reason = (
                f"q = {value:.4f}; N = {n} is the smallest multiple of 50 with N q - 1.28 sqrt(N q (1 - q)) >= 168"
                if n > BASE_N
                else f"q = {value:.4f}; the projected threshold is met at N = 200 (estimate)"
            )
            return ExtensionPlan(value, n, True, seeds, reason)
    reason = (
        "q = 0: no Pilot_Seed had a Lost_Game for the method with the lowest share; the Reliability_Threshold is "
        "out of reach in this Cell"
        if value == 0.0
        else f"q = {value:.4f}: no multiple of 50 up to 600 satisfies N q - 1.28 sqrt(N q (1 - q)) >= 168; the "
        "Reliability_Threshold is out of reach in this Cell"
    )
    return ExtensionPlan(value, BASE_N, False, (), reason)


def extension_size(q: float) -> int:
    """The Cell's total N of Final_Run_Seeds for ``q`` (200 when no Extension_Seeds are added)."""
    return extension_plan(q).n_total


# ---------------------------------------------------------------------------------------
# Pilot shares (dev-shares)
# ---------------------------------------------------------------------------------------
SHARE_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "n_pilot_planned",
    "n_pilot_raw",
    "n_lost_game_seeds",
    "share_with_lost_game",
    "projected_defined_seeds_of_200",
    "projection_label",
    "evidence_label",
)
SIZE_COLUMNS: tuple[str, ...] = (
    "config_id",
    "q",
    "q_method",
    "n_final_run_seeds",
    "extension_seeds",
    "n_extension_seeds",
    "reachable",
    "reason",
    "label",
    "evidence_label",
)


def build_pilot_shares(raw: pd.DataFrame, plan: Plan) -> pd.DataFrame:
    """Per Cell and method: share of planned Pilot_Seeds with ``lost_games > 0`` and the projection to 200 seeds.

    The denominator is the number of planned Pilot_Seeds; a missing Replication is not a seed with a Lost_Game.
    The projection is share x 200, an estimate (R12.7).
    """
    records = []
    n_planned = plan.n_planned
    seeds = set(int(s) for s in plan.planned_seeds)
    for cell in plan.cells:
        for method in plan.methods(cell):
            rows = raw[(raw["config_id"] == cell) & (raw["method"] == method)] if not raw.empty else raw
            rows = rows[rows["seed"].astype(int).isin(seeds)] if not rows.empty else rows
            lost = pd.to_numeric(rows["lost_games"], errors="coerce") if not rows.empty else pd.Series(dtype=float)
            n_lost = int((lost > 0).sum())
            share = n_lost / n_planned if n_planned else float("nan")
            records.append(
                {
                    "config_id": cell,
                    "method": method,
                    "n_pilot_planned": n_planned,
                    "n_pilot_raw": int(len(rows)),
                    "n_lost_game_seeds": n_lost,
                    "share_with_lost_game": share,
                    "projected_defined_seeds_of_200": share * BASE_N,
                    "projection_label": "estimate",
                    "evidence_label": "development",
                }
            )
    return pd.DataFrame.from_records(records, columns=list(SHARE_COLUMNS))


def build_extension_sizes(shares: pd.DataFrame, plan: Plan) -> pd.DataFrame:
    """q, N and the Extension_Seeds per Cell. q is the lowest share over the methods of the Cell_Family."""
    records = []
    for cell in plan.cells:
        sub = shares[shares["config_id"] == cell]
        by_method = {str(m): float(s) for m, s in zip(sub["method"], sub["share_with_lost_game"])}
        order = [m for m in plan.methods(cell) if m in by_method]
        if not order:
            raise AnalysisError(f"{cell}: no pilot shares")
        q_method = min(order, key=lambda m: (by_method[m], order.index(m)))
        ext = extension_plan(by_method[q_method])
        if ext.extension_seeds:
            text = f"{ext.extension_seeds[0]} to {ext.extension_seeds[-1]}"
        elif ext.reachable:
            text = MET_AT_200
        else:
            text = OUT_OF_REACH
        records.append(
            {
                "config_id": cell,
                "q": ext.q,
                "q_method": q_method,
                "n_final_run_seeds": ext.n_total,
                "extension_seeds": text,
                "n_extension_seeds": len(ext.extension_seeds),
                "reachable": ext.reachable,
                "reason": ext.reason,
                "label": "estimate-based choice (q from 30 pilot seeds)",
                "evidence_label": "development",
            }
        )
    return pd.DataFrame.from_records(records, columns=list(SIZE_COLUMNS))


def v2_extension_fields(shares: pd.DataFrame, sizes: pd.DataFrame) -> dict[str, Any]:
    """The V2 values of R12.7 and R12.12: projections, q, N and Extension_Seeds per Cell."""
    projected: dict[str, dict[str, float]] = {}
    for rec in shares.to_dict(orient="records"):
        projected.setdefault(str(rec["config_id"]), {})[str(rec["method"])] = float(rec["projected_defined_seeds_of_200"])
    share: dict[str, dict[str, float]] = {}
    for rec in shares.to_dict(orient="records"):
        share.setdefault(str(rec["config_id"]), {})[str(rec["method"])] = float(rec["share_with_lost_game"])
    q_by_cell, n_by_cell, ext_by_cell = {}, {}, {}
    for rec in sizes.to_dict(orient="records"):
        cell = str(rec["config_id"])
        q_by_cell[cell] = float(rec["q"])
        n = int(rec["n_final_run_seeds"])
        n_by_cell[cell] = n
        ext_by_cell[cell] = list(extension_seeds_for(n)) if n > BASE_N else (
            OUT_OF_REACH if not bool(rec["reachable"]) else MET_AT_200
        )
    return {
        "pilot_share_with_lost_game": share,
        "projected_defined_of_200": projected,
        "projection_label": "estimate",
        "q_by_cell": q_by_cell,
        "n_final_run_seeds_by_cell": n_by_cell,
        "extension_seeds_by_cell": ext_by_cell,
    }


def run_dev_shares(
    run_dir: str | Path,
    *,
    plan: Optional[Plan] = None,
    repo_root: str | Path = C.REPO_ROOT,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    strict_header: bool = True,
) -> list[Path]:
    """``dev-shares``: write ``s10_pilot_shares.csv`` and ``s10_extension_sizes.csv`` under ``<run>/analysis/``."""
    run = load_run(run_dir, allowed_run_types=("pilot",), strict_header=strict_header)
    the_plan = plan or Plan(cells=tuple(run.cells), planned_seeds=C.PILOT_SEEDS)
    shares = build_pilot_shares(run.raw, the_plan)
    sizes = build_extension_sizes(shares, the_plan)
    ctx = ManifestContext(
        run_id=run.run_id,
        run_type=run.run_type,
        config_ids=tuple(the_plan.cells),
        evidence_label="development",
        seeds=tuple(the_plan.planned_seeds),
    )
    writer = OutputWriter(
        run.run_dir, ctx, development_root=development_root, results_root=results_root, repo_dir=repo_root
    )
    sources = [*run.raw_files]
    out = []
    for name, frame, derivation in (
        ("s10_pilot_shares.csv", shares,
         "share of Pilot_Seeds with lost_games > 0 per Cell and method; projection = share x 200, an estimate (R12.7)"),
        ("s10_extension_sizes.csv", sizes,
         "q = lowest share over the Cell_Family methods; N = smallest multiple of 50 in 200 to 600 with "
         "N q - 1.28 sqrt(N q (1 - q)) >= 168, else 200 and no Extension_Seeds (R12.12, R12.13); estimate-based"),
    ):
        out.append(
            writer.write_csv(
                f"{ANALYSIS_DIR}/{name}",
                frame.to_dict(orient="records"),
                list(frame.columns),
                sources=sources,
                row_filter=f"pilot seeds {the_plan.planned_seeds[0]} to {the_plan.planned_seeds[-1]}",
                derivation=derivation,
                evidence_label="development",
            )
        )
    return out


# ---------------------------------------------------------------------------------------
# Extension analysis
# ---------------------------------------------------------------------------------------
def extension_seeds_from_v2(v2: Optional[Mapping[str, Any]]) -> Optional[dict[str, tuple[int, ...]]]:
    """Cells with Extension_Seeds in V2 (a text value such as ``none, ...`` means none).

    Returns None when V2 does not record ``extension_seeds_by_cell`` at all (a test call without a validated V2);
    the analysis then leaves Extension_Seed rows out of every table and writes no ``*_extended.csv``. A validated V2
    always has the key (``validate_v2``), so the study never takes that path.
    """
    if not v2:
        return None
    raw = v2.get("extension_seeds_by_cell")
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, tuple[int, ...]] = {}
    for cell, value in raw.items():
        if value is None or isinstance(value, str) or not len(value):
            continue
        seeds = tuple(int(s) for s in value)
        try:
            ok = seeds == extension_seeds_for(BASE_N + len(seeds))
        except ValueError:  # N is not 200 or a multiple of 50 up to 600
            ok = False
        if not ok:
            raise AnalysisError(f"V2 Extension_Seeds of {cell} are not the pre-registered 1900 upward list for N = {BASE_N + len(seeds)}")
        out[str(cell)] = seeds
    return out


EXT_RELIABILITY_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "n_planned",
    "n_raw",
    "n_missing",
    "n_defined",
    "min_required",
    "gate_rule",
    "gate_passed",
    "n_lost_game_seeds",
    "share_with_lost_game",
    "n_failure_rows",
    "n_timeout_rows",
    "seed_block_rule",
    "analysis",
    "evidence_label",
    "table_note",
)


def build_extension_reliability(
    raw: pd.DataFrame,
    failures: pd.DataFrame,
    cell: str,
    methods: Sequence[str],
    seeds: Sequence[int],
    *,
    min_defined: int = THRESHOLD_DEFINED,
) -> pd.DataFrame:
    """Reliability rows of one Cell over all its Final_Run_Seeds, gate ``min_defined`` out of ``len(seeds)``.

    Defined means ``lost_games > 0`` with a rate present (the S9 rule, ``recovery_defined_frame``). The 168-of-200
    S9 helper accepts only 30, 100 and 200 planned seeds (F9), so the counts are made here from the same rule.
    ``min_defined`` is 168 in every production call; tests pass a smaller value for small tables.
    """
    planned = tuple(int(s) for s in seeds)
    planned_set = set(planned)
    frame = raw[raw["config_id"] == cell]
    stray = sorted(set(int(s) for s in frame["seed"]) - planned_set) if not frame.empty else []
    if stray:
        raise AnalysisError(f"{cell}: Raw_Rows outside the planned Final_Run_Seeds: {stray[:5]}")
    if not frame.empty and frame.duplicated(["method", "seed"]).any():
        raise AnalysisError(f"{cell}: duplicate Raw_Rows for one method and seed")
    defined = recovery_defined_frame(frame, cell, metric="recovery_rate") if not frame.empty else frame
    fail = excluded_failures(failures)
    records = []
    for method in methods:
        rows = frame[frame["method"] == method] if not frame.empty else frame
        d = defined[defined["method"] == method] if not defined.empty else defined
        n_defined = int(d["__defined_value"].notna().sum()) if not d.empty else 0
        lost = pd.to_numeric(rows["lost_games"], errors="coerce") if not rows.empty else pd.Series(dtype=float)
        n_lost = int((lost > 0).sum())
        f = fail[(fail["config_id"] == cell) & (fail["method"] == method)] if not fail.empty else fail
        types = f["failure_type"].astype(str).str.lower() if not f.empty else pd.Series(dtype=str)
        n = len(planned)
        records.append(
            {
                "config_id": cell,
                "method": method,
                "n_planned": n,
                "n_raw": int(len(rows)),
                "n_missing": n - int(len(rows)),
                "n_defined": n_defined,
                "min_required": min_defined,
                "gate_rule": f"{n}:{min_defined}",
                "gate_passed": n_defined >= min_defined,
                "n_lost_game_seeds": n_lost,
                "share_with_lost_game": n_lost / n if n else float("nan"),
                "n_failure_rows": int((types != "timeout").sum()),
                "n_timeout_rows": int((types == "timeout").sum()),
                "seed_block_rule": f"extended_{n}",
                "analysis": "extended",
                "evidence_label": "exploratory",
                "table_note": EXTENSION_NOTE,
            }
        )
    return pd.DataFrame.from_records(records, columns=list(EXT_RELIABILITY_COLUMNS))


@dataclass
class ExtensionResult:
    reliability: pd.DataFrame
    summary: pd.DataFrame
    family_stats: pd.DataFrame
    family_holm: pd.DataFrame
    rules: pd.DataFrame
    side_by_side: pd.DataFrame
    cells: tuple[str, ...]


def _extended_summary(raw: pd.DataFrame, reliability: pd.DataFrame, cell: str, methods: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for method in methods:
        sub = raw[(raw["config_id"] == cell) & (raw["method"] == method)]
        d = recovery_defined_frame(sub, cell, metric="recovery_rate") if not sub.empty else sub
        values = d["__defined_value"].dropna() if not d.empty else pd.Series(dtype=float)
        lost = pd.to_numeric(sub["lost_games"], errors="coerce").clip(lower=0).fillna(0) if not sub.empty else pd.Series(dtype=float)
        restored = pd.to_numeric(sub["restored_games"], errors="coerce").fillna(0) if not sub.empty else pd.Series(dtype=float)
        total_lost, total_restored = float(lost.sum()), float(restored.sum())
        rel = reliability[(reliability["config_id"] == cell) & (reliability["method"] == method)].iloc[0]
        cpr = churn_per_restored_game(raw, cell, method)
        rows.append(
            {
                "config_id": cell,
                "method": method,
                "n_planned": int(rel["n_planned"]),
                "n_defined": int(rel["n_defined"]),
                "gate_passed": bool(rel["gate_passed"]),
                "mean_per_seed_recovery": float(values.mean()) if len(values) else float("nan"),
                "pooled_recovery": total_restored / total_lost if total_lost > 0 else float("nan"),
                "total_lost_games": total_lost,
                "total_restored_games": total_restored,
                "churn_per_restored_game": float("nan") if cpr is None else cpr,
                "analysis": "extended",
                "evidence_label": "exploratory",
                "table_note": EXTENSION_NOTE,
            }
        )
    return rows


def build_extension_analysis(
    raw_all: pd.DataFrame,
    failures: pd.DataFrame,
    plan: Plan,
    extension_seeds_by_cell: Mapping[str, Sequence[int]],
    final_reliability: pd.DataFrame,
    final_family_stats: pd.DataFrame,
    stats_cfg: Optional[StatsConfig] = None,
    *,
    min_defined: int = THRESHOLD_DEFINED,
) -> Optional[ExtensionResult]:
    """Extension analysis of every Cell with Extension_Seeds, on all its Final_Run_Seeds (R12.14).

    ``raw_all`` holds Final_Seeds and Extension_Seeds rows. Rows with an extension seed in a Cell that V2 gives no
    Extension_Seeds, or beyond the recorded list, are refused (the seed guard's pre-registration, P4).
    Returns None when no Cell has Extension_Seeds.
    """
    cfg = stats_cfg if stats_cfg is not None else default_stats_config()
    cells = [c for c in plan.cells if len(extension_seeds_by_cell.get(c, ())) > 0]
    unknown = sorted(set(extension_seeds_by_cell) - set(plan.cells))
    if unknown and any(len(extension_seeds_by_cell[c]) for c in unknown):
        raise AnalysisError(f"Extension_Seeds recorded for Cells outside the plan: {unknown}")
    final_set = set(int(s) for s in plan.planned_seeds)
    if not raw_all.empty:
        ext_rows = raw_all[~raw_all["seed"].astype(int).isin(final_set)]
        for cell, sub in ext_rows.groupby("config_id"):
            allowed = set(int(s) for s in extension_seeds_by_cell.get(str(cell), ()))
            stray = sorted(set(int(s) for s in sub["seed"]) - allowed)
            if stray:
                raise AnalysisError(f"{cell}: Extension_Seed rows {stray[:5]} are not the Extension_Seeds recorded in V2")
    if not cells:
        return None

    rel_parts, sum_parts, fam_parts, holm_parts, rows_all = [], [], [], [], []
    for cell in cells:
        seeds = (*plan.planned_seeds, *(int(s) for s in extension_seeds_by_cell[cell]))
        sub = raw_all[(raw_all["config_id"] == cell) & raw_all["seed"].astype(int).isin(set(seeds))]
        methods = plan.methods(cell)
        rel = build_extension_reliability(sub, failures, cell, methods, seeds, min_defined=min_defined)
        specs = cell_family_specs(cell, plan, family_id=f"S10_FAMILY_{cell}_EXTENDED", role="s10_cell_family_extended")
        stats_rows, holm_rows = build_cell_family(sub, specs, rel, cfg, analysis="extended")
        for r in stats_rows:
            r["table_note"] = EXTENSION_NOTE
        for r in holm_rows:
            r["analysis"] = "extended"
        rel_parts.append(rel)
        fam_parts.extend(stats_rows)
        holm_parts.extend(holm_rows)
        sum_parts.extend(_extended_summary(sub, rel, cell, methods))
        rows_all.append(sub)
    reliability = pd.concat(rel_parts, ignore_index=True)
    family_stats = pd.DataFrame.from_records(fam_parts)
    family_holm = pd.DataFrame.from_records(holm_parts)
    summary = pd.DataFrame.from_records(sum_parts)

    ext_plan = Plan(
        cells=tuple(cells),
        planned_seeds=plan.planned_seeds,
        baseline=plan.baseline,
        methods_by_cell={c: plan.methods(c) for c in cells},
        lr=plan.lr,
    )
    raw_ext_cells = pd.concat(rows_all, ignore_index=True)
    # Ranking is not part of R21.5. The Baseline_Cell family of the Final_Seeds analysis is passed only to
    # satisfy the signature; ``rules=("repair",)`` never reads it.
    rules = build_reading_rules(
        raw_ext_cells, family_stats, ext_plan, cfg, analysis="extended", rules=("repair",),
        baseline_family=final_family_stats,
    )
    rules["table_note"] = EXTENSION_NOTE

    side_records = []
    for rel in reliability.to_dict(orient="records"):
        f = final_reliability[
            (final_reliability["config_id"] == rel["config_id"]) & (final_reliability["method"] == rel["method"])
        ]
        row_f = f.iloc[0] if len(f) else None
        side_records.append(
            {
                "config_id": rel["config_id"],
                "method": rel["method"],
                "final_n_planned": None if row_f is None else int(row_f["n_planned"]),
                "final_n_defined": None if row_f is None else int(row_f["n_defined"]),
                "final_gate_rule": None if row_f is None else row_f["gate_rule"],
                "final_gate_passed": None if row_f is None else bool(row_f["gate_passed"]),
                "extended_n_planned": rel["n_planned"],
                "extended_n_raw": rel["n_raw"],
                "extended_n_defined": rel["n_defined"],
                "extended_gate_rule": rel["gate_rule"],
                "extended_gate_passed": rel["gate_passed"],
                "evidence_label_final": "exploratory",
                "evidence_label_extended": "exploratory",
                "table_note": EXTENSION_NOTE,
            }
        )
    return ExtensionResult(
        reliability=reliability,
        summary=summary,
        family_stats=family_stats,
        family_holm=family_holm,
        rules=rules,
        side_by_side=pd.DataFrame.from_records(side_records),
        cells=tuple(cells),
    )


def write_extension_outputs(
    writer: OutputWriter,
    result: ExtensionResult,
    sources: Sequence[Path],
    *,
    row_filter: str,
) -> list[Path]:
    """Write the ``*_extended.csv`` files, each with a Manifest and the label ``exploratory``."""
    out: list[Path] = []
    for name, frame, derivation in (
        ("s10_reliability_extended.csv", result.reliability,
         "defined seeds out of all Final_Run_Seeds, gate 168 (R12.14); missing Replications counted, none imputed"),
        ("s10_summary_extended.csv", result.summary, "mean per-seed and pooled recovery on all Final_Run_Seeds (R12.14)"),
        ("s10_family_stats_extended.csv", result.family_stats,
         "LR minus each other method on all Final_Run_Seeds; Holm within the Cell_Family only (R12.14, R21.5)"),
        ("s10_family_holm_check_extended.csv", result.family_holm, "independent Holm recomputation, tolerance 1e-15"),
        ("s10_reading_rules_extended.csv", result.rules, "repair rule of R21.2 to R21.4 on the extension analysis (R21.5)"),
        ("s10_side_by_side_extended.csv", result.side_by_side,
         "168-of-200 result on Final_Seeds beside the extension result (R12.15)"),
    ):
        out.append(
            writer.write_csv(
                f"{ANALYSIS_DIR}/{name}",
                frame.to_dict(orient="records"),
                list(frame.columns),
                sources=list(sources),
                row_filter=row_filter,
                derivation=derivation + ". " + EXTENSION_NOTE,
                evidence_label="exploratory",
            )
        )
    return out
