"""Timing, slow-Replication list, projection and failures table (R8.7, R8.8, R8.9, R8.11, R8.12, R17.8, R17.9).

Every run time here is a measured value from a Raw_Row. A projection is labelled ``estimate`` and is the
design P7 formula applied to measured means (or measured maxima for the worst case). Terms that no file
measures (the Shadow_Pass wall time, the test-gate time) are reported as ``not_supplied`` and are never
guessed (operating rule 5).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

import pandas as pd

from evaluation.s10 import constants as C
from evaluation.s10.analysis.common import Plan, truthy

__all__ = [
    "SLOW_THRESHOLD_S",
    "TIMING_COLUMNS",
    "FAILURES_TABLE_COLUMNS",
    "build_failures_table",
    "build_projection",
    "build_slow_list",
    "build_timing",
]

#: Half of the 300 s default timeout (R8.9).
SLOW_THRESHOLD_S = 150.0

TIMING_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "n_raw",
    "runtime_s_mean",
    "runtime_s_max",
    "replication_wall_s_mean",
    "replication_wall_s_max",
    "n_runtime_above_150s",
    "evidence_label",
)

FAILURES_TABLE_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "seed_block",
    "reason",
    "description",
    "excluded_from_aggregates",
    "viol_ineligible",
    "viol_over_capacity",
    "viol_overlap",
    "viol_duplicate",
    "run_id",
    "stage",
    "timestamp_utc",
    "consecutive_excluded",
    "counter_values",
)


def _num(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(dtype=float, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce")


def build_timing(raw: pd.DataFrame, plan: Plan) -> pd.DataFrame:
    """Mean and maximum ``runtime_s`` and ``replication_wall_s`` per Cell and method (R8.7, R8.12)."""
    records = []
    for cell in plan.cells:
        for method in plan.methods(cell):
            rows = raw[(raw["config_id"] == cell) & (raw["method"] == method)] if not raw.empty else raw
            rt = _num(rows, "runtime_s").dropna()
            wall = _num(rows, "replication_wall_s").dropna()
            records.append(
                {
                    "config_id": cell,
                    "method": method,
                    "n_raw": int(len(rows)),
                    "runtime_s_mean": float(rt.mean()) if len(rt) else None,
                    "runtime_s_max": float(rt.max()) if len(rt) else None,
                    "replication_wall_s_mean": float(wall.mean()) if len(wall) else None,
                    "replication_wall_s_max": float(wall.max()) if len(wall) else None,
                    "n_runtime_above_150s": int((rt > SLOW_THRESHOLD_S).sum()),
                    "evidence_label": "descriptive",
                }
            )
    return pd.DataFrame.from_records(records, columns=list(TIMING_COLUMNS))


def build_slow_list(raw: pd.DataFrame, failures: pd.DataFrame, threshold_s: float = SLOW_THRESHOLD_S) -> pd.DataFrame:
    """Every Replication with ``runtime_s`` above 150 s, and every timeout (R8.9, R8.11)."""
    records: list[dict[str, Any]] = []
    if not raw.empty:
        rt = _num(raw, "runtime_s")
        for idx in raw.index[rt > threshold_s]:
            row = raw.loc[idx]
            records.append(
                {
                    "config_id": row["config_id"],
                    "method": row["method"],
                    "seed": int(row["seed"]),
                    "kind": "runtime_above_threshold",
                    "runtime_s": float(rt.loc[idx]),
                    "threshold_s": threshold_s,
                }
            )
    if failures is not None and not failures.empty:
        for row in failures[failures["failure_type"].astype(str) == "timeout"].to_dict(orient="records"):
            records.append(
                {
                    "config_id": row["config_id"],
                    "method": row["method"],
                    "seed": int(row["seed"]),
                    "kind": "timeout",
                    "runtime_s": None,
                    "threshold_s": threshold_s,
                }
            )
    return pd.DataFrame.from_records(
        records, columns=["config_id", "method", "seed", "kind", "runtime_s", "threshold_s"]
    )


def build_projection(
    raw: pd.DataFrame,
    reference: pd.DataFrame,
    plan: Plan,
    *,
    planned_seeds_by_cell: Optional[Mapping[str, int]] = None,
    mean_shadow_wall_s: Optional[float] = None,
    gate_time_s: Optional[float] = None,
) -> pd.DataFrame:
    """Design P7 projection, labelled ``estimate``.

    ``P = sum over Cells and methods of mean_wall x planned_seeds
         + sum over Cells of planned_seeds x mean_reference_wall
         + sum over Gamma_Cells of 2 x planned_seeds x mean_shadow_wall + 2 x gate_time``.
    The worst case uses the measured maximum in place of each mean. The Shadow_Pass and gate terms need
    a value measured elsewhere; without one the term is ``not_supplied`` and the projection excludes it.
    ``planned_seeds_by_cell`` defaults to the plan's seed count (200); Extension_Seeds are not included
    unless the caller includes them.
    """
    planned = {c: int((planned_seeds_by_cell or {}).get(c, plan.n_planned)) for c in plan.cells}
    records: list[dict[str, Any]] = []

    def add(component: str, cell: str, method: str, mean_s: Optional[float], max_s: Optional[float], n: int) -> None:
        records.append(
            {
                "component": component,
                "config_id": cell,
                "method": method,
                "planned_replications": n,
                "mean_measured_s": mean_s,
                "max_measured_s": max_s,
                "projected_mean_s": mean_s * n if mean_s is not None else None,
                "projected_worst_s": max_s * n if max_s is not None else None,
                "status": "estimate" if mean_s is not None else "not_supplied",
            }
        )

    for cell in plan.cells:
        for method in plan.methods(cell):
            rows = raw[(raw["config_id"] == cell) & (raw["method"] == method)] if not raw.empty else raw
            wall = _num(rows, "replication_wall_s").dropna()
            add(
                "replication_wall",
                cell,
                method,
                float(wall.mean()) if len(wall) else None,
                float(wall.max()) if len(wall) else None,
                planned[cell],
            )
        if reference is not None and not reference.empty and "reference_wall_s" in reference.columns:
            ref = reference[reference["config_id"] == cell]
            rw = _num(ref, "reference_wall_s").dropna()
        else:
            rw = pd.Series(dtype=float)
        add("reference_wall", cell, "", float(rw.mean()) if len(rw) else None, float(rw.max()) if len(rw) else None, planned[cell])
    for cell in plan.cells:
        if cell in C.GAMMA_CELLS:
            n = 2 * planned[cell]
            add("shadow_pass_wall", cell, "", mean_shadow_wall_s, mean_shadow_wall_s, n)
    add("test_gate", "", "", gate_time_s, gate_time_s, 2)
    out = pd.DataFrame.from_records(records)
    total_mean = pd.to_numeric(out["projected_mean_s"], errors="coerce").sum()
    total_worst = pd.to_numeric(out["projected_worst_s"], errors="coerce").sum()
    missing = sorted(set(out.loc[out["status"] == "not_supplied", "component"]))
    out = pd.concat(
        [
            out,
            pd.DataFrame.from_records(
                [
                    {
                        "component": "TOTAL",
                        "config_id": "",
                        "method": "",
                        "planned_replications": int(pd.to_numeric(out["planned_replications"]).sum()),
                        "mean_measured_s": None,
                        "max_measured_s": None,
                        "projected_mean_s": float(total_mean),
                        "projected_worst_s": float(total_worst),
                        "status": "estimate; excludes not_supplied components: " + (", ".join(missing) or "none"),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    return out


def build_failures_table(failures: pd.DataFrame) -> pd.DataFrame:
    """Every failure row by Cell, method, seed and reason, including ``solver_failed`` (R17.8, R17.9)."""
    if failures is None or failures.empty:
        return pd.DataFrame(columns=list(FAILURES_TABLE_COLUMNS))
    f = failures.copy()
    lo, hi = C.EXTENSION_SEED_RANGE
    final_set = set(C.FINAL_SEEDS)
    seeds = pd.to_numeric(f["seed"], errors="coerce")
    f["seed_block"] = [
        "" if pd.isna(s) else ("final" if int(s) in final_set else ("extension" if lo <= int(s) <= hi else "other"))
        for s in seeds
    ]
    f["reason"] = f["failure_type"]
    if "excluded_from_aggregates" not in f.columns:
        f["excluded_from_aggregates"] = True
    f["excluded_from_aggregates"] = f["excluded_from_aggregates"].map(truthy)
    for column in FAILURES_TABLE_COLUMNS:
        if column not in f.columns:
            f[column] = None
    f = f[list(FAILURES_TABLE_COLUMNS)]
    order = {c: i for i, c in enumerate(C.CELL_IDS)}
    f = f.assign(_o=f["config_id"].map(lambda c: order.get(str(c), len(order))))
    f = f.sort_values(["_o", "method", "seed"], kind="stable").drop(columns="_o").reset_index(drop=True)
    return f
