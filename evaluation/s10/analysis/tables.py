"""The S10 tables that need no statistics beyond a mean and a BCa interval (design "Other CSVs").

Built from the Raw_Rows of Final_Seeds only (the caller removes Extension_Seed rows):

* ``s10_counters.csv`` totals of every Counter per Cell and method, with the Invariant_Check_Unit (R9.18),
* ``s10_eligibility_network.csv`` eligible edges, paired difference from the Baseline_Cell with a BCa
  interval, Distance_Binding_Share and nearest-pitch distance (R5.16),
* ``s10_arrivals_cancellations.csv`` expected and realised arrivals, arrivals per initial player,
  realised, accepted and shock-added cancellations beside p (R3.11, R7.6),
* ``s10_overlaps.csv`` Same_Pitch_Overlap_Pairs (R3.9),
* ``s10_rolling_solver_status.csv`` Rolling solves OPTIMAL, FEASIBLE and failed (R4.8),
* ``s10_factor_<factor>.csv`` the change from the Baseline_Cell per factor (R18.8).

Nothing is imputed: a value that is blank or ``not_applicable`` in the Raw_Row is left out of a mean and
counted in a named column. Instance descriptors do not depend on the method, so they are taken once per
Cell and seed.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from evaluation.s10 import constants as C
from evaluation.s10.analysis.common import Plan
from evaluation.s9.analyze_static import default_stats_config
from evaluation.s9.seed_guard import seed_set_hash
from evaluation.stats import StatsConfig, bootstrap_ci

__all__ = [
    "FACTOR_BY_CELL",
    "FACTOR_SLUGS",
    "COUNTER_TABLE_COLUMNS",
    "ELIGIBILITY_COLUMNS",
    "ARRIVAL_COLUMNS",
    "OVERLAP_COLUMNS",
    "ROLLING_COLUMNS",
    "FACTOR_COLUMNS",
    "factor_slug",
    "factor_of",
    "initial_players_by_cell",
    "build_counters",
    "build_eligibility_network",
    "build_arrivals_cancellations",
    "build_overlaps",
    "build_rolling_status",
    "build_factor_tables",
]

#: ``factor`` of each Cell in ``configs/cells.toml`` (a test compares this map with the loaded Cells).
FACTOR_BY_CELL: Mapping[str, str] = {
    "S10_BASE": "none",
    "S10_TAU075": "tau",
    "S10_TAU100": "tau",
    "S10_GAM050": "gamma",
    "S10_GAM100": "gamma",
    "S10_GAM200": "gamma",
    "S10_P010": "p",
    "S10_P020": "p",
    "S10_P040": "p",
    "S10_P050": "p",
    "S10_N250G5": "size",
    "S10_N250G10": "size",
    "S10_N1000G10": "size",
    "S10_N1000G20": "size",
    "S10_N2000G40": "size",
    "S10_PL_UNIFORM": "placement",
    "S10_PL_FIELD": "placement",
    "S10_AR_PEAK": "arrivals",
    "S10_AR_BURST": "arrivals",
    "S10_CX_NEARKO": "cancellation pattern",
    "S10_CX_RHO050": "cancellation pattern",
}
FACTOR_SLUGS: tuple[str, ...] = ("tau", "gamma", "p", "size", "placement", "arrivals", "cancellation_pattern")

COUNTER_TABLE_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "counter",
    "total",
    "unit",
    "must_be_zero",
    "n_rows",
    "n_rows_with_value",
    "n_rows_not_applicable",
    "n_rows_not_published",
    "status",
    "definition",
)
ELIGIBILITY_COLUMNS: tuple[str, ...] = (
    "config_id",
    "n_seeds",
    "mean_eligible_edges_initial",
    "n_paired",
    "paired_seed_list_sha256",
    "mean_diff_vs_baseline",
    "ci_low",
    "ci_high",
    "ci_method",
    "ci_undefined_reason",
    "mean_distance_binding_share",
    "mean_player_nearest_pitch_mi",
    "pairing_note",
    "evidence_label",
)
ARRIVAL_COLUMNS: tuple[str, ...] = (
    "config_id",
    "cancel_prob",
    "initial_players",
    "n_seeds",
    "mean_expected_arrivals",
    "mean_realised_arrivals",
    "mean_arrivals_per_initial_player",
    "mean_realised_cancellations",
    "mean_accepted_cancellations",
    "mean_shock_added_cancellations",
    "shock_added_note",
    "evidence_label",
)
OVERLAP_COLUMNS: tuple[str, ...] = (
    "config_id",
    "n_seeds",
    "mean_same_pitch_overlap_pairs",
    "max_same_pitch_overlap_pairs",
    "mean_game_pitch_set_size",
    "evidence_label",
)
ROLLING_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "n_rows",
    "solves_optimal",
    "solves_feasible",
    "solves_failed",
    "solves_total",
    "evidence_label",
)
FACTOR_COLUMNS: tuple[str, ...] = (
    "factor",
    "config_id",
    "method",
    "metric",
    "n_paired",
    "mean_cell",
    "mean_baseline",
    "mean_diff",
    "ci_low",
    "ci_high",
    "p_uncorrected",
    "p_correction",
    "status",
    "pairing_note",
    "evidence_label",
)

_MISSING_TEXT = {"", "not_applicable", "not_published", "nan", "none"}


def factor_slug(factor: str) -> str:
    return factor.strip().lower().replace(" ", "_")


def factor_of(cell: str, raw: Optional[pd.DataFrame] = None) -> str:
    """The factor of a Cell: the Raw_Row column when it holds one, else the Table 1 map."""
    if raw is not None and not raw.empty and "s10_factor" in raw.columns:
        values = raw.loc[raw["config_id"] == cell, "s10_factor"].dropna().astype(str)
        values = values[values.str.strip() != ""]
        if not values.empty:
            return str(values.iloc[0])
    return FACTOR_BY_CELL.get(cell, "")


def initial_players_by_cell() -> dict[str, int]:
    """Initial-player count of every Cell from its resolved config (None-safe: ``{}`` on failure)."""
    try:
        from evaluation.s10.config import load_cells

        return {c.config_id: int(c.scenario.n_players) for c in load_cells("pilot")}
    except Exception:
        return {}


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    """Finite numbers of a column; text such as ``not_applicable`` and blanks become NaN."""
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


#: Columns that describe the instance and the stream, not the method.
_INSTANCE_COLUMNS: tuple[str, ...] = (
    "eligible_edges_initial",
    "distance_binding_share",
    "mean_player_nearest_pitch_mi",
    "expected_arrivals",
    "realised_arrivals",
    "realised_cancellations",
    "shock_added_cancellations",
    "same_pitch_overlap_pairs",
    "game_pitch_set_size",
)


def _per_instance(raw: pd.DataFrame, cell: str) -> pd.DataFrame:
    """One row per seed of a Cell (descriptors do not depend on the method), sorted by seed."""
    if raw.empty:
        return raw.copy()
    keep = ["config_id", "seed", *[c for c in _INSTANCE_COLUMNS if c in raw.columns]]
    frame = raw.loc[raw["config_id"] == cell, keep].copy()
    if frame.empty:
        return frame
    frame["seed"] = frame["seed"].astype(int)
    return frame.groupby("seed", sort=True).first().reset_index()


def _mean(series: pd.Series) -> Optional[float]:
    values = series.dropna()
    return float(values.mean()) if len(values) else None


# ---------------------------------------------------------------------------------------
# Counters (R9.18)
# ---------------------------------------------------------------------------------------


def build_counters(raw: pd.DataFrame, plan: Plan) -> pd.DataFrame:
    """Totals of every Counter per Cell and method, with the unit (one row per Counter)."""
    from evaluation.s10.observer import COUNTER_DEFINITIONS

    records: list[dict[str, Any]] = []
    for cell in plan.cells:
        for method in plan.methods(cell):
            rows = (
                raw[(raw["config_id"] == cell) & (raw["method"] == method)]
                if not raw.empty
                else raw
            )
            for name, meta in COUNTER_DEFINITIONS.items():
                text = rows[name].astype(str).str.strip().str.lower() if name in rows.columns else pd.Series(dtype=str)
                values = _numeric(rows, name) if len(rows) else pd.Series(dtype=float)
                n_value = int(values.notna().sum())
                n_na = int((text == "not_applicable").sum())
                n_np = int((text == "not_published").sum())
                if len(rows) == 0:
                    status = "no rows"
                elif n_value == 0 and n_na == len(rows):
                    status = "not applicable"
                elif n_value == 0 and n_np == len(rows):
                    status = "not published"
                elif n_value == 0:
                    status = "no value"
                else:
                    status = "total" if n_value == len(rows) else "total over rows with a value"
                records.append(
                    {
                        "config_id": cell,
                        "method": method,
                        "counter": name,
                        "total": float(values.sum()) if n_value else None,
                        "unit": meta["unit"],
                        "must_be_zero": bool(meta["must_be_zero"]),
                        "n_rows": int(len(rows)),
                        "n_rows_with_value": n_value,
                        "n_rows_not_applicable": n_na,
                        "n_rows_not_published": n_np,
                        "status": status,
                        "definition": meta["definition"],
                    }
                )
    return pd.DataFrame.from_records(records, columns=list(COUNTER_TABLE_COLUMNS))


# ---------------------------------------------------------------------------------------
# Eligibility network (R5.16)
# ---------------------------------------------------------------------------------------


def build_eligibility_network(
    raw: pd.DataFrame, plan: Plan, stats_cfg: Optional[StatsConfig] = None
) -> pd.DataFrame:
    """Per Cell: mean eligible edges and its paired difference from the Baseline_Cell (BCa)."""
    cfg = stats_cfg if stats_cfg is not None else default_stats_config()
    base = _per_instance(raw, plan.baseline)
    base_edges = (
        pd.Series(_numeric(base, "eligible_edges_initial").to_numpy(), index=base["seed"].astype(int).to_numpy())
        if not base.empty
        else pd.Series(dtype=float)
    )
    base_edges = base_edges.dropna()
    records = []
    for cell in plan.cells:
        inst = _per_instance(raw, cell)
        edges = (
            pd.Series(_numeric(inst, "eligible_edges_initial").to_numpy(), index=inst["seed"].astype(int).to_numpy())
            if not inst.empty
            else pd.Series(dtype=float)
        ).dropna()
        row: dict[str, Any] = {
            "config_id": cell,
            "n_seeds": int(len(inst)),
            "mean_eligible_edges_initial": _mean(edges),
            "n_paired": None,
            "paired_seed_list_sha256": "",
            "mean_diff_vs_baseline": None,
            "ci_low": None,
            "ci_high": None,
            "ci_method": cfg.ci_method,
            "ci_undefined_reason": "",
            "mean_distance_binding_share": _mean(_numeric(inst, "distance_binding_share")) if len(inst) else None,
            "mean_player_nearest_pitch_mi": _mean(_numeric(inst, "mean_player_nearest_pitch_mi")) if len(inst) else None,
            "pairing_note": (
                "paired by seed label only; the instance on a seed differs from the baseline instance"
                if cell.startswith("S10_N")
                else ""
            ),
            "evidence_label": "descriptive",
        }
        if cell == plan.baseline:
            row["ci_undefined_reason"] = "Baseline_Cell"
        else:
            seeds = sorted(set(edges.index) & set(base_edges.index))
            row["n_paired"] = len(seeds)
            row["paired_seed_list_sha256"] = seed_set_hash(seeds) if seeds else ""
            if len(seeds) < 10:
                row["ci_undefined_reason"] = "fewer than 10 paired seeds"
            else:
                diffs = edges.loc[seeds].to_numpy(dtype=float) - base_edges.loc[seeds].to_numpy(dtype=float)
                row["mean_diff_vs_baseline"] = float(np.mean(diffs))
                if bool(np.all(diffs == 0.0)):
                    row["ci_low"] = row["ci_high"] = 0.0
                else:
                    low, high = bootstrap_ci(
                        np.round(diffs, cfg.decimals),
                        stat="mean",
                        n_resamples=cfg.n_resamples,
                        method=cfg.ci_method,
                        rng_seed=cfg.rng_seed,
                    )
                    row["ci_low"], row["ci_high"] = float(low), float(high)
        records.append(row)
    return pd.DataFrame.from_records(records, columns=list(ELIGIBILITY_COLUMNS))


# ---------------------------------------------------------------------------------------
# Arrivals and cancellations (R3.11, R7.6)
# ---------------------------------------------------------------------------------------


def build_arrivals_cancellations(
    raw: pd.DataFrame,
    plan: Plan,
    *,
    cancel_probs: Optional[Mapping[str, float]] = None,
    initial_players: Optional[Mapping[str, int]] = None,
) -> pd.DataFrame:
    """Per Cell: arrivals, arrivals per initial player and cancellations beside ``p``."""
    probs = dict(cancel_probs or {})
    players = dict(initial_players) if initial_players is not None else initial_players_by_cell()
    records = []
    for cell in plan.cells:
        inst = _per_instance(raw, cell)
        n_init = players.get(cell)
        expected = _mean(_numeric(inst, "expected_arrivals")) if len(inst) else None
        realised = _mean(_numeric(inst, "realised_arrivals")) if len(inst) else None
        shock_text = inst["shock_added_cancellations"].astype(str).str.strip().str.lower() if len(inst) else pd.Series(dtype=str)
        shock = _mean(_numeric(inst, "shock_added_cancellations")) if len(inst) else None
        if cell == "S10_CX_RHO050":
            note = "added cancellations are the realised count minus the rho = 0 count of the same instance and seed"
        elif len(inst) and bool((shock_text == "not_applicable").all()):
            note = "not applicable"
        else:
            note = ""
        records.append(
            {
                "config_id": cell,
                "cancel_prob": probs.get(cell),
                "initial_players": n_init,
                "n_seeds": int(len(inst)),
                "mean_expected_arrivals": expected,
                "mean_realised_arrivals": realised,
                "mean_arrivals_per_initial_player": (realised / n_init) if (realised is not None and n_init) else None,
                "mean_realised_cancellations": _mean(_numeric(inst, "realised_cancellations")) if len(inst) else None,
                "mean_accepted_cancellations": _mean(_numeric(raw[raw["config_id"] == cell], "accepted_cancellations"))
                if not raw.empty
                else None,
                "mean_shock_added_cancellations": shock,
                "shock_added_note": note,
                "evidence_label": "descriptive",
            }
        )
    return pd.DataFrame.from_records(records, columns=list(ARRIVAL_COLUMNS))


# ---------------------------------------------------------------------------------------
# Overlaps (R3.9) and Rolling status (R4.8)
# ---------------------------------------------------------------------------------------


def build_overlaps(raw: pd.DataFrame, plan: Plan) -> pd.DataFrame:
    records = []
    for cell in plan.cells:
        inst = _per_instance(raw, cell)
        pairs = _numeric(inst, "same_pitch_overlap_pairs").dropna() if len(inst) else pd.Series(dtype=float)
        records.append(
            {
                "config_id": cell,
                "n_seeds": int(len(pairs)),
                "mean_same_pitch_overlap_pairs": _mean(pairs),
                "max_same_pitch_overlap_pairs": float(pairs.max()) if len(pairs) else None,
                "mean_game_pitch_set_size": _mean(_numeric(inst, "game_pitch_set_size")) if len(inst) else None,
                "evidence_label": "descriptive",
            }
        )
    return pd.DataFrame.from_records(records, columns=list(OVERLAP_COLUMNS))


def build_rolling_status(raw: pd.DataFrame, plan: Plan) -> pd.DataFrame:
    """Rolling solves by status per Cell (the Cells that plan Rolling)."""
    records = []
    for cell in plan.cells:
        if C.METHOD_ROLLING not in plan.methods(cell):
            continue
        rows = raw[(raw["config_id"] == cell) & (raw["method"] == C.METHOD_ROLLING)] if not raw.empty else raw
        sums = {
            name: float(_numeric(rows, f"rolling_solves_{name}").sum()) if len(rows) else 0.0
            for name in ("optimal", "feasible", "failed")
        }
        records.append(
            {
                "config_id": cell,
                "method": C.METHOD_ROLLING,
                "n_rows": int(len(rows)),
                "solves_optimal": int(sums["optimal"]),
                "solves_feasible": int(sums["feasible"]),
                "solves_failed": int(sums["failed"]),
                "solves_total": int(sum(sums.values())),
                "evidence_label": "descriptive",
            }
        )
    return pd.DataFrame.from_records(records, columns=list(ROLLING_COLUMNS))


# ---------------------------------------------------------------------------------------
# Per-factor tables (R18.8)
# ---------------------------------------------------------------------------------------


def build_factor_tables(
    change: pd.DataFrame, plan: Plan, raw: Optional[pd.DataFrame] = None
) -> dict[str, pd.DataFrame]:
    """``{factor slug: table}`` from ``s10_change_from_baseline``; one table per factor with a Cell."""
    out: dict[str, pd.DataFrame] = {}
    for slug in FACTOR_SLUGS:
        cells = [c for c in plan.cells if c != plan.baseline and factor_slug(factor_of(c, raw)) == slug]
        if not cells:
            continue
        sub = change[change["config_id"].isin(cells)] if not change.empty else change
        records = []
        for _, r in sub.iterrows():
            records.append(
                {
                    "factor": slug,
                    "config_id": r["config_id"],
                    "method": r["method"],
                    "metric": r["metric"],
                    "n_paired": r["n_paired"],
                    "mean_cell": r["mean_cell"],
                    "mean_baseline": r["mean_baseline"],
                    "mean_diff": r["mean_diff"],
                    "ci_low": r["ci_low"],
                    "ci_high": r["ci_high"],
                    "p_uncorrected": r["p_uncorrected"],
                    "p_correction": r["p_correction"],
                    "status": r["status"],
                    "pairing_note": r["pairing_note"],
                    "evidence_label": "descriptive",
                }
            )
        out[slug] = pd.DataFrame.from_records(records, columns=list(FACTOR_COLUMNS))
    return out
