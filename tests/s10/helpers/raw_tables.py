"""Generated raw tables and fake run folders for the S10 analysis tests (design P8).

``make_raw_table`` builds a Raw_Row table with the exact S10 header, with missing Replications, zero-loss
rows, Extension_Seed rows and (optionally) a second run id. It is the reference input of Properties 17 and
19 to 23. ``write_fake_run`` writes it as a run folder (``run.json``, ``raw/<cell>_raw.csv``,
``failures.csv``, ``reference_streams.csv``) that ``analysis.common.load_run`` reads.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Mapping, Optional, Sequence

import pandas as pd

from evaluation.s10 import constants as C
from evaluation.s10.analysis.common import Plan
from evaluation.s10.failures import FAILURE_COLUMNS
from evaluation.s10.outputs import RAW_COLUMNS, REFERENCE_STREAM_COLUMNS

RUN_ID = "s10f-test-run"
#: A 30-seed plan: the S9 gate for 30 planned seeds is 25 defined (RECOVERY_GATE_BY_PLANNED).
SMALL_SEEDS: tuple[int, ...] = tuple(range(1700, 1730))
EXTENSION_SEEDS: tuple[int, ...] = tuple(range(1900, 1910))


def small_plan(
    cells: Sequence[str] = ("S10_BASE", "S10_TAU075", "S10_GAM050"),
    methods: Sequence[str] = (C.METHOD_LR, C.METHOD_SG, C.METHOD_B1, C.METHOD_B2),
    seeds: Sequence[int] = SMALL_SEEDS,
) -> Plan:
    """A small plan: every Cell has ``methods`` except the Gamma_Cells, which have LR and SG."""
    by_cell = {
        c: (C.GAMMA_METHOD_SET if c in C.GAMMA_CELLS else tuple(methods)) for c in cells
    }
    return Plan(cells=tuple(cells), planned_seeds=tuple(seeds), methods_by_cell=by_cell)


def make_raw_table(
    plan: Plan,
    *,
    rng_seed: int = 0,
    p_missing: float = 0.1,
    p_zero_loss: float = 0.3,
    extension_seeds: Sequence[int] = EXTENSION_SEEDS,
    extra_methods: Sequence[str] = (),
    run_id: str = RUN_ID,
    ties: bool = False,
) -> tuple[pd.DataFrame, list[tuple[str, str, int]]]:
    """Return ``(raw table, missing keys)``.

    Zero-loss rows carry a blank ``recovery_rate`` and ``recovery_rate_undefined = True``. A missing
    Replication has no row at all. Extension rows use seeds 1900 and above and get ``seed_block =
    extension``. ``extra_methods`` add rows for methods no Cell plans (they must never enter a family).
    ``ties`` gives every method of a Cell the same recovery values.
    """
    rng = random.Random(rng_seed)
    records: list[dict] = []
    missing: list[tuple[str, str, int]] = []
    for cell in plan.cells:
        shared: dict[int, tuple[int, int]] = {}
        for seed in (*plan.planned_seeds, *extension_seeds):
            lost = 0 if rng.random() < p_zero_loss else rng.randint(1, 4)
            shared[seed] = (lost, rng.randint(0, lost))
        for method in (*plan.methods(cell), *extra_methods):
            for seed in (*plan.planned_seeds, *extension_seeds):
                is_ext = seed in set(extension_seeds)
                if not is_ext and method not in extra_methods and rng.random() < p_missing:
                    missing.append((cell, method, seed))
                    continue
                if ties:
                    lost, restored = shared[seed]
                else:
                    lost = 0 if rng.random() < p_zero_loss else rng.randint(1, 4)
                    restored = rng.randint(0, lost)
                row = {column: None for column in RAW_COLUMNS}
                row.update(
                    {
                        "experiment": "S10F",
                        "config_id": cell,
                        "method": method,
                        "seed": seed,
                        "run_id": run_id,
                        "family_id": f"S10_FAMILY_{cell}",
                        "resolved_method_id": method,
                        "seed_block": "extension" if is_ext else "final",
                        "lost_games": lost,
                        "restored_games": restored if lost > 0 else 0,
                        "recovery_rate": (restored / lost) if lost > 0 else None,
                        "recovery_rate_undefined": lost == 0,
                        "churn_total": float(rng.randint(0, 9)),
                        "runtime_s": round(rng.uniform(0.1, 5.0), 4),
                        "replication_wall_s": round(rng.uniform(0.5, 8.0), 4),
                        "formation_rate_t0": round(rng.uniform(0.2, 0.9), 4),
                    }
                )
                records.append(row)
    frame = pd.DataFrame.from_records(records, columns=list(RAW_COLUMNS))
    return frame, missing


def empty_failures() -> pd.DataFrame:
    return pd.DataFrame(columns=list(FAILURE_COLUMNS))


def failure_row(
    cell: str,
    method: str,
    seed: int,
    failure_type: str = "timeout",
    *,
    run_id: str = RUN_ID,
    excluded: bool = True,
) -> dict:
    row = {column: None for column in FAILURE_COLUMNS}
    row.update(
        {
            "experiment": "S10F",
            "config_id": cell,
            "method": method,
            "seed": seed,
            "failure_type": failure_type,
            "description": f"generated {failure_type}",
            "viol_ineligible": 0,
            "viol_over_capacity": 0,
            "viol_overlap": 0,
            "viol_duplicate": 0,
            "run_id": run_id,
            "stage": "final",
            "timestamp_utc": "2026-12-10T00:00:00+00:00",
            "consecutive_excluded": 1,
            "excluded_from_aggregates": excluded,
        }
    )
    return row


def failures_for(missing: Sequence[tuple[str, str, int]], *, run_id: str = RUN_ID) -> pd.DataFrame:
    """A timeout failure row for every missing Replication (so the run is complete in the R19.1 sense)."""
    rows = [failure_row(c, m, s, "timeout", run_id=run_id) for c, m, s in missing]
    return pd.DataFrame.from_records(rows, columns=list(FAILURE_COLUMNS))


def write_fake_run(
    root: Path,
    raw: pd.DataFrame,
    failures: Optional[pd.DataFrame] = None,
    *,
    run_id: str = RUN_ID,
    run_type: str = "final",
    status: str = "complete",
    config_ids: Optional[Sequence[str]] = None,
    reference: Optional[pd.DataFrame] = None,
    extra_run_json: Optional[Mapping] = None,
) -> Path:
    """Write ``root/runs/<run_id>`` as a run folder and return it."""
    run_dir = Path(root) / "runs" / run_id
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    cells = list(config_ids) if config_ids is not None else list(dict.fromkeys(raw["config_id"]))
    for cell in cells:
        raw[raw["config_id"] == cell].to_csv(run_dir / "raw" / f"{cell}_raw.csv", index=False)
    (failures if failures is not None else empty_failures()).to_csv(run_dir / "failures.csv", index=False)
    (reference if reference is not None else pd.DataFrame(columns=list(REFERENCE_STREAM_COLUMNS))).to_csv(
        run_dir / "reference_streams.csv", index=False
    )
    payload = {"run_id": run_id, "run_type": run_type, "status": status, "config_ids": cells, "exit_code": 0}
    payload.update(extra_run_json or {})
    (run_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")
    return run_dir
