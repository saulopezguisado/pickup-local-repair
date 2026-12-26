"""Reproduction comparator (R20.1, R20.2, R20.6; design "Other CSVs", Property 27).

Compares the first 88 columns of the Raw_Rows of an S10 ``repro`` run (Core_Method_Set, seeds 1500 to
1509, v4 cell ``S9R_FINAL_p030``) with the matching rows of the published v4 file
``evaluation/results_v4/runs/s9c-20261207T082806Z-recovery/recovery/s9r_recovery_raw.csv``, matched on
method and seed.

Excluded columns (listed in the verdict, with the reason):

* the Timing_Columns among the first 88 (``RAW_TIMING_COLUMNS``);
* ``run_id``, ``experiment`` and ``family_id``: labels that name the run and the family and so
  change by design (S10 writes ``experiment = S10R`` and ``family_id = S10_FAMILY_<config_id>``; v4 has
  ``S9R`` and ``S9_RECOVERY_PRIMARY``). They carry no result.

Every other column of the 88 is compared, including ``config_id``, ``method_code_sha256``,
``time_zero_raw_sha256`` and the ``*_undefined`` flags. The compared-cell count is rows matched times
columns compared (Property 27). A row present on only one side is reported and compared nowhere.

Command: ``PYTHONPATH=. .venv/bin/python -m evaluation.s10.analysis.repro_compare --run-dir <repro run>``
writes ``analysis/repro_comparison.csv`` (one row per compared cell) and ``analysis/repro_verdict.csv``.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import pandas as pd

from evaluation.s10 import constants as C
from evaluation.s10.analysis._cmp import (
    RAW_TIMING_COLUMNS,
    cells_equal,
    context_for_run_json,
    read_text_csv,
)
from evaluation.s10.outputs import OutputWriter
from evaluation.s9.schemas import S9_RAW_COLUMNS

__all__ = [
    "REPRO_COLUMNS",
    "VERDICT_COLUMNS",
    "V4_RAW_REL",
    "V4_CONFIG_ID",
    "LABEL_COLUMNS",
    "EXCLUDED_COLUMNS",
    "ReproError",
    "ReproResult",
    "compare_repro",
    "main",
    "run_repro_compare",
]

V4_RAW_REL = "evaluation/results_v4/runs/s9c-20261207T082806Z-recovery/recovery/s9r_recovery_raw.csv"
V4_CONFIG_ID = "S9R_FINAL_p030"
REPRO_COLUMNS: tuple[str, ...] = ("config_id", "method", "seed", "column", "s10_value", "v4_value", "equal")
VERDICT_COLUMNS: tuple[str, ...] = ("item", "value")
LABEL_COLUMNS: tuple[str, ...] = ("run_id", "experiment", "family_id")
EXCLUDED_COLUMNS: tuple[str, ...] = (*RAW_TIMING_COLUMNS, *LABEL_COLUMNS)
FIRST_88: tuple[str, ...] = tuple(S9_RAW_COLUMNS)


class ReproError(ValueError):
    """The two inputs cannot be compared."""


@dataclass
class ReproResult:
    rows: list[dict[str, Any]]
    verdict: str
    summary: dict[str, Any]
    differences: list[dict[str, Any]] = field(default_factory=list)

    def verdict_rows(self) -> list[dict[str, Any]]:
        out = [{"item": "verdict", "value": self.verdict}]
        out.extend({"item": k, "value": v} for k, v in self.summary.items())
        return out


def _index(frame: pd.DataFrame, name: str) -> dict[tuple[str, str], Mapping[str, str]]:
    out: dict[tuple[str, str], Mapping[str, str]] = {}
    for rec in frame.to_dict(orient="records"):
        key = (str(rec["method"]), str(rec["seed"]))
        if key in out:
            raise ReproError(f"{name} has two rows for method {key[0]!r}, seed {key[1]}")
        out[key] = rec
    return out


def compare_repro(
    s10_raw: pd.DataFrame,
    v4_raw: pd.DataFrame,
    *,
    methods: Iterable[str] = C.CORE_METHOD_SET,
    seeds: Iterable[int] = tuple(range(1500, 1510)),
    config_id: str = V4_CONFIG_ID,
) -> ReproResult:
    """Compare two raw frames (read as text). ``v4_raw`` is the whole v4 file; it is filtered here.

    ``verdict`` is ``no_difference`` when every compared cell is equal and every expected
    (method, seed) pair is present on both sides, otherwise ``difference``.
    """
    methods, seeds = tuple(methods), tuple(int(s) for s in seeds)
    for name, frame in (("S10 run", s10_raw), ("v4 file", v4_raw)):
        absent = [c for c in FIRST_88 if c not in frame.columns]
        if absent:
            raise ReproError(f"{name} lacks columns {absent[:5]}")
    expected = {(m, str(s)) for m in methods for s in seeds}

    def _select(frame: pd.DataFrame) -> pd.DataFrame:
        keep = (
            (frame["config_id"] == config_id)
            & frame["method"].isin(methods)
            & frame["seed"].isin([str(s) for s in seeds])
        )
        return frame.loc[keep]

    a = _index(_select(s10_raw), "the S10 run")
    b = _index(_select(v4_raw), "the v4 file")
    compared_columns = [c for c in FIRST_88 if c not in set(EXCLUDED_COLUMNS)]
    matched = sorted(set(a) & set(b), key=lambda k: (methods.index(k[0]), int(k[1])))

    rows: list[dict[str, Any]] = []
    for method, seed in matched:
        ra, rb = a[(method, seed)], b[(method, seed)]
        for col in compared_columns:
            rows.append(
                {
                    "config_id": config_id,
                    "method": method,
                    "seed": int(seed),
                    "column": col,
                    "s10_value": ra[col],
                    "v4_value": rb[col],
                    "equal": cells_equal(ra[col], rb[col]),
                }
            )
    differences = [r for r in rows if not r["equal"]]
    only_s10 = sorted(set(a) - set(b))
    only_v4 = sorted(set(b) - set(a))
    missing_s10 = sorted(expected - set(a))
    missing_v4 = sorted(expected - set(b))
    summary = {
        "expected_replications": len(expected),
        "s10_replications": len(a),
        "v4_replications": len(b),
        "matched_replications": len(matched),
        "columns_compared": len(compared_columns),
        "compared_cells": len(rows),
        "different_cells": len(differences),
        "replications_with_a_difference": len({(r["method"], r["seed"]) for r in differences}),
        "rows_only_in_s10": len(only_s10),
        "rows_only_in_v4": len(only_v4),
        "expected_rows_missing_in_s10": len(missing_s10),
        "expected_rows_missing_in_v4": len(missing_v4),
        "excluded_columns": ";".join(EXCLUDED_COLUMNS),
        "excluded_reason": "Timing_Columns, and run-naming labels (run_id, experiment, family_id) that differ by design",
        "v4_source": V4_RAW_REL,
    }
    clean = not differences and not missing_s10 and not missing_v4 and not only_s10 and not only_v4
    return ReproResult(
        rows=rows,
        verdict="no_difference" if clean else "difference",
        summary=summary,
        differences=differences,
    )


def run_repro_compare(
    run_dir: str | Path,
    *,
    v4_raw_path: Optional[str | Path] = None,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    repo_root: str | Path = C.REPO_ROOT,
) -> ReproResult:
    """Compare a complete ``repro`` run folder with the v4 file and write the two files."""
    from evaluation.s10.analysis.common import load_run

    run_dir = Path(run_dir)
    run = load_run(run_dir, allowed_run_types=("repro",))
    frames = [read_text_csv(p) for p in run.raw_files]
    s10_raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(FIRST_88))
    v4_path = Path(v4_raw_path) if v4_raw_path is not None else C.REPO_ROOT / V4_RAW_REL
    v4_raw = read_text_csv(v4_path)
    result = compare_repro(s10_raw, v4_raw)
    context = context_for_run_json(
        run.run_json, run_type="repro", seeds=range(1500, 1510), evidence_label="reproduction check"
    )
    writer = OutputWriter(
        run_dir, context, development_root=development_root, results_root=results_root, repo_dir=repo_root
    )
    common = dict(
        sources=[*run.raw_files, v4_path],
        row_filter=f"config_id = {V4_CONFIG_ID}, methods of Core_Method_Set, seeds 1500 to 1509",
        evidence_label="reproduction check",
    )
    writer.write_csv(
        "analysis/repro_comparison.csv",
        result.rows,
        REPRO_COLUMNS,
        derivation="cell by cell comparison of the first 88 Raw_Row columns with the v4 file (R20.2)",
        **common,
    )
    writer.write_csv(
        "analysis/repro_verdict.csv",
        result.verdict_rows(),
        VERDICT_COLUMNS,
        derivation="verdict and compared-cell count of the reproduction check (R20.2, R20.6)",
        **common,
    )
    return result


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="evaluation.s10.analysis.repro_compare", description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", required=True, help="complete repro run folder")
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run_repro_compare(args.run_dir)
    print(f"reproduction verdict: {result.verdict}")
    for key in ("compared_cells", "different_cells", "matched_replications", "expected_replications"):
        print(f"  {key}: {result.summary[key]}")
    for diff in result.differences[:20]:
        print(f"  difference: {diff['method']} seed {diff['seed']} {diff['column']}: {diff['s10_value']!r} vs {diff['v4_value']!r}")
    return 0 if result.verdict == "no_difference" else C.EXIT_ANALYSIS


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
