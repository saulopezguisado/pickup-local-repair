"""S10 task 9: the S10 analysis reproduces the v4 p = 0.30 reliability, summary and primary statistics.

R10.7 and decision D15. Input: ``evaluation/results_v4/runs/s9c-20261207T082806Z-recovery/recovery/
s9r_recovery_raw.csv`` (cell ``S9R_FINAL_p030``, seeds 1500 to 1699). Counts, text fields and seed-list
hashes must be equal, every other number within a relative 10^-12, a blank equals an empty string, and the
largest difference found is reported. Read-only on the v4 files.
"""
from __future__ import annotations

import io
import re

import pandas as pd
import pytest

from evaluation.s10 import constants as C
from evaluation.s10.analysis.common import Plan
from evaluation.s10.analysis.families import build_cell_family
from evaluation.s10.analysis.reliability import build_reliability, build_summary
from evaluation.s9.analyze_static import PairSpec, default_stats_config

V4_RUN = C.REPO_ROOT / "evaluation" / "results_v4" / "runs" / "s9c-20261207T082806Z-recovery"
CELL = "S9R_FINAL_p030"
TOLERANCE = 1e-12
INT_RE = re.compile(r"^-?\d+$")


def _read_str(source) -> pd.DataFrame:
    return pd.read_csv(source, dtype=str, keep_default_na=False)


def _as_text_frame(frame: pd.DataFrame, columns) -> pd.DataFrame:
    return _read_str(io.StringIO(frame[list(columns)].to_csv(index=False)))


def compare_text_frames(mine: pd.DataFrame, v4: pd.DataFrame) -> tuple[float, list[str]]:
    """Compare two text frames cell by cell. Returns ``(largest relative difference, mismatches)``.

    Integers (counts), booleans, hashes and other text must be equal; a number with a fraction or an
    exponent may differ by a relative 10^-12. A blank equals an empty string (both read as '').
    """
    assert list(mine.columns) == list(v4.columns) and len(mine) == len(v4), (list(mine.columns), len(mine), len(v4))
    largest, bad = 0.0, []
    for col in v4.columns:
        for i, (a, b) in enumerate(zip(mine[col], v4[col])):
            if a == b:
                continue
            try:
                fa, fb = float(a), float(b)
            except ValueError:
                bad.append(f"{col}[{i}]: {a!r} != {b!r}")
                continue
            if INT_RE.match(a) and INT_RE.match(b):
                bad.append(f"{col}[{i}] (count): {a} != {b}")
                continue
            rel = abs(fa - fb) / max(abs(fa), abs(fb), 1e-300)
            largest = max(largest, rel)
            if rel > TOLERANCE:
                bad.append(f"{col}[{i}]: {a} vs {b} (relative {rel:.3e})")
    return largest, bad


@pytest.fixture(scope="module")
def v4_inputs():
    raw_path = V4_RUN / "recovery" / "s9r_recovery_raw.csv"
    if not raw_path.is_file():
        pytest.fail(f"v4 raw file missing: {raw_path}")
    raw = pd.read_csv(raw_path, low_memory=False)
    raw = raw[raw["config_id"] == CELL].copy()
    rel_v4 = _read_str(V4_RUN / "recovery" / "s9r_recovery_reliability.csv")
    rel_v4 = rel_v4[rel_v4["config_id"] == CELL].reset_index(drop=True)
    summary_v4 = _read_str(V4_RUN / "recovery" / "s9r_recovery_summary.csv")
    summary_v4 = summary_v4[summary_v4["config_id"] == CELL].reset_index(drop=True)
    stats_v4 = _read_str(V4_RUN / "reports" / "s9r_recovery_primary_stats.csv")
    stats_v4 = stats_v4[stats_v4["config_id"] == CELL].reset_index(drop=True)
    methods = tuple(rel_v4["method"])
    plan = Plan(
        cells=(CELL,),
        planned_seeds=tuple(range(1500, 1700)),
        baseline=CELL,
        methods_by_cell={CELL: methods},
        lr=C.METHOD_LR,
    )
    return raw, rel_v4, summary_v4, stats_v4, plan


@pytest.mark.criteria("S10-R10.7")
def test_reliability_reproduces_v4(v4_inputs) -> None:
    raw, rel_v4, _, _, plan = v4_inputs
    assert len(raw) > 1000 and len(rel_v4) >= 5
    rel = build_reliability(raw, pd.DataFrame(), plan)
    largest, bad = compare_text_frames(_as_text_frame(rel, rel_v4.columns), rel_v4)
    print(f"reliability: largest relative difference {largest:.3e}")
    assert not bad, bad[:10]
    assert largest <= TOLERANCE


@pytest.mark.criteria("S10-R10.7")
def test_summary_reproduces_v4(v4_inputs) -> None:
    raw, rel_v4, summary_v4, _, plan = v4_inputs
    rel = build_reliability(raw, pd.DataFrame(), plan)
    source = summary_v4["source_csv"].iloc[0]  # a pass-through argument, not a computed value
    summary = build_summary(raw, pd.DataFrame(), plan, rel, source_csv=source)
    largest, bad = compare_text_frames(_as_text_frame(summary, summary_v4.columns), summary_v4)
    print(f"summary: largest relative difference {largest:.3e}")
    assert not bad, bad[:10]
    assert largest <= TOLERANCE


@pytest.mark.criteria("S10-R10.7", "S10-R11.3", "S10-R11.5")
def test_primary_stats_reproduce_v4(v4_inputs) -> None:
    raw, _, _, stats_v4, plan = v4_inputs
    rel = build_reliability(raw, pd.DataFrame(), plan)
    comparators = [p.split(" vs ")[1] for p in stats_v4["raw_method_pair"]]
    assert comparators == ["B1", "B2", "B3", "B4"]
    specs = tuple(
        PairSpec(CELL, C.METHOD_LR, m, "recovery_rate", "S9_RECOVERY_PRIMARY", "primary") for m in comparators
    )
    rows, holm_rows = build_cell_family(raw, specs, rel, default_stats_config())  # frozen stats.toml, 9,999 resamples
    mine = pd.DataFrame.from_records(rows)
    largest, bad = compare_text_frames(_as_text_frame(mine, stats_v4.columns), stats_v4)
    print(f"primary stats: largest relative difference {largest:.3e}")
    assert not bad, bad[:10]
    assert largest <= TOLERANCE
    assert all(r["check_passed"] for r in holm_rows)
