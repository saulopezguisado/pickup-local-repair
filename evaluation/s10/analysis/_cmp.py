"""Shared helpers of the identity and reproduction comparators (R9.14, R9.19, R20.2).

Both comparators read CSV files as text (no type conversion) and compare cell by cell. Two cells
are equal when their text is equal, or when both parse as numbers and are equal, or when both are
NaN or blank (an undefined value is the same in both files). Nothing is rounded: a difference in
the last digit is a difference.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

__all__ = [
    "RAW_TIMING_COLUMNS",
    "cells_equal",
    "context_for_run_json",
    "read_text_csv",
]

#: Timing_Columns of the glossary that are Raw_Row columns (requirements, Glossary).
RAW_TIMING_COLUMNS: tuple[str, ...] = (
    "runtime_s",
    "graph_build_s",
    "runtime_total_s",
    "peak_rss_mb",
    "handler_wall_s_mean",
    "wallclock_utc",
    "replication_wall_s",
)


def read_text_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV with every cell as text; a blank stays an empty string."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _as_float(text: str) -> Optional[float]:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def cells_equal(a: Any, b: Any) -> bool:
    """Equality of two CSV cells read as text (see the module text)."""
    x = "" if a is None else str(a)
    y = "" if b is None else str(b)
    if x == y:
        return True
    xf = float("nan") if x == "" else _as_float(x)
    yf = float("nan") if y == "" else _as_float(y)
    if xf is None or yf is None:
        return False
    if math.isnan(xf) or math.isnan(yf):
        return math.isnan(xf) and math.isnan(yf)
    return xf == yf


def context_for_run_json(
    run_json: Mapping[str, Any],
    *,
    run_type: str,
    seeds: Sequence[int],
    evidence_label: str,
):
    """A ``ManifestContext`` for an analysis file written inside an existing run folder."""
    from evaluation.s10.outputs import ManifestContext

    return ManifestContext(
        run_id=str(run_json.get("run_id", "")),
        run_type=run_type,
        config_ids=tuple(str(c) for c in run_json.get("config_ids") or ()),
        seed_list_sha256=dict(run_json.get("seed_list_sha256") or {}),
        amendment_v1_sha256=str(run_json.get("amendment_v1_sha256") or ""),
        code_git_commit=str(run_json.get("code_git_commit") or ""),
        start_method=str(run_json.get("start_method") or ""),
        seeds=tuple(int(s) for s in seeds),
        evidence_label=evidence_label,
    )
