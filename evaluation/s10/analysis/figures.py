"""One PNG per factor: the change from the Baseline_Cell (R18.8).

The script that makes each figure is this file, function ``factor_figure``; the Manifest of every PNG names
it. The plotted values are the rows of ``s10_factor_<factor>.csv`` (metric ``recovery_rate``): the mean
paired difference of each method with its BCa interval. A row with no interval is drawn as a point without
a bar. The figure carries the label ``descriptive`` and the words "exploratory, uncorrected".
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from evaluation.s10.outputs import METHOD_LABELS, OutputWriter

__all__ = ["FIGURE_SCRIPT", "FIGURE_METRIC", "factor_figure", "write_factor_figures"]

FIGURE_SCRIPT = "evaluation/s10/analysis/figures.py::factor_figure"
FIGURE_METRIC = "recovery_rate"


def factor_figure(table: pd.DataFrame, factor: str, *, metric: str = FIGURE_METRIC) -> bytes:
    """PNG bytes of the change from the Baseline_Cell for one factor."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    sub = table[table["metric"] == metric].copy()
    cells = list(dict.fromkeys(sub["config_id"]))
    methods = list(dict.fromkeys(sub["method"]))
    fig, ax = plt.subplots(figsize=(max(4.0, 1.4 * max(1, len(cells)) + 2.0), 3.6), dpi=120)
    n = max(1, len(methods))
    width = 0.8 / n
    for j, method in enumerate(methods):
        xs, ys, lows, highs = [], [], [], []
        for i, cell in enumerate(cells):
            row = sub[(sub["config_id"] == cell) & (sub["method"] == method)]
            if row.empty:
                continue
            mean = pd.to_numeric(row["mean_diff"], errors="coerce").iloc[0]
            if pd.isna(mean):
                continue
            low = pd.to_numeric(row["ci_low"], errors="coerce").iloc[0]
            high = pd.to_numeric(row["ci_high"], errors="coerce").iloc[0]
            xs.append(i - 0.4 + width * (j + 0.5))
            ys.append(float(mean))
            lows.append(float(mean - low) if pd.notna(low) else 0.0)
            highs.append(float(high - mean) if pd.notna(high) else 0.0)
        if xs:
            ax.errorbar(xs, ys, yerr=[lows, highs], fmt="o", capsize=2, label=METHOD_LABELS.get(method, method))
    ax.axhline(0.0, color="grey", linewidth=0.8)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([c.replace("S10_", "") for c in cells], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(f"{metric}: Cell minus S10_BASE")
    ax.set_title(f"Factor {factor}: change from the Baseline_Cell\n(descriptive, exploratory, BCa interval, uncorrected)", fontsize=9)
    if methods:
        ax.legend(fontsize=7)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", metadata={"Software": ""})
    plt.close(fig)
    return buffer.getvalue()


def write_factor_figures(
    writer: OutputWriter,
    factor_tables: Mapping[str, pd.DataFrame],
    table_paths: Mapping[str, Path],
    *,
    row_filter: str,
) -> list[Path]:
    """Write ``figures/s10_factor_<factor>.png`` and its Manifest for every factor table."""
    written = []
    for slug, table in factor_tables.items():
        written.append(
            writer.write_png(
                f"figures/s10_factor_{slug}.png",
                factor_figure(table, slug),
                sources=[table_paths[slug]] if slug in table_paths else [],
                row_filter=f"{row_filter}; metric = {FIGURE_METRIC}",
                derivation=f"made by {FIGURE_SCRIPT} from s10_factor_{slug}.csv",
                evidence_label="descriptive",
                extra={"figure_script": FIGURE_SCRIPT, "factor": slug},
            )
        )
    return written
