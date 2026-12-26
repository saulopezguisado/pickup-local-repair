"""Figure_Builder for the PitchUp research harness (Req 16.3, 16.9).

The Figure_Builder is the Stage 6 component that turns the result CSVs the
Experiment_Runner (``evaluation/runner.py``, task 25.1) already wrote into the
PNG figures the paper shows (Req 16.3). It reads **only** CSV files that are
already present in the Results_Directory -- it never re-runs an experiment, and
it never reads anything but a CSV -- so every pixel of every figure traces back
to a committed result file with its own Manifest.

What this module does (task 25.2)
---------------------------------
* :func:`build_all` walks a fixed list of figure specifications (one per figure
  Req 16.3 enumerates). For each figure it checks that every source CSV it needs
  is present in the Results_Directory; if one is missing it raises a
  :class:`FileNotFoundError` naming that file and does **not** write the figure's
  PNG (Req 16.9).
* When the sources are present it loads them with pandas, renders the figure on
  the non-interactive ``Agg`` backend, and saves a PNG with **fixed** metadata
  (no timestamps, no library version) so two builds of the same data produce
  byte-stable PNGs (Req 16.5 reproducibility, extended to figures).
* Immediately after writing each PNG it writes the PNG's Manifest listing the
  source CSV(s) the figure was built from (Req 16.2, 16.3 "Each figure's
  Manifest SHALL list the CSV file(s) the figure was built from").

The figures (Req 16.3)
----------------------
At least these eight, each with the CSV(s) it reads (the alpha x beta heatmap
is removed, Req 16.3 as amended):

======================================  ===========================
figure                                  source CSV(s)
======================================  ===========================
runtime vs Players                      scalability_raw.csv
runtime vs Games                        scalability_raw.csv
|E| vs problem size                     scalability_raw.csv
formation/quality gap vs problem size   e6_raw.csv
formation rate vs density               e2_raw.csv
recovery rate vs cancellation rate      e3_raw.csv
Churn vs gamma                          gamma_raw.csv
formation rate vs alpha                 alpha_raw.csv
======================================  ===========================

Imports (design "stdlib + matplotlib + pandas + numpy")
-------------------------------------------------------
This module lives in ``evaluation/`` so it may import matplotlib, pandas, and
NumPy (Req 1.2 constrains only ``engine/``). It selects the ``Agg`` backend with
``matplotlib.use("Agg")`` **before** importing ``pyplot`` so no display is ever
needed and importing the module is side-effect-free beyond backend selection.
It reuses :func:`evaluation.manifest.write_manifest` for the per-PNG Manifest and
the ``*_COLUMNS`` schemas exported by :mod:`evaluation.runner` for the raw-CSV
column names, so a column rename in the runner surfaces here rather than silently
drifting.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import matplotlib

# Select the non-interactive backend before pyplot is imported (design note:
# "matplotlib uses the Agg backend ... so PNGs depend only on data"). This makes
# the module importable in a headless process and keeps rendering deterministic.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation.manifest import write_manifest  # noqa: E402

__all__ = [
    "FIGURE_SPECS",
    "FigureSpec",
    "build_all",
    "build_figure",
    "fixed_png_metadata",
]


# ===========================================================================
# Deterministic PNG metadata (Req 16.5 reproducibility, applied to figures)
# ===========================================================================
def fixed_png_metadata() -> dict[str, str]:
    """Return the fixed PNG text metadata used for every figure.

    matplotlib's PNG writer, left to its defaults, stamps a ``Software`` key
    (containing the matplotlib version) and, when asked, a ``Creation Time``.
    Both would make two builds of the same data differ byte-for-byte. Passing
    these keys with empty values pins them to a constant, so the only remaining
    variation is in the pixel data itself, which depends solely on the CSV
    contents. The keys are chosen from the PNG tEXt keys matplotlib recognises so
    nothing dynamic is embedded.
    """
    return {
        "Software": "",
        "Creation Time": "",
        "Source": "",
        "Author": "",
        "Description": "",
    }


# Rendering constants kept fixed so output depends only on the data.
_FIGSIZE = (6.0, 4.6)
_DPI = 100
# Caption sits under the axes: wrapped to this many characters, in the bottom
# fraction of the figure that tight_layout leaves free.
_CAPTION_WRAP = 100
_CAPTION_RESERVE = 0.16

#: Unit of every plotted quantity, keyed by the metric or axis column name. Axis
#: labels read from this dictionary so each unit is written in one place. A
#: missing key raises KeyError rather than drawing an unlabeled axis.
METRIC_UNITS: dict[str, str] = {
    "n_players": "players (count)",
    "n_games": "games (count)",
    "size": "problem size |P| x |G| (count)",
    "n_edges": "eligibility edges (count)",
    "runtime_s": "runtime (s)",
    "formation_rate": "formation rate (fraction of games)",
    "optimality_gap": "optimality gap (fraction of exact optimum)",
    "recovery_rate": "recovery rate (fraction of cancellations)",
    "churn_total": "total churn (count)",
    "cancel_prob": "cancellation probability (fraction)",
    "gamma": "gamma (unitless churn penalty weight)",
    "alpha": "alpha (unitless distance/temporal weight)",
}


def _unit(metric: str) -> str:
    """Axis label for ``metric``: the METRIC_UNITS text, which states the unit."""
    return METRIC_UNITS[metric]


# ===========================================================================
# Figure specification
# ===========================================================================
@dataclass(frozen=True)
class FigureSpec:
    """One figure: its output PNG name, source CSVs, and render function.

    ``sources`` are file *names* (not paths) expected in the Results_Directory;
    :func:`build_all` resolves them against the directory and checks existence
    before calling ``render``. ``render`` receives the already-loaded source
    DataFrames (in ``sources`` order) and the matplotlib ``Axes`` to draw on; it
    must not touch the filesystem. ``title`` labels the figure for humans.
    """

    key: str
    png_name: str
    title: str
    sources: tuple[str, ...]
    render: Callable[[Sequence[pd.DataFrame], "plt.Axes"], None]


# ===========================================================================
# Small plotting helpers (shared by the render functions)
# ===========================================================================
def _numeric(series: pd.Series) -> pd.Series:
    """Coerce a raw-CSV column (strings/blanks/NaN) to float, dropping nothing."""
    return pd.to_numeric(series, errors="coerce")


def _defined(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Rows where ``metric`` is numeric and its ``<metric>_undefined`` flag isn't True.

    Raw CSVs carry a ``<metric>_undefined`` boolean beside each metric that can be
    NaN (design raw-CSV "Flags" group); an undefined value is never plotted.
    """
    out = df.copy()
    out[metric] = _numeric(out[metric])
    flag = f"{metric}_undefined"
    if flag in out.columns:
        mask = out[flag].astype(str).str.lower() != "true"
        out = out[mask]
    return out[out[metric].notna()]


_CI_LOW, _CI_HIGH = "ci_low", "ci_high"

# One entry per plotted point while build_figure renders a figure: the series, the
# x value, and the count of defined Replications behind the point (Req 16.10).
# None outside a build, so the helpers record nothing when called directly.
_POINT_LOG: list[dict[str, object]] | None = None


def _has_intervals(df: pd.DataFrame) -> bool:
    """True when the frame carries the 95% interval columns ``ci_low``/``ci_high``."""
    return _CI_LOW in df.columns and _CI_HIGH in df.columns


def _mean_by(
    df: pd.DataFrame, x: str, y: str, series: str = ""
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean of ``y`` per numeric ``x``, sorted ascending, with error-bar lengths.

    Returns ``(xs, ys, yerr)`` where ``yerr`` is a 2 x N array of lower and upper
    bar lengths. Rows sharing an ``x`` value are averaged so each line has one
    point per distinct ``x``. The count of defined Replications at each point is
    logged for the caption and Manifest while a figure is built (Req 16.10).

    * If the frame has ``ci_low`` and ``ci_high`` columns, each bar runs from the
      mean to the averaged interval ends.
    * Otherwise each bar is one standard error of the values,
      ``sd(ddof=1) / sqrt(n)``. A group with a single value has no spread, so its
      bar is NaN and matplotlib draws none. No width is invented.
    """
    sub = df.copy()
    sub[x] = _numeric(sub[x])
    sub[y] = _numeric(sub[y])
    sub = sub[sub[x].notna()]
    grouped = sub.groupby(x)[y]
    mean = grouped.mean().sort_index()
    defined = sub[sub[y].notna()]
    if "seed" in defined.columns:
        counts = defined.groupby(x)["seed"].nunique()
    else:
        counts = defined.groupby(x)[y].count()
    counts = counts.reindex(mean.index).fillna(0).astype(int)
    if _POINT_LOG is not None:
        for xv, n in zip(mean.index, counts):
            if n > 0:
                _POINT_LOG.append({"series": series, "x": float(xv), "n": int(n)})
    if _has_intervals(sub):
        bounds = (
            sub.assign(**{c: _numeric(sub[c]) for c in (_CI_LOW, _CI_HIGH)})
            .groupby(x)[[_CI_LOW, _CI_HIGH]]
            .mean()
            .reindex(mean.index)
        )
        lower = (mean - bounds[_CI_LOW]).to_numpy(dtype=float)
        upper = (bounds[_CI_HIGH] - mean).to_numpy(dtype=float)
    else:
        se = (grouped.std(ddof=1) / np.sqrt(grouped.count())).reindex(mean.index)
        lower = upper = se.to_numpy(dtype=float)
    yerr = np.vstack([lower, upper])
    return mean.index.to_numpy(dtype=float), mean.to_numpy(dtype=float), yerr


def _draw_series(
    ax: "plt.Axes",
    xs: np.ndarray,
    ys: np.ndarray,
    yerr: np.ndarray,
    **style: object,
) -> None:
    """Draw one point-and-line series with an error bar on every point."""
    ax.errorbar(xs, ys, yerr=yerr, marker=style.pop("marker", "o"), capsize=3, **style)


def _line_per_method(ax: "plt.Axes", df: pd.DataFrame, x: str, y: str) -> None:
    """Draw one sorted mean line per Method, so methods are comparable on a figure."""
    if "method" in df.columns:
        for method in sorted(df["method"].dropna().unique()):
            md = df[df["method"] == method]
            xs, ys, yerr = _mean_by(md, x, y, series=str(method))
            if xs.size:
                _draw_series(ax, xs, ys, yerr, label=str(method))
        ax.legend(fontsize="small")
    else:
        xs, ys, yerr = _mean_by(df, x, y)
        _draw_series(ax, xs, ys, yerr)


_FLOAT_IN_ID = re.compile(r"=\s*(-?\d+(?:\.\d+)?)")


def _value_from_config_id(config_id: str, key: str) -> float:
    """Pull a swept numeric value like ``alpha=0.5`` out of a ``config_id`` string.

    Sweep configs label each point as ``..._<field>=<value>`` (runner
    ``_resolve_run_configs``); the alpha/gamma figures recover the swept value
    from that label because the raw CSV has no dedicated sweep column. Returns NaN
    when the key/number is absent so the row is dropped from the figure.
    """
    m = re.search(rf"{re.escape(key)}\s*=\s*(-?\d+(?:\.\d+)?)", str(config_id))
    return float(m.group(1)) if m else float("nan")


# ===========================================================================
# Render functions (one per Req 16.3 figure)
# ===========================================================================
def _render_runtime_vs_players(frames: Sequence[pd.DataFrame], ax: "plt.Axes") -> None:
    df = _defined(frames[0], "runtime_s")
    _line_per_method(ax, df, "n_players", "runtime_s")
    ax.set_xlabel(_unit("n_players"))
    ax.set_ylabel(_unit("runtime_s"))
    ax.set_title("Runtime vs Players")


def _render_runtime_vs_games(frames: Sequence[pd.DataFrame], ax: "plt.Axes") -> None:
    df = _defined(frames[0], "runtime_s")
    _line_per_method(ax, df, "n_games", "runtime_s")
    ax.set_xlabel(_unit("n_games"))
    ax.set_ylabel(_unit("runtime_s"))
    ax.set_title("Runtime vs Games")


def _render_edges_vs_size(frames: Sequence[pd.DataFrame], ax: "plt.Axes") -> None:
    df = frames[0].copy()
    df["n_edges"] = _numeric(df["n_edges"])
    df["_size"] = _numeric(df["n_players"]) * _numeric(df["n_games"])
    df = df[df["n_edges"].notna() & df["_size"].notna()]
    xs, ys, yerr = _mean_by(df, "_size", "n_edges", series="eligibility edges")
    _draw_series(ax, xs, ys, yerr)
    ax.set_xlabel(_unit("size"))
    ax.set_ylabel(_unit("n_edges"))
    ax.set_title("Eligibility edges vs problem size")


def _render_gap_vs_size(frames: Sequence[pd.DataFrame], ax: "plt.Axes") -> None:
    df = frames[0].copy()
    df["_size"] = _numeric(df["n_players"]) * _numeric(df["n_games"])
    df = df[df["_size"].notna()]
    fg = _defined(df, "formation_gap")
    xs, ys, yerr = _mean_by(fg, "_size", "formation_gap", series="formation gap")
    if xs.size:
        _draw_series(ax, xs, ys, yerr, marker="o", label="formation gap")
    # Quality gap is only defined on seeds where Y_method == Y_exact (Req 6.9),
    # so it is plotted only where defined values exist.
    qg = _defined(df, "quality_gap")
    xs2, ys2, yerr2 = _mean_by(qg, "_size", "quality_gap", series="quality gap")
    if xs2.size:
        _draw_series(ax, xs2, ys2, yerr2, marker="s", label="quality gap")
    ax.legend(fontsize="small")
    ax.set_xlabel(_unit("size"))
    ax.set_ylabel(_unit("optimality_gap"))
    ax.set_title("Formation / quality gap vs problem size")


def _render_formation_vs_density(frames: Sequence[pd.DataFrame], ax: "plt.Axes") -> None:
    # E2 sweeps the player count (density proxy, Req 13.2); formation rate vs |P|.
    df = _defined(frames[0], "formation_rate")
    _line_per_method(ax, df, "n_players", "formation_rate")
    ax.set_xlabel(_unit("n_players"))
    ax.set_ylabel(_unit("formation_rate"))
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Formation rate vs density")


def _render_recovery_vs_cancel(frames: Sequence[pd.DataFrame], ax: "plt.Axes") -> None:
    # E3 sweeps the cancellation probability p via config.sim.cancel_prob; the
    # swept value is encoded in config_id as "cancel_prob=<p>".
    df = _defined(frames[0], "recovery_rate")
    df = df.copy()
    df["_p"] = df["config_id"].map(lambda c: _value_from_config_id(c, "cancel_prob"))
    df = df[df["_p"].notna()]
    _line_per_method(ax, df, "_p", "recovery_rate")
    ax.set_xlabel(_unit("cancel_prob"))
    ax.set_ylabel(_unit("recovery_rate"))
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Recovery rate vs cancellation rate")


def _render_churn_vs_gamma(frames: Sequence[pd.DataFrame], ax: "plt.Axes") -> None:
    df = _defined(frames[0], "churn_total")
    df = df.copy()
    df["_gamma"] = df["config_id"].map(lambda c: _value_from_config_id(c, "gamma"))
    df = df[df["_gamma"].notna()]
    _line_per_method(ax, df, "_gamma", "churn_total")
    ax.set_xlabel(_unit("gamma"))
    ax.set_ylabel(_unit("churn_total"))
    ax.set_title("Churn vs gamma")


def _render_formation_vs_alpha(frames: Sequence[pd.DataFrame], ax: "plt.Axes") -> None:
    df = _defined(frames[0], "formation_rate")
    df = df.copy()
    df["_alpha"] = df["config_id"].map(lambda c: _value_from_config_id(c, "alpha"))
    df = df[df["_alpha"].notna()]
    _line_per_method(ax, df, "_alpha", "formation_rate")
    ax.set_xlabel(_unit("alpha"))
    ax.set_ylabel(_unit("formation_rate"))
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Formation rate vs alpha")


# ===========================================================================
# The fixed figure list (Req 16.3)
# ===========================================================================
FIGURE_SPECS: tuple[FigureSpec, ...] = (
    FigureSpec(
        key="runtime_vs_players",
        png_name="runtime_vs_players.png",
        title="Runtime vs Players",
        sources=("scalability_raw.csv",),
        render=_render_runtime_vs_players,
    ),
    FigureSpec(
        key="runtime_vs_games",
        png_name="runtime_vs_games.png",
        title="Runtime vs Games",
        sources=("scalability_raw.csv",),
        render=_render_runtime_vs_games,
    ),
    FigureSpec(
        key="edges_vs_size",
        png_name="edges_vs_size.png",
        title="Eligibility edges vs problem size",
        sources=("scalability_raw.csv",),
        render=_render_edges_vs_size,
    ),
    FigureSpec(
        key="gap_vs_size",
        png_name="gap_vs_size.png",
        title="Formation / quality gap vs problem size",
        sources=("e6_raw.csv",),
        render=_render_gap_vs_size,
    ),
    FigureSpec(
        key="formation_vs_density",
        png_name="formation_vs_density.png",
        title="Formation rate vs density",
        sources=("e2_raw.csv",),
        render=_render_formation_vs_density,
    ),
    FigureSpec(
        key="recovery_vs_cancel",
        png_name="recovery_vs_cancel.png",
        title="Recovery rate vs cancellation rate",
        sources=("e3_raw.csv",),
        render=_render_recovery_vs_cancel,
    ),
    FigureSpec(
        key="churn_vs_gamma",
        png_name="churn_vs_gamma.png",
        title="Churn vs gamma",
        sources=("gamma_raw.csv",),
        render=_render_churn_vs_gamma,
    ),
    FigureSpec(
        key="formation_vs_alpha",
        png_name="formation_vs_alpha.png",
        title="Formation rate vs alpha",
        sources=("alpha_raw.csv",),
        render=_render_formation_vs_alpha,
    ),
)


# ===========================================================================
# Building
# ===========================================================================
def _error_bar_text(raw: pd.DataFrame) -> str:
    """Describe the error bars the figure actually draws, from the raw frame's columns."""
    if _has_intervals(raw):
        return "95% interval from the ci_low and ci_high columns"
    return (
        "one standard error of the defined seeds at each point, not a confidence "
        "interval; a point with one defined seed has no bar. The source CSV has no "
        "ci_low or ci_high columns, so no 95% BCa interval is drawn"
    )


def _count_text(points: list[dict[str, object]]) -> str:
    """Smallest and largest defined count over the plotted points (Req 16.10)."""
    if not points:
        return "no point has a defined value"
    counts = [int(p["n"]) for p in points]
    lo, hi = min(counts), max(counts)
    if lo == hi:
        return f"{lo} at every point"
    return f"{lo} to {hi}, smallest to largest"


def _caption_text(title: str, raw: pd.DataFrame, points: list[dict[str, object]]) -> str:
    """Caption built from the plotted points and the source frame (Req 16.10).

    The counts are the defined Replications behind each plotted point, not the
    seeds in the whole source file, so no number is written by hand.
    """
    return (
        f"{title}. Each point is the mean of its defined seeds. "
        f"Defined seeds per point: {_count_text(points)}. "
        f"Error bars: {_error_bar_text(raw)}."
    )


def build_figure(spec: FigureSpec, results_dir: str | Path) -> Path:
    """Build one figure from CSVs in ``results_dir`` and return the PNG path.

    Checks every source CSV named by ``spec`` is present **first**; a missing one
    raises :class:`FileNotFoundError` naming that file and no PNG is written
    (Req 16.9). On success the figure is rendered on the ``Agg`` backend, saved
    with fixed metadata, and its Manifest (listing the source CSVs) is written
    (Req 16.2, 16.3).
    """
    results_dir = Path(results_dir)
    source_paths: list[Path] = []
    for name in spec.sources:
        p = results_dir / name
        if not p.is_file():
            # Name the missing file and do not write the figure (Req 16.9).
            raise FileNotFoundError(
                f"Figure {spec.key!r} needs source CSV {name!r} which is missing "
                f"from the Results_Directory ({p})"
            )
        source_paths.append(p)

    frames = [pd.read_csv(p) for p in source_paths]

    global _POINT_LOG
    fig, ax = plt.subplots(figsize=_FIGSIZE, dpi=_DPI)
    _POINT_LOG = []
    try:
        spec.render(frames, ax)
        points = list(_POINT_LOG)
        fig.tight_layout(rect=(0, _CAPTION_RESERVE, 1, 1))
        caption = textwrap.fill(_caption_text(spec.title, frames[0], points), _CAPTION_WRAP)
        fig.text(0.01, 0.01, caption, fontsize="x-small", ha="left", va="bottom")
        png_path = results_dir / spec.png_name
        # Fixed metadata => byte-stable PNGs across builds (Req 16.5).
        fig.savefig(png_path, format="png", metadata=fixed_png_metadata())
    finally:
        plt.close(fig)
        _POINT_LOG = None

    # Manifest naming the exact CSV(s) this figure was built from (Req 16.3).
    write_manifest(
        png_path,
        sources=[str(p) for p in source_paths],
        extra={"defined_seeds_per_point": points},
    )
    return png_path


def build_all(results_dir: str | Path) -> list[Path]:
    """Build every Req 16.3 figure from the CSVs already in ``results_dir``.

    Reads only CSV files already present in the Results_Directory -- it never
    re-runs an experiment (design "PNGs from CSVs only"). Each figure is built in
    the fixed :data:`FIGURE_SPECS` order; a missing source CSV raises a
    :class:`FileNotFoundError` naming the file and that figure's PNG is not
    written (Req 16.9). Returns the list of PNG paths written, in build order.

    The raise is intentionally eager: a run that cannot produce a required figure
    should fail loudly (run_all, task 25.4, surfaces it as a non-zero exit)
    rather than silently emitting a partial figure set.
    """
    results_dir = Path(results_dir)
    written: list[Path] = []
    for spec in FIGURE_SPECS:
        written.append(build_figure(spec, results_dir))
    return written
