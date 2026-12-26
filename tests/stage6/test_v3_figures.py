"""V3.13: Figure_Builder drops the alpha x beta heatmap, draws error bars,
labels units from METRIC_UNITS, and builds captions from the source data.

Offline and deterministic. Each test writes only under pytest's ``tmp_path``.
Nothing reads or writes ``evaluation/results`` or the pilot folders.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# Import the module first: it selects the Agg backend before pyplot is used.
from evaluation import figures as fg
from matplotlib.container import ErrorbarContainer


def _alpha_frame(n_seeds: int) -> pd.DataFrame:
    """Synthetic alpha_raw-style rows: 2 alpha configs x 2 methods x n_seeds."""
    rows = []
    for alpha in (0.25, 0.75):
        for method in ("Proposed", "B3"):
            for seed in range(n_seeds):
                rows.append(
                    {
                        "config_id": f"alpha={alpha}",
                        "method": method,
                        "seed": seed,
                        "formation_rate": 0.5 + 0.1 * seed,
                    }
                )
    return pd.DataFrame(rows)


def test_alpha_beta_heatmap_is_not_a_figure():
    keys = [spec.key for spec in fg.FIGURE_SPECS]
    png_names = [spec.png_name for spec in fg.FIGURE_SPECS]
    assert "alpha_beta_heatmap" not in keys
    assert not any("heatmap" in name or "beta" in name for name in png_names)
    assert len(fg.FIGURE_SPECS) == 8


def test_error_bar_is_standard_error_of_seeds_when_no_intervals():
    # Four seeds with values 0.2, 0.4, 0.6, 0.8: mean 0.5, sample sd sqrt(0.2/3).
    df = pd.DataFrame({"x": [1, 1, 1, 1], "y": [0.2, 0.4, 0.6, 0.8], "seed": [0, 1, 2, 3]})
    xs, ys, yerr = fg._mean_by(df, "x", "y")
    expected_se = np.sqrt(0.2 / 3) / 2
    assert xs.tolist() == [1.0]
    assert ys[0] == pytest.approx(0.5)
    assert yerr[0, 0] == pytest.approx(expected_se)
    assert yerr[1, 0] == pytest.approx(expected_se)


def test_single_seed_point_gets_no_invented_bar():
    df = pd.DataFrame({"x": [2], "y": [0.7], "seed": [0]})
    _, ys, yerr = fg._mean_by(df, "x", "y")
    assert ys[0] == pytest.approx(0.7)
    assert np.isnan(yerr).all()


def test_error_bar_uses_ci_columns_when_present():
    df = pd.DataFrame(
        {
            "x": [1, 1, 1, 1],
            "y": [0.2, 0.4, 0.6, 0.8],
            "ci_low": [0.1] * 4,
            "ci_high": [0.7] * 4,
        }
    )
    _, ys, yerr = fg._mean_by(df, "x", "y")
    assert ys[0] == pytest.approx(0.5)
    assert yerr[0, 0] == pytest.approx(0.4)  # 0.5 - 0.1
    assert yerr[1, 0] == pytest.approx(0.2)  # 0.7 - 0.5


def test_rendered_line_has_error_bars_and_unit_labels():
    fig, ax = fg.plt.subplots()
    try:
        fg._render_formation_vs_alpha([_alpha_frame(4)], ax)
        assert any(isinstance(c, ErrorbarContainer) for c in ax.containers)
        assert ax.get_xlabel() == fg.METRIC_UNITS["alpha"]
        assert ax.get_ylabel() == fg.METRIC_UNITS["formation_rate"]
    finally:
        fg.plt.close(fig)


def test_caption_counts_come_from_the_plotted_points():
    points = [
        {"series": "Proposed", "x": 0.25, "n": 5},
        {"series": "B3", "x": 0.75, "n": 5},
    ]
    caption = fg._caption_text("Formation rate vs alpha", _alpha_frame(5), points)
    assert "Defined seeds per point: 5 at every point" in caption
    assert "mean of its defined seeds" in caption
    assert "one standard error" in caption
    assert "not a confidence interval" in caption
    assert "from 2 configurations" not in caption
    assert "mean over 5 seeds" not in caption


def test_caption_reports_smallest_and_largest_defined_count():
    points = [{"series": "a", "x": 1.0, "n": 4}, {"series": "a", "x": 2.0, "n": 100}]
    assert fg._count_text(points) == "4 to 100, smallest to largest"
    assert fg._count_text([]) == "no point has a defined value"


def _alpha_frame_with_undefined(undefined_seeds: int, method: str, alpha: float) -> pd.DataFrame:
    """Five seeds per point, with ``method`` at ``alpha`` undefined on all but ``undefined_seeds``."""
    df = _alpha_frame(5)
    mask = (df["config_id"] == f"alpha={alpha}") & (df["method"] == method)
    keep = df["seed"] < undefined_seeds
    df.loc[mask & ~keep, "formation_rate"] = np.nan
    return df


def test_manifest_lists_defined_count_per_point_and_caption_matches(tmp_path):
    _alpha_frame_with_undefined(2, "Proposed", 0.25).to_csv(tmp_path / "alpha_raw.csv", index=False)
    spec = next(s for s in fg.FIGURE_SPECS if s.key == "formation_vs_alpha")
    png = fg.build_figure(spec, tmp_path)
    import json
    manifest = json.loads((tmp_path / "formation_vs_alpha.manifest.json").read_text())
    points = manifest["defined_seeds_per_point"]
    by_key = {(p["series"], p["x"]): p["n"] for p in points}
    assert by_key[("Proposed", 0.25)] == 2
    assert by_key[("B3", 0.25)] == 5
    assert by_key[("Proposed", 0.75)] == 5
    assert any("alpha_raw.csv" in src["path"] for src in manifest["sources"])
    assert fg._count_text(points) == "2 to 5, smallest to largest"
    assert png.exists()


def test_undefined_point_is_not_drawn_or_counted(tmp_path):
    _alpha_frame_with_undefined(0, "Proposed", 0.25).to_csv(tmp_path / "alpha_raw.csv", index=False)
    spec = next(s for s in fg.FIGURE_SPECS if s.key == "formation_vs_alpha")
    fg.build_figure(spec, tmp_path)
    import json
    points = json.loads((tmp_path / "formation_vs_alpha.manifest.json").read_text())["defined_seeds_per_point"]
    assert ("Proposed", 0.25) not in {(p["series"], p["x"]) for p in points}
    assert all(p["n"] > 0 for p in points)


def test_missing_csv_raises_naming_file_and_writes_no_png(tmp_path):
    spec = next(s for s in fg.FIGURE_SPECS if s.key == "formation_vs_alpha")
    with pytest.raises(FileNotFoundError, match="alpha_raw.csv"):
        fg.build_figure(spec, tmp_path)
    assert not (tmp_path / "formation_vs_alpha.png").exists()


def test_build_figure_writes_png_from_synthetic_csv(tmp_path):
    _alpha_frame(5).to_csv(tmp_path / "alpha_raw.csv", index=False)
    spec = next(s for s in fg.FIGURE_SPECS if s.key == "formation_vs_alpha")
    png = fg.build_figure(spec, tmp_path)
    assert png.name == "formation_vs_alpha.png"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
