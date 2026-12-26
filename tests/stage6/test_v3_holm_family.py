"""Stage 6 unit tests for the Holm family rule (protocol section 4c, Req 15.4).

Holm correction runs once per (experiment, metric) family across the
configurations of one experiment. Friedman rows are not adjusted. These tests
build their own two-configuration frames in memory. They use no files and no
network.
"""

from __future__ import annotations

import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from evaluation import run_all
from evaluation.stats import (
    StatsConfig,
    compare,
    compare_unadjusted,
    holm_comparisons,
)

# A small resample budget keeps the test fast. Determinism is what is checked.
_FAST_CFG = StatsConfig(n_resamples=999, n_permutations=199)

_METRIC = "formation_rate"
_A = [1.00, 0.90, 1.20, 0.70, 1.10, 0.80, 1.30, 0.60, 1.00, 0.95, 1.15, 0.85]
_OFFSETS_C1 = [0.30, 0.10, 0.25, 0.05, 0.40, 0.15, 0.20, 0.35, 0.10, 0.30, 0.05, 0.25]
_OFFSETS_C2 = [0.10, -0.05, 0.12, 0.02, 0.09, -0.03, 0.11, 0.04, 0.08, -0.02, 0.10, 0.06]


def _long_df(values: dict[str, dict[str, list[float]]], *, metric: str) -> pd.DataFrame:
    """Build the per-seed long frame that ``compare`` reads.

    ``values`` maps configuration -> method -> per-seed values (seed = position).
    """
    rows = []
    for cfg, by_method in values.items():
        for method, vals in by_method.items():
            for seed, value in enumerate(vals):
                rows.append(
                    {
                        "seed": seed,
                        "method": method,
                        "configuration": cfg,
                        "metric": metric,
                        "value": value,
                    }
                )
    return pd.DataFrame(rows)


def _two_configuration_frame() -> pd.DataFrame:
    """Two configurations, two Methods each (A, B), 12 paired seeds."""
    return _long_df(
        {
            "C1": {"A": _A, "B": [a + d for a, d in zip(_A, _OFFSETS_C1)]},
            "C2": {"A": _A, "B": [a + d for a, d in zip(_A, _OFFSETS_C2)]},
        },
        metric=_METRIC,
    )


@pytest.mark.criteria("15.4")
def test_family_holm_spans_configurations_and_differs_from_per_configuration():
    """Holm over both configurations' pairs is not the per-configuration Holm.

    Each configuration has one tested pair (k = 2), so a per-configuration Holm
    leaves each p unchanged. Holm over the two pooled p-values adjusts them, and
    the smaller p-value is multiplied by 2 (capped at 1).
    """
    df = _two_configuration_frame()
    parts = [
        compare_unadjusted(df, cfg, _METRIC, ["A", "B"], _FAST_CFG)
        for cfg in ("C1", "C2")
    ]
    family_rows = holm_comparisons(parts)
    per_config_rows = [
        compare(df, cfg, _METRIC, ["A", "B"], _FAST_CFG) for cfg in ("C1", "C2")
    ]

    raw_p = [part.pairs[0].p_uncorrected for part in parts]
    assert all(part.pairs[0].status == "tested" for part in parts)
    assert all(0.0 < p < 1.0 for p in raw_p)
    assert all(len(rows) == 1 for rows in family_rows)

    combined = [rows[0].p_holm for rows in family_rows]
    assert combined == pytest.approx(
        list(multipletests(raw_p, method="holm")[1]), abs=1e-12
    )

    # Holm of two p-values: the smaller one is min(1, 2 * p_min).
    lo = raw_p.index(min(raw_p))
    assert combined[lo] == pytest.approx(min(1.0, 2.0 * raw_p[lo]), abs=1e-12)

    # Per-configuration Holm of one pair equals the uncorrected p (Req 15.11).
    per_config = [rows[0].p_holm for rows in per_config_rows]
    assert per_config == pytest.approx(raw_p, abs=1e-12)

    # The combined family differs from the per-configuration adjustment.
    assert combined[lo] != pytest.approx(per_config[lo], abs=1e-9)


@pytest.mark.criteria("15.4")
def test_single_configuration_family_matches_compare_rows():
    """A family of one configuration gives exactly the rows ``compare`` returns."""
    df = _two_configuration_frame()
    unadjusted = compare_unadjusted(df, "C1", _METRIC, ["A", "B"], _FAST_CFG)

    via_family = holm_comparisons([unadjusted])[0]

    assert via_family == compare(df, "C1", _METRIC, ["A", "B"], _FAST_CFG)

@pytest.mark.criteria("15.4")
def test_runtime_total_s_is_compared_only_for_scalability_raw_csv():
    """A non-scalability raw CSV gets no runtime_total_s row; scalability does (F12)."""
    raw_df = pd.DataFrame({"formation_rate": [1.0, 0.5]})

    static_metrics = run_all._stats_metrics_for(raw_df, "E1_raw.csv")
    assert "runtime_total_s" not in static_metrics
    assert static_metrics == run_all._STATIC_STATS_METRICS

    scalability_metrics = run_all._stats_metrics_for(raw_df, "scalability_raw.csv")
    assert "runtime_total_s" in scalability_metrics
    assert set(scalability_metrics) == set(static_metrics) | {"runtime_total_s"}
