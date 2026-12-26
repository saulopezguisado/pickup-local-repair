"""V3.13 blank-statistic labels: a blank statistic cell always carries a reason.

Each case builds one comparison through the public ``evaluation.stats.compare``
path, writes the rows to CSV text, and reads the raw cells back. A blank cell is
therefore an empty field, not a NaN. The labels checked are "no_difference"
(Req 15.8), "all_tied" (V3.A29), "undefined_seeds" (Req 15.10), and
"k2_family_of_one" (Req 15.11), plus "" for a normal computed row.

These tests use in-memory synthetic samples only: no files, no network, no skips,
no mocks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation.stats import CSV_COLUMNS, StatsConfig, compare, rows_to_dataframe

_CFG = StatsConfig(n_resamples=999, rng_seed=1, n_permutations=999, perm_seed=1)
_N_SEEDS = 12


def _frame(values: dict[str, np.ndarray]) -> pd.DataFrame:
    """Long-format raw rows: one row per (seed, Method) for configuration C1, metric m."""
    rows = [
        {"seed": seed, "method": method, "configuration": "C1", "metric": "m", "value": float(v)}
        for method, arr in values.items()
        for seed, v in enumerate(arr)
    ]
    return pd.DataFrame(rows)


def _cells(rows) -> list[dict[str, str]]:
    """Raw CSV cell text per row, as written by rows_to_dataframe(...).to_csv()."""
    text = rows_to_dataframe(rows).to_csv(index=False)
    header, *body = text.splitlines()
    names = header.split(",")
    assert names == list(CSV_COLUMNS)
    return [dict(zip(names, line.split(","))) for line in body]


def _select(cells: list[dict[str, str]], test: str, pair: str = "all") -> list[dict[str, str]]:
    return [c for c in cells if c["test"] == test and c["method_pair"] == pair]


def test_statistic_label_is_the_last_csv_column() -> None:
    """The label column is appended at the end, after the median interval columns."""
    assert CSV_COLUMNS[-3:] == ("median_ci_low", "median_ci_high", "statistic_label")


@pytest.mark.criteria("15.4", "15.7")
def test_normal_computed_rows_have_empty_label() -> None:
    """Three Methods, no undefined seeds, not tied: every row is computed, label ""."""
    rng = np.random.default_rng(11)
    df = _frame({m: rng.normal(size=_N_SEEDS) + 0.3 * i for i, m in enumerate("ABC")})
    cells = _cells(compare(df, "C1", "m", ["A", "B", "C"], _CFG))

    assert {c["statistic_label"] for c in cells} == {""}
    assert all(c["status"] == "tested" for c in cells)


@pytest.mark.criteria("15.8")
def test_no_difference_pair_is_labelled_with_blank_statistics() -> None:
    """A == B on every seed: the pair gets no_difference and blank test cells.

    The Wilcoxon test and the median interval are not run, so their cells are blank.
    r = 0 and the CI [0, 0] are defined by Req 15.8, so those cells hold 0.
    """
    rng = np.random.default_rng(12)
    a = rng.normal(size=_N_SEEDS)
    df = _frame({"A": a, "B": a.copy(), "C": a + rng.normal(size=_N_SEEDS)})
    cells = _cells(compare(df, "C1", "m", ["A", "B", "C"], _CFG))

    ab = _select(cells, "wilcoxon", "A vs B")[0]
    assert ab["status"] == "no difference"
    assert ab["statistic_label"] == "no_difference"
    for col in ("statistic", "p_uncorrected", "p_holm", "median_ci_low", "median_ci_high"):
        assert ab[col] == "", col
    assert (float(ab["effect_size"]), float(ab["ci_low"]), float(ab["ci_high"])) == (0.0, 0.0, 0.0)

    # The tested pairs and the Friedman row are normal computed rows.
    assert _select(cells, "wilcoxon", "A vs C")[0]["statistic_label"] == ""
    assert _select(cells, "friedman")[0]["statistic_label"] == ""


@pytest.mark.criteria("15.12", "15.13")
def test_all_tied_friedman_row_has_label_and_unit_p() -> None:
    """Every seed tied across Methods: the Friedman row is all_tied with p = 1.0.

    V3.A29 sets the statistic to 0.0 and p to 1.0, so neither cell is blank. Each
    pair is tied as well, so each pairwise row is no_difference.
    """
    rng = np.random.default_rng(13)
    base = rng.normal(size=_N_SEEDS)
    df = _frame({m: base for m in "ABC"})
    cells = _cells(compare(df, "C1", "m", ["A", "B", "C"], _CFG))

    fri = _select(cells, "friedman")[0]
    assert fri["statistic_label"] == "all_tied"
    assert (float(fri["statistic"]), float(fri["p_uncorrected"])) == (0.0, 1.0)
    for pair in ("A vs B", "A vs C", "B vs C"):
        assert _select(cells, "wilcoxon", pair)[0]["statistic_label"] == "no_difference"


@pytest.mark.criteria("15.10")
def test_dropped_seeds_are_labelled_undefined_seeds() -> None:
    """Two seeds undefined for Method C are dropped; 10 seeds remain, so rows are computed."""
    rng = np.random.default_rng(14)
    c = rng.normal(size=_N_SEEDS)
    c[[0, 1]] = np.nan
    df = _frame({"A": rng.normal(size=_N_SEEDS), "B": rng.normal(size=_N_SEEDS), "C": c})
    cells = _cells(compare(df, "C1", "m", ["A", "B", "C"], _CFG))

    fri = _select(cells, "friedman")[0]
    assert fri["statistic_label"] == "undefined_seeds"
    assert (fri["n"], fri["seeds_excluded"]) == ("10", "2")
    assert fri["statistic"] != "" and fri["p_uncorrected"] != ""
    for pair in ("A vs B", "A vs C", "B vs C"):
        row = _select(cells, "wilcoxon", pair)[0]
        assert row["statistic_label"] == "undefined_seeds"
        assert row["status"] == "tested"


@pytest.mark.criteria("15.10")
def test_insufficient_comparison_is_labelled_and_blank() -> None:
    """Three seeds undefined leaves 9 seeds, below the 10-seed minimum: all stats blank."""
    rng = np.random.default_rng(15)
    c = rng.normal(size=_N_SEEDS)
    c[[0, 1, 2]] = np.nan
    df = _frame({"A": rng.normal(size=_N_SEEDS), "B": rng.normal(size=_N_SEEDS), "C": c})
    cells = _cells(compare(df, "C1", "m", ["A", "B", "C"], _CFG))

    assert len(cells) == 1
    row = cells[0]
    assert row["status"] == "insufficient data"
    assert row["statistic_label"] == "undefined_seeds"
    for col in (
        "statistic",
        "p_uncorrected",
        "p_holm",
        "effect_size",
        "ci_low",
        "ci_high",
        "mean_diff",
        "median_diff",
    ):
        assert row[col] == "", col


@pytest.mark.criteria("15.11")
def test_k2_pair_is_family_of_one_with_holm_equal_to_uncorrected() -> None:
    """k = 2: one pair, a Holm family of one, so p_holm equals p_uncorrected."""
    rng = np.random.default_rng(16)
    df = _frame({"A": rng.normal(size=_N_SEEDS), "B": rng.normal(size=_N_SEEDS) + 0.5})
    rows = compare(df, "C1", "m", ["A", "B"], _CFG)

    pair = [r for r in rows if r.test == "wilcoxon"]
    assert len(pair) == 1
    assert pair[0].statistic_label == "k2_family_of_one"
    assert pair[0].p_holm == pair[0].p_uncorrected
    assert _cells(rows)[0]["statistic_label"] == "k2_family_of_one"
