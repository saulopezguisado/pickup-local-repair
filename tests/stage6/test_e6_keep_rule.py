"""E6 keep rule at 100 seeds per size (Req 13.6, decision D18).

``runner._run_e6`` keeps a size only when at least ``ceil(min_exact_fraction *
n_seeds)`` of its seeds are exact. A size below that threshold is written to
``e6_dropped_sizes.csv`` with the threshold in ``min_required``. For the E6
config (``min_exact_fraction = 0.9``, 100 seeds) the threshold is 90, because
``math.ceil`` returns the smallest integer greater than or equal to its argument
(https://docs.python.org/3/library/math.html) and ``0.9 * 100`` evaluates to
exactly ``90.0`` in Python floats.

The drop test follows ``test_timeout_worker_reaped.py``: the worker body is
replaced by a sleep that always overruns a tiny per-run timeout, so every B5
Replication times out, no seed is exact, and the real ``_run_e6`` must drop the
size. Only the worker body is replaced. The keep decision, the dropped-sizes CSV,
and its Manifest are the real code.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import pandas as pd
import pytest

from evaluation import runner as runner_mod
from evaluation.manifest import manifest_path_for
from evaluation.runner import FailureLog, _merged_tables, _seed_list, load_config

ROOT = Path(__file__).resolve().parents[2]
E6_CONFIG = ROOT / "evaluation" / "configs" / "e6_exact_comparison.toml"

# D18 (Req 13.6): five sizes (300x30 added under D33, 2026-11-14), 100 seeds, keep a size only if at least 90 of 100 are exact.
EXPECTED_SIZES = [(50, 5), (100, 10), (200, 20), (250, 25), (300, 30)]
EXPECTED_SEEDS = 100
EXPECTED_MIN_REQUIRED = 90


def _sleep_forever(*_args, **_kwargs):  # pragma: no cover - runs in a worker
    """Stand-in worker body that always overruns the per-run timeout."""
    time.sleep(3600)


@pytest.mark.criteria("13.6")
def test_e6_config_lists_five_sizes_and_100_seeds():
    """The E6 config lists the five D18 sizes (including D33's 300x30), 100 seeds, and the 0.9 keep fraction."""
    ec = load_config(E6_CONFIG)

    sizes = [(int(s["n_players"]), int(s["n_games"])) for s in ec.raw["sizes"]]
    assert sizes == EXPECTED_SIZES
    assert len(_seed_list(_merged_tables(ec)["run"])) == EXPECTED_SEEDS
    assert ec.raw["min_exact_fraction"] == 0.9


@pytest.mark.criteria("13.6")
def test_e6_threshold_is_90_of_100_and_dropped_size_records_it(tmp_path, monkeypatch):
    """With 100 seeds the keep threshold is 90, and a dropped size records min_required 90.

    Every B5 Replication overruns the timeout, so ``n_exact`` is 0, which is below
    the threshold. The real ``_run_e6`` must then write ``e6_dropped_sizes.csv``
    with a Manifest and one row for the size.
    """
    monkeypatch.setattr(runner_mod, "_run_static_replication", _sleep_forever)

    ec = load_config(E6_CONFIG)
    # One size is enough to exercise the drop. Each seed costs one timed-out worker.
    one_size = dataclasses.replace(ec, raw={**ec.raw, "sizes": ec.raw["sizes"][:1]})
    failures = FailureLog()

    runner_mod._run_e6(one_size, tmp_path, failures, per_run_timeout_s=0.05)

    dropped_path = tmp_path / "e6_dropped_sizes.csv"
    assert dropped_path.is_file()
    assert manifest_path_for(dropped_path).is_file()

    dropped = pd.read_csv(dropped_path)
    assert len(dropped) == 1
    row = dropped.iloc[0]
    assert (int(row["n_players"]), int(row["n_games"])) == (50, 5)
    assert int(row["n_seeds"]) == EXPECTED_SEEDS
    assert int(row["n_exact"]) == 0
    assert int(row["min_required"]) == EXPECTED_MIN_REQUIRED

    # Every seed was attempted once and each attempt timed out (no exact seed).
    assert failures.row_count == EXPECTED_SEEDS
    assert {r["failure_type"] for r in failures._rows} == {"timeout"}
