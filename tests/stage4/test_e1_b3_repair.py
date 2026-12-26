"""V3.A23: B3-repair in Experiment 1, and a zero-formation exact cell (D18, D31).

* The E1 config lists B3-repair at 100 seeds, and ``run_all`` lists E1 (Req 13.1, D31).
* A zero-formation exact cell keeps its rows, and its formation gap is undefined
  (Req 6.9, 6.11, 20.5, D18: "zero-formation cells are reported as gap undefined and
  are never dropped").

The zero-formation case is a hand case. The minimum roster of the only format is 3
(``formats = {"5v5" = [3, 5]}``), and each Game has 2 eligible Players, so no Game
can form for any Method, and the exact B5 result has Y_exact = 0. The E1 pilot output
(``evaluation/results_v3_pilot/e1_raw.csv``, config ``E1_small``) has the same
pattern on real data, but this test does not read it, so it does not depend on a
results file and runs in seconds.

The test runs the real ``runner.run_experiment`` on a temporary config tree. It
does not replace any runner function.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from engine import METHOD_IDS
from evaluation import run_all
from evaluation.runner import FailureLog, _merged_tables, _seed_list, load_config, run_experiment

ROOT = Path(__file__).resolve().parents[2]
E1_CONFIG = ROOT / "evaluation" / "configs" / "e1_baseline_comparison.toml"


@pytest.mark.criteria("13.1")
def test_e1_config_lists_b3_repair_beside_b3_at_100_seeds():
    """The E1 methods list has B3-repair next to B3, all ids are registered, and seeds = 100.

    The small instance (where B5 runs) also reports B3-repair beside B3 and B5 (D31).
    """
    ec = load_config(E1_CONFIG)
    methods = list(ec.raw["run"]["methods"])

    assert "B3-repair" in methods
    assert methods[methods.index("B3") + 1] == "B3-repair"
    assert set(methods) <= set(METHOD_IDS)
    assert len(_seed_list(_merged_tables(ec)["run"])) == 100

    small = list(ec.raw["small_instance"]["methods"])
    assert small[small.index("B3") + 1] == "B3-repair"
    assert "B5" in small


@pytest.mark.criteria("13.1")
def test_run_all_lists_e1_with_the_e1_config():
    """``run_all`` lists E1 as an item and maps it to the E1 config file."""
    assert "E1" in run_all.KNOWN_ITEMS
    assert run_all.EXPERIMENT_ITEMS["E1"] == E1_CONFIG.name


TINY_BASELINE = """
id = "baseline"
description = "Hand zero-formation fixture for V3.A23 (test only)."

[run]
seed0 = 0
n_seeds = 2
methods = ["B3-repair"]

[scenario]
name = "zero_formation_hand"
n_players = 2
n_games = 1
bbox = [37.70, -122.52, 37.83, -122.36]
location = "clustered"
n_clusters = 2
cluster_sd_mi = 1.0
mixed_uniform_frac = 0.3
n_fields = 2
kickoff_slots = [
    ["weekday_evening", 1.0],
    ["weekend_evening", 1.0],
]
durations_min = [60, 90]
availability = "medium"
horizon_days = 7
epoch_utc = "2025-06-02T07:00:00Z"

[scenario.format_mix]
"5v5" = 1.0

[scenario.formats]
"5v5" = [3, 5]

[config]
radius_mi = 50.0
tau = 0.1
alpha = 0.5
beta = 0.0
gamma = 0.0
cpsat_max_time_s = 10.0
cpsat_max_deterministic_time = 5.0
cpsat_num_workers = 1
cpsat_interleave_search = false
cost_scale = 10000
encoding = "two-stage"
"""

TINY_E1 = """
id = "E1"
base = "baseline"

[run]
methods = ["B3-repair"]

[small_instance]
methods = ["B3-repair", "B5"]
[small_instance.scenario]
name = "E1_small"
n_players = 2
n_games = 1
"""


@pytest.mark.criteria("6.9", "20.5")
def test_zero_formation_exact_cell_is_kept_with_gap_undefined(tmp_path):
    """Zero-formation exact cell: B3-repair rows kept, formation gap undefined (Req 6.9, 20.5)."""
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "baseline.toml").write_text(TINY_BASELINE, encoding="utf-8")
    (configs / "e1_baseline_comparison.toml").write_text(TINY_E1, encoding="utf-8")
    results = tmp_path / "results"
    failures = FailureLog()

    run_experiment(
        configs / "e1_baseline_comparison.toml",
        results,
        failures=failures,
        per_run_timeout_s=120.0,
    )

    raw = pd.read_csv(results / "e1_raw.csv")
    small = raw[raw["config_id"] == "E1_small"]

    # The exact reference is a real, exact, zero-formation B5 result. Without this,
    # the gap would be undefined only because no exact result exists.
    b5 = small[small["method"] == "B5"]
    assert len(b5) == 2
    assert set(b5["exact_label"]) == {"exact"}
    assert (b5["formed_count"] == 0).all()

    # The B3-repair cell is kept: one row per seed, and the gap is undefined.
    repair = small[small["method"] == "B3-repair"]
    assert len(repair) == 2
    assert (repair["formed_count"] == 0).all()
    assert repair["formation_gap"].isna().all()
    assert repair["formation_gap_undefined"].astype(bool).all()
    assert failures.row_count == 0
