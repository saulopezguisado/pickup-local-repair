"""V3.A20: the real-geography check configs (D28) resolve to the uniform box and seeds 1000 to 1029.

``realgeo_check.toml`` (E3 settings) and ``realgeo_check_e1.toml`` (E1 settings) both
set ``region = "bbox"``, ``seed0 = 1000`` and ``n_seeds = 30``. The generator must
accept ``"bbox"`` and build an instance from the resolved scenario.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from evaluation import generator as gen
from evaluation.runner import _merged_tables, _scenario_from, load_config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS = _REPO_ROOT / "evaluation" / "configs"
CHECK_CONFIGS = ["realgeo_check.toml", "realgeo_check_e1.toml"]


@pytest.mark.parametrize("name", CHECK_CONFIGS)
def test_check_config_resolves_bbox_and_seed_range(name: str) -> None:
    tables = _merged_tables(load_config(_CONFIGS / name))
    assert tables["scenario"]["region"] == "bbox"
    assert tables["run"]["seed0"] == 1000
    assert tables["run"]["n_seeds"] == 30


@pytest.mark.parametrize("name", CHECK_CONFIGS)
def test_generator_accepts_bbox_from_check_config(name: str) -> None:
    params = _scenario_from(_merged_tables(load_config(_CONFIGS / name))["scenario"])
    assert params.region == "bbox"
    inst = gen.generate(1000, params)
    assert len(inst.players) == params.n_players
