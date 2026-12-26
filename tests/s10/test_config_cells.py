"""S10 task 3: Cell configs and loader (R1.4, R3, R4.1, R4.2, R4.4, R4.5, R8.3)."""
from __future__ import annotations

import dataclasses
import json

import pytest

from evaluation.s10 import config as cfg
from evaluation.s10 import constants as C
from evaluation.s10.config import S10ConfigError, load_cells
from tests.s10.helpers.fixtures import all_cells, baseline_cell

#: Table 1: the only values each Cell may change, as (table, key) -> value.
EXPECTED_DIFF: dict[str, dict[tuple[str, str], object]] = {
    "S10_BASE": {},
    "S10_TAU075": {("config", "tau"): 0.75},
    "S10_TAU100": {("config", "tau"): 1.0},
    "S10_GAM050": {("config", "gamma"): 0.5},
    "S10_GAM100": {("config", "gamma"): 1.0},
    "S10_GAM200": {("config", "gamma"): 2.0},
    "S10_P010": {("sim", "cancel_prob"): 0.10},
    "S10_P020": {("sim", "cancel_prob"): 0.20},
    "S10_P040": {("sim", "cancel_prob"): 0.40},
    "S10_P050": {("sim", "cancel_prob"): 0.50},
    "S10_N250G5": {("scenario", "n_players"): 250, ("scenario", "n_games"): 5, ("scenario", "n_fields"): 4},
    "S10_N250G10": {("scenario", "n_players"): 250},
    "S10_N1000G10": {("scenario", "n_players"): 1000},
    "S10_N1000G20": {("scenario", "n_players"): 1000, ("scenario", "n_games"): 20, ("scenario", "n_fields"): 16},
    "S10_N2000G40": {("scenario", "n_players"): 2000, ("scenario", "n_games"): 40, ("scenario", "n_fields"): 32},
    "S10_PL_UNIFORM": {("top", "placement_mode"): "uniform_land"},
    "S10_PL_FIELD": {("top", "placement_mode"): "field_concentrated"},
    "S10_AR_PEAK": {("top", "arrival_mode"): "peak_hour"},
    "S10_AR_BURST": {("top", "arrival_mode"): "bursty"},
    "S10_CX_NEARKO": {("sim", "cancel_time_dist"): "near_kickoff"},
    "S10_CX_RHO050": {("sim", "correlation_rho"): 0.5},
}
FIELD_COUNTS = {
    "S10_N250G5": 4,
    "S10_N250G10": 8,
    "S10_N1000G10": 8,
    "S10_N1000G20": 16,
    "S10_N2000G40": 32,
}


def _flat(c: cfg.CellSpec) -> dict[tuple[str, str], object]:
    out: dict[tuple[str, str], object] = {}
    for section, table in (("scenario", c.scenario_table), ("config", c.config_table), ("sim", c.sim_table)):
        for k, v in table.items():
            if section == "scenario" and k == "name":
                continue
            out[(section, k)] = v
    out[("top", "placement_mode")] = c.placement_mode
    out[("top", "arrival_mode")] = c.arrival_mode
    return out


@pytest.mark.criteria("S10-R3.1", "S10-R3.5")
def test_21_cells_with_canonical_ids_in_order():
    cells = load_cells("pilot")
    assert tuple(c.config_id for c in cells) == C.CELL_IDS
    assert all(c.scenario.name == c.config_id for c in cells)


@pytest.mark.criteria("S10-R3.4", "S10-R3.6", "S10-R3.10")
def test_each_cell_differs_from_baseline_only_in_its_table_1_factor():
    base = _flat(baseline_cell())
    assert set(EXPECTED_DIFF) == set(C.CELL_IDS)
    for cid, c in all_cells().items():
        flat = _flat(c)
        assert flat.keys() == base.keys(), cid
        changed = {k: flat[k] for k in flat if flat[k] != base[k]}
        assert changed == EXPECTED_DIFF[cid], cid
        assert c.field_count == FIELD_COUNTS.get(cid, 8), cid
        assert c.sim_params.arrival_rate_per_min == 0.0063  # R3.10, every Cell


@pytest.mark.criteria("S10-R3.2", "S10-R3.3")
def test_baseline_values_inherited_and_hash_recorded():
    assert cfg.sha256_file(cfg.BASELINE_PATH) == cfg.BASELINE_SHA256
    b = baseline_cell()
    assert b.config_table["radius_mi"] == 10.0 and b.config_table["alpha"] == 0.5
    assert b.config_table["tau"] == 0.5 and b.config_table["gamma"] == 0.0
    assert b.scenario.n_players == 500 and b.scenario.n_games == 10 and b.scenario.region == "sf_city_land"
    sp = b.sim_params
    assert (sp.arrival_rate_per_min, sp.horizon_min, sp.cancel_prob) == (0.0063, 180.0, 0.30)
    assert (sp.cancel_time_dist, sp.correlation_rho) == ("uniform", 0.0)


@pytest.mark.criteria("S10-R3.2")
def test_s10_base_resolves_like_the_v4_p030_cell():
    from evaluation.s9.config import load_s9_config
    from evaluation.s9.runner import resolve_cells

    s9 = load_s9_config(C.REPO_ROOT / "evaluation/configs/s9/s9_recovery_final.toml")
    v4 = {c.config_id: c for c in resolve_cells(s9, run_type="recovery")}["S9R_FINAL_p030"]
    b = baseline_cell()
    # Cell name and Config.seed are the two documented differences (config id; first seed 1700 vs 1500).
    assert dataclasses.replace(b.scenario, name="x") == dataclasses.replace(v4.scenario, name="x")
    assert dataclasses.replace(b.config, seed=0) == dataclasses.replace(v4.config, seed=0)
    assert b.sim_params == v4.sim_params


@pytest.mark.criteria("S10-R4.1", "S10-R4.2", "S10-R4.4", "S10-R4.5")
def test_method_lists():
    for cid, c in all_cells().items():
        if cid in C.GAMMA_CELLS:
            assert c.methods == C.GAMMA_METHOD_SET
        else:
            assert c.methods == C.S10_METHOD_SET and len(c.methods) == 8
        assert C.METHOD_GLOBAL_CP not in c.methods
    gammas = {cid: all_cells()[cid].config.gamma for cid in C.GAMMA_CELLS}
    assert gammas == {"S10_GAM050": 0.5, "S10_GAM100": 1.0, "S10_GAM200": 2.0}
    assert all(c.config.gamma == 0.0 for cid, c in all_cells().items() if cid not in C.GAMMA_CELLS)


@pytest.mark.criteria("S10-R2.1", "S10-R3.2")
def test_seed_lists_and_config_seed_follow_run_type():
    for rt, first in (("smoke", 1300), ("pilot", 1300), ("diagnostic", 1300), ("repro", 1500)):
        for c in load_cells(rt):
            assert c.seeds == C.SEEDS_BY_RUN_TYPE[rt]
            assert c.config.seed == first
    assert [c.config_id for c in load_cells("diagnostic")] == [C.BASELINE_CELL]
    assert load_cells("diagnostic")[0].methods == (C.METHOD_GLOBAL_CP, C.METHOD_LR)
    (repro,) = load_cells("repro")
    assert repro.config_id == "S9R_FINAL_p030" and repro.methods == C.CORE_METHOD_SET


@pytest.mark.criteria("S10-R8.3", "S10-R2.2")
def test_timeouts_and_final_needs_v2(tmp_path):
    assert {c.timeout_s for c in load_cells("smoke", development_root=tmp_path)} == {300.0}
    assert load_cells("diagnostic", development_root=tmp_path)[0].timeout_s == 900.0
    (tmp_path / "cell_timeouts.json").write_text(json.dumps({"S10_N2000G40": 900}))
    got = {c.config_id: c.timeout_s for c in load_cells("pilot", development_root=tmp_path)}
    assert got["S10_N2000G40"] == 900.0 and got["S10_BASE"] == 300.0
    (tmp_path / "cell_timeouts.json").write_text(json.dumps({"S10_BASE": 100}))
    with pytest.raises(S10ConfigError):
        load_cells("pilot", development_root=tmp_path)
    (tmp_path / "cell_timeouts.json").write_text(json.dumps({"NOT_A_CELL": 900}))
    with pytest.raises(S10ConfigError):
        load_cells("pilot", development_root=tmp_path)
    with pytest.raises(S10ConfigError, match="V2"):
        load_cells("final")
    v2 = {
        "timeouts_by_cell": {"S10_N2000G40": 600},
        "extension_seeds_by_cell": {"S10_P050": list(range(1900, 1950)), "S10_P010": "none, threshold out of reach"},
    }
    final = {c.config_id: c for c in load_cells("final", v2=v2)}
    assert final["S10_BASE"].seeds == C.FINAL_SEEDS and final["S10_BASE"].config.seed == 1700
    assert final["S10_P050"].seeds == C.FINAL_SEEDS + tuple(range(1900, 1950))
    assert final["S10_P010"].seeds == C.FINAL_SEEDS
    assert final["S10_N2000G40"].timeout_s == 600.0 and final["S10_BASE"].timeout_s == 300.0
    bad = {**v2, "extension_seeds_by_cell": {"S10_P050": [1901, 1902]}}
    with pytest.raises(S10ConfigError):
        load_cells("final", v2=bad)


@pytest.mark.criteria("S10-R1.4", "S10-R3.7", "S10-R4.2", "S10-R4.5")
def test_refusals():
    b = baseline_cell()
    gamma = all_cells()["S10_GAM100"]
    for bad, rt in (
        (dataclasses.replace(b, field_count=98), "pilot"),
        (dataclasses.replace(b, methods=(*b.methods, "NotAMethod")), "pilot"),
        (dataclasses.replace(b, methods=(*b.methods, C.METHOD_GLOBAL_CP)), "pilot"),
        (dataclasses.replace(gamma, methods=C.S10_METHOD_SET), "pilot"),
        (dataclasses.replace(b, placement_mode="somewhere"), "pilot"),
        (dataclasses.replace(b, arrival_mode="sometimes"), "pilot"),
    ):
        with pytest.raises(S10ConfigError):
            cfg._validate_cell(bad, rt)
    cfg._validate_cell(dataclasses.replace(b, methods=(C.METHOD_GLOBAL_CP, C.METHOD_LR)), "diagnostic")
    cfg._validate_cell(b, "pilot")


@pytest.mark.criteria("S10-R3.5")
def test_resolved_table_hash_is_stable_and_distinct():
    a, b = load_cells("smoke"), load_cells("smoke")
    assert [c.resolved_table_sha256 for c in a] == [c.resolved_table_sha256 for c in b]
    assert len({c.resolved_table_sha256 for c in a}) == 21
