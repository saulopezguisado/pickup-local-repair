"""Amendment builder: V1 is built from code, validated, immutable (R16.1, R12.4, R21.1, R6.19, R3.1, R3.6)."""

from __future__ import annotations

import json

import pytest

from evaluation.s10 import amendment_builder as ab
from evaluation.s10 import constants as C
from evaluation.s10.guards import amendments as am


@pytest.mark.criteria("S10-R16.1")
def test_built_v1_passes_the_task2_validator_and_carries_every_required_key():
    data = ab.build_v1()
    am.validate_v1_data(data)
    assert all(k in data for k in am.V1_REQUIRED_KEYS)
    assert data["status"] == "approved"
    assert data["approved_by"] == "Saul, delegated to the CTO agent by written delegation of 2026-12-10"
    assert set(data["parent_amendment_sha256"].values()) == set(am.S9_PARENT_SHA256.values())


@pytest.mark.criteria("S10-R3.1")
def test_v1_lists_21_cells_with_methods_and_field_counts():
    data = ab.build_v1()
    assert [c["config_id"] for c in data["cells"]] == list(C.CELL_IDS)
    assert {c["config_id"]: c["field_count"] for c in data["cells"]}["S10_N2000G40"] == 32
    assert len(data["methods_by_cell"]["S10_BASE"]) == 8
    for cell in C.GAMMA_CELLS:
        assert data["methods_by_cell"][cell] == [C.METHOD_LR, C.METHOD_SG]


@pytest.mark.criteria("S10-R12.4")
def test_v1_records_threshold_and_extension_rule_and_d1_date():
    data = ab.build_v1()
    rt = data["reliability_threshold"]
    assert rt["defined_seeds_required"] == 168 and rt["final_seeds"] == 200
    assert rt["extension_rule"]["margin_z"] == 1.28 and rt["extension_rule"]["max_n"] == 600
    assert data["d1_approval"]["date"] == "2026-12-09"


@pytest.mark.criteria("S10-R6.19")
def test_v1_records_arrival_and_placement_parameters():
    data = ab.build_v1()
    assert data["arrivals"]["peak_window_min"] == 120
    assert data["arrivals"]["burst_mean"] == 5
    assert data["arrivals"]["burst_spread_min"] == 10
    assert data["placement"]["field_sd_mi"] == 0.5
    assert data["placement"]["rejection_rounds"] == 1000


@pytest.mark.criteria("S10-R16.3")
def test_write_v1_refuses_to_overwrite(tmp_path):
    target = tmp_path / "amendment_s10_v1.json"
    path, digest = ab.write_v1(target)
    assert am.sha256_path(path) == digest
    before = target.read_bytes()
    with pytest.raises(FileExistsError):
        ab.write_v1(target)
    assert target.read_bytes() == before
    assert json.loads(before)["version"] == "v1"


@pytest.mark.criteria("S10-R16.1")
def test_build_is_deterministic():
    assert ab.build_v1() == ab.build_v1()


# ---------------------------------------------------------------- V2 (task 16)
import pandas as pd
from hypothesis import given, settings, strategies as st


def _frames(q_by_cell):
    from evaluation.s10.analysis import extension

    shares, sizes = [], []
    for cell in C.CELL_IDS:
        q = q_by_cell[cell]
        shares.append(
            {"config_id": cell, "method": "B1", "n_pilot_planned": 30, "n_pilot_raw": 30,
             "n_lost_game_seeds": round(q * 30), "share_with_lost_game": q,
             "projected_defined_seeds_of_200": q * 200, "projection_label": "estimate",
             "evidence_label": "development"}
        )
        plan = extension.extension_plan(q)
        sizes.append(
            {"config_id": cell, "q": q, "q_method": "B1", "n_final_run_seeds": plan.n_total,
             "extension_seeds": "x", "n_extension_seeds": len(plan.extension_seeds),
             "reachable": plan.reachable, "reason": plan.reason, "label": "l", "evidence_label": "development"}
        )
    return pd.DataFrame(shares), pd.DataFrame(sizes)


@pytest.mark.criteria("S10-R12.13")
def test_v2_extension_fields_are_lists_and_pass_the_seed_count_validator():
    qs = {c: 0.95 for c in C.CELL_IDS}
    qs[C.CELL_IDS[1]] = 0.7333333333333333  # N = 250
    qs[C.CELL_IDS[2]] = 0.4  # N = 500
    qs[C.CELL_IDS[6]] = 0.2333333333333333  # out of reach
    shares, sizes = _frames(qs)
    fields = ab.extension_fields_for_v2(shares, sizes)
    ext = fields["extension_seeds_by_cell"]
    assert all(isinstance(v, list) for v in ext.values()) and set(ext) == set(C.CELL_IDS)
    assert ext[C.CELL_IDS[1]] == list(range(1900, 1950))
    assert ext[C.CELL_IDS[2]] == list(range(1900, 2200))
    assert ext[C.CELL_IDS[6]] == [] and "out of reach" in fields["extension_note_by_cell"][C.CELL_IDS[6]]
    counts = am._validate_v2_final_seed_counts(fields)
    assert counts[C.CELL_IDS[1]] == 250 and counts[C.CELL_IDS[0]] == 200


@pytest.mark.criteria("S10-R12.12")
def test_v2_refuses_a_pilot_file_whose_n_disagrees_with_the_rule():
    shares, sizes = _frames({c: 0.95 for c in C.CELL_IDS})
    sizes.loc[0, "n_final_run_seeds"] = 300
    with pytest.raises(ValueError):
        ab.extension_fields_for_v2(shares, sizes)


@pytest.mark.criteria("S10-R12.12")
@settings(max_examples=100, deadline=None, derandomize=True)
@given(st.floats(min_value=0.0, max_value=1.0, allow_nan=False))
def test_v2_extension_fields_validate_for_any_q(q):
    # Feature: s10-robustness-v5, Property 18: V2 Extension_Seeds are lists matching N
    shares, sizes = _frames({c: q for c in C.CELL_IDS})
    fields = ab.extension_fields_for_v2(shares, sizes)
    am._validate_v2_final_seed_counts(fields)
