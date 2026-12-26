"""V3.A12: every manifest carries ``protocol_version``, ``solver``, and ``sources``.

Each test writes only under pytest's ``tmp_path``. Nothing is written under
``evaluation/results``, ``evaluation/smoke``, or the pilot folders.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from engine import Config
from evaluation import manifest as mf
from evaluation import runner as rn

REALGEO_NAMES = set(mf.REALGEO_FILES)
EXPECTED_PROTOCOL_VERSION = "2026-11-19"


def _result(tmp_path: Path) -> Path:
    result = tmp_path / "e1_raw.csv"
    result.write_text("a,b\n1,2\n", encoding="utf-8")
    return result


def _config_file(tmp_path: Path) -> Path:
    cfg = tmp_path / "e1.toml"
    cfg.write_text('id = "E1"\n', encoding="utf-8")
    return cfg


def _run_config(methods: tuple[str, ...], config: Config) -> rn.RunConfig:
    return rn.RunConfig(
        experiment="E1",
        config_id="E1_test",
        scenario=None,
        config=config,
        methods=methods,
        seeds=(1000,),
        simulate=False,
        sim_params=None,
        exact_method=None,
        weighted_variant=False,
    )


def test_protocol_version_is_latest_change_log_date():
    assert mf.protocol_version() == EXPECTED_PROTOCOL_VERSION


def test_parse_takes_latest_change_log_date_not_last_line():
    text = (
        "- 2026-12-01 (dated bullet before the log, ignored)\n"
        "## 5. Change log\n\n"
        "- 2026-11-12 (V3.A22): later entry\n"
        "- 2026-11-10: earlier entry\n"
        "- 2026-11-11 (D2 note): middle entry\n"
    )
    assert mf.parse_protocol_version(text) == "2026-11-12"


def test_parse_rejects_text_without_change_log_heading():
    with pytest.raises(ValueError):
        mf.parse_protocol_version("## 4. Decisions\n- 2026-11-12: not a log\n")


def test_manifest_carries_protocol_version_solver_and_sources(tmp_path):
    cfg = _config_file(tmp_path)
    manifest = mf.build_manifest(
        _result(tmp_path), seeds=[1000, 1001], sources=[cfg], region="bbox"
    )

    assert manifest["protocol_version"] == EXPECTED_PROTOCOL_VERSION
    assert "solver" in manifest and manifest["solver"] is None
    assert manifest["sources"] == [{"path": str(cfg)}]


def test_written_manifest_file_has_the_three_keys(tmp_path):
    out = mf.write_manifest(_result(tmp_path), seeds=[1000], region="sf_city_land")
    data = json.loads(out.read_text(encoding="utf-8"))

    assert data["protocol_version"] == EXPECTED_PROTOCOL_VERSION
    assert "solver" in data and data["solver"] is None
    assert isinstance(data["sources"], list) and data["sources"]


def test_solver_block_comes_from_config_for_runs_that_call_b5(tmp_path):
    cfg = Config(
        radius_mi=10.0,
        tau=0.5,
        alpha=0.5,
        beta=0.0,
        gamma=0.0,
        seed=1000,
        cpsat_max_time_s=45.0,
        cpsat_max_deterministic_time=20.0,
        cpsat_num_workers=4,
    )
    b5_block = {
        "cpsat_max_time_s": 45.0,
        "cpsat_max_deterministic_time": 20.0,
        "cpsat_num_workers": 4,
    }

    assert rn._solver_block([_run_config(("B1", "Proposed"), cfg)]) is None
    assert rn._solver_block([_run_config(("B5", "Proposed"), cfg)]) == b5_block

    manifest = mf.build_manifest(
        _result(tmp_path), solver=rn._solver_block([_run_config(("B5",), cfg)])
    )
    assert manifest["solver"] == b5_block


def test_sf_city_land_sources_list_realgeo_files_with_licence_and_date(tmp_path):
    manifest = mf.build_manifest(_result(tmp_path), region="sf_city_land")
    by_name = {Path(entry["path"]).name: entry for entry in manifest["sources"]}

    assert REALGEO_NAMES <= set(by_name)
    for name in REALGEO_NAMES:
        entry = by_name[name]
        assert entry["licence"]
        datetime.fromisoformat(entry["date_utc"])
        assert entry["date_kind"] in {"retrieved", "generated"}

    block_groups = by_name["sf_block_groups.csv"]
    sidecar = json.loads(
        (mf.REALGEO_DIR / "sf_block_groups.manifest.json").read_text(encoding="utf-8")
    )
    assert block_groups["date_utc"] == sidecar["retrieved_utc"]
    assert block_groups["date_kind"] == "retrieved"
    assert sidecar["licence_acs"] in block_groups["licence"]
    assert by_name["sf_coastline.csv"]["date_kind"] == "generated"


def test_bbox_region_adds_no_realgeo_sources(tmp_path):
    manifest = mf.build_manifest(_result(tmp_path), region="bbox")
    names = {Path(entry["path"]).name for entry in manifest["sources"]}

    assert not (names & REALGEO_NAMES)
