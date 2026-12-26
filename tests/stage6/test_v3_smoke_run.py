"""V3.A30: the smoke runner refuses bad output folders and unknown methods, and runs a small config.

Requirements 16.2, 20.8, 20.12. The runner's ``smoke_root`` and ``temp_parent``
seams point at ``tmp_path``, so no test writes into the real ``evaluation/smoke/``
or ``/tmp``. The source config is read by the runner and must not change.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from evaluation import smoke_run
from evaluation.runner import FAILURE_COLUMNS, RAW_COLUMNS

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BASELINE = _REPO_ROOT / "evaluation" / "configs" / "baseline.toml"


def _small_config(config_dir: Path) -> Path:
    """Write a 12-player, 3-game static config that inherits the baseline by absolute path."""
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / "smoke_small.toml"
    base = json.dumps(str(_BASELINE.with_suffix("")))
    path.write_text(
        'id = "SMOKE_SMALL"\n'
        f"base = {base}\n"
        "simulate = false\n"
        "[run]\n"
        'methods = ["B1", "B2"]\n'
        "n_seeds = 30\n"
        "[scenario]\n"
        "n_players = 12\n"
        "n_games = 3\n",
        encoding="utf-8",
    )
    return path


def _snapshot(root: Path) -> set[Path]:
    return set(root.rglob("*"))


@pytest.mark.criteria("16.2", "20.12")
@pytest.mark.parametrize("where", ["outside", "escape", "smoke_root_itself"])
def test_refuses_output_folder_outside_smoke_and_writes_nothing(tmp_path, capsys, where):
    """Only a folder strictly under the smoke root is accepted; anything else is refused."""
    smoke_root = tmp_path / "evaluation" / "smoke"
    smoke_root.mkdir(parents=True)
    out = {
        "outside": tmp_path / "elsewhere" / "out",
        "escape": smoke_root / ".." / "results_x",
        "smoke_root_itself": smoke_root,
    }[where]
    config = _small_config(tmp_path / "configs")
    before = _snapshot(tmp_path)

    code = smoke_run.main(
        [str(config), "--out", str(out), "--seeds", "1"],
        smoke_root=smoke_root,
        temp_parent=tmp_path,
    )

    assert code == smoke_run.EXIT_REFUSED
    assert "Nothing was written" in capsys.readouterr().err
    assert _snapshot(tmp_path) == before


@pytest.mark.criteria("16.2")
def test_rejects_unknown_method_id_and_writes_nothing(tmp_path, capsys):
    """An unknown method id is refused up front, before any run or write."""
    smoke_root = tmp_path / "evaluation" / "smoke"
    smoke_root.mkdir(parents=True)
    config = _small_config(tmp_path / "configs")
    before = _snapshot(tmp_path)

    code = smoke_run.main(
        [str(config), "--out", str(smoke_root / "bad"), "--seeds", "1", "--methods", "B1", "B9999"],
        smoke_root=smoke_root,
        temp_parent=tmp_path,
    )

    assert code == smoke_run.EXIT_REFUSED
    assert "B9999" in capsys.readouterr().err
    assert _snapshot(tmp_path) == before


@pytest.mark.criteria("16.2", "20.8")
def test_one_seed_run_writes_raw_csv_with_expected_rows(tmp_path):
    """A 1-seed run of a 2-method config writes 2 raw rows, a header-only failures.csv,
    and leaves the source config byte-identical."""
    smoke_root = tmp_path / "evaluation" / "smoke"
    smoke_root.mkdir(parents=True)
    config = _small_config(tmp_path / "configs")
    source_bytes = config.read_bytes()
    out = smoke_root / "one_seed"

    code = smoke_run.main(
        [str(config), "--out", str(out), "--seeds", "1"],
        smoke_root=smoke_root,
        temp_parent=tmp_path,
    )

    assert code == smoke_run.EXIT_OK
    with (out / "smoke_small_raw.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2  # 2 methods x 1 seed x 1 config point
    assert {r["method"] for r in rows} == {"B1", "B2"}
    assert {r["seed"] for r in rows} == {"1000"}  # seed0 inherited from baseline
    with (out / "failures.csv").open(newline="", encoding="utf-8") as fh:
        assert list(csv.reader(fh)) == [list(FAILURE_COLUMNS)]
    assert config.read_bytes() == source_bytes


@pytest.mark.criteria("16.2", "20.8")
def test_manifest_cites_source_config_with_hash_and_records_smoke_overrides(tmp_path):
    """The manifest cites the repo config and its SHA-256, records the smoke overrides
    in ``smoke_overrides``, keeps the repo values in ``config``, and the temp copy is deleted."""
    smoke_root = tmp_path / "evaluation" / "smoke"
    smoke_root.mkdir(parents=True)
    config = _small_config(tmp_path / "configs")
    out = smoke_root / "manifest_check"

    code = smoke_run.main(
        [str(config), "--out", str(out), "--seeds", "1"],
        smoke_root=smoke_root,
        temp_parent=tmp_path,
    )

    assert code == smoke_run.EXIT_OK
    manifest = json.loads((out / "smoke_small_raw.manifest.json").read_text(encoding="utf-8"))
    assert manifest["sources"][0] == {
        "path": str(config.resolve()),  # outside the repo here, so absolute
        "sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
    }
    assert "pitchup_smoke_" not in json.dumps(manifest["sources"])
    assert manifest["smoke_overrides"] == {
        "n_seeds": 1,
        "methods": ["B1", "B2"],
        "base": str(_BASELINE.with_suffix("")),
    }
    assert manifest["config"]["run"]["n_seeds"] == 30  # repo value, not the override
    failures = json.loads((out / "failures.manifest.json").read_text(encoding="utf-8"))
    assert failures["sources"][0]["sha256"] == manifest["sources"][0]["sha256"]
    assert failures["smoke_overrides"] == manifest["smoke_overrides"]
    assert list(tmp_path.glob("pitchup_smoke_*")) == []  # temp copy removed after the run


@pytest.mark.criteria("16.2")
def test_repo_config_source_path_is_repo_relative():
    """A config inside the repo is cited by its repo-relative POSIX path."""
    cfg = _REPO_ROOT / "evaluation" / "configs" / "e3c_correlated.toml"
    assert smoke_run._path_text(cfg) == "evaluation/configs/e3c_correlated.toml"


def _scalability_config(config_dir: Path) -> Path:
    """Write a scalability config that inherits the baseline by absolute path.

    The source grid and budget are full-size values. The tests shrink them with
    the smoke runner's scalability flags, so the override path is exercised too.
    """
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / "smoke_scale.toml"
    base = json.dumps(str(_BASELINE.with_suffix("")))
    path.write_text(
        'id = "SMOKE_SCALE"\n'
        f"base = {base}\n"
        "[run]\n"
        'methods = ["B1", "B2"]\n'
        "n_seeds = 30\n"
        "[grid]\n"
        "players = [50, 100]\n"
        "games = [5]\n"
        "[limits]\n"
        "per_run_time_limit_s = 120.0\n"
        "total_budget_s = 14400.0\n"
        "[extension]\n"
        "start_players = 2000\n"
        "game_count = 100\n",
        encoding="utf-8",
    )
    return path


_SCALE_BUDGET_S = "15"


@pytest.fixture(scope="module")
def scalability_smoke(tmp_path_factory):
    """Run the scalability smoke once: one 12x3 base size, 2 methods x 3 seeds.

    The doubling extension is disabled in the copy, so only the base grid runs.
    The budget is long enough for the 6 base replications to finish, so the base
    size is complete and kept.
    """
    root = tmp_path_factory.mktemp("scalability_smoke")
    smoke_root = root / "evaluation" / "smoke"
    smoke_root.mkdir(parents=True)
    config = _scalability_config(root / "configs")
    out = smoke_root / "scale"

    code = smoke_run.main(
        [
            str(config), "--out", str(out), "--seeds", "3",
            "--grid-players", "12", "--grid-games", "3",
            "--total-budget-s", _SCALE_BUDGET_S,
        ],
        smoke_root=smoke_root,
        temp_parent=root,
    )
    return {"code": code, "out": out}


@pytest.mark.criteria("14.3", "16.2")
def test_scalability_config_runs_through_runner_and_writes_raw_csv(scalability_smoke):
    """A scalability config with overrides dispatches to run_scalability and writes
    its raw, agg and extension CSVs, an empty failures.csv, and the overrides in the manifest."""
    out = scalability_smoke["out"]
    assert scalability_smoke["code"] == smoke_run.EXIT_OK
    with (out / "scalability_raw.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == list(RAW_COLUMNS)
        rows = list(reader)
    assert len(rows) == 6  # 2 methods x 3 seeds, the one base size
    assert {r["method"] for r in rows} == {"B1", "B2"}
    assert (out / "scalability_agg.csv").is_file()
    assert (out / "scalability_extension.csv").is_file()
    with (out / "failures.csv").open(newline="", encoding="utf-8") as fh:
        assert list(csv.reader(fh)) == [list(FAILURE_COLUMNS)]
    manifest = json.loads((out / "scalability_raw.manifest.json").read_text(encoding="utf-8"))
    overrides = manifest["smoke_overrides"]
    assert overrides["n_seeds"] == 3
    assert overrides["methods"] == ["B1", "B2"]
    assert overrides["base"] == str(_BASELINE.with_suffix(""))
    assert overrides["grid"] == {"players": [12], "games": [3]}
    assert overrides["limits"] == {"total_budget_s": float(_SCALE_BUDGET_S)}
    assert overrides["scalability_bound"]["incomplete_base_sizes"] == []
    assert manifest["config"]["grid"]["players"] == [50, 100]  # repo value, not the override


@pytest.mark.criteria("14.4", "16.2")
def test_scalability_smoke_writes_no_player_count_above_base_grid(scalability_smoke):
    """No raw or agg row of a scalability smoke has a player count above the base grid.

    The doubling extension starts at 2000 players, and its rows must be dropped.
    The extension rows dropped are recorded in ``smoke_overrides``.
    """
    out = scalability_smoke["out"]
    with (out / "scalability_raw.csv").open(newline="", encoding="utf-8") as fh:
        players = {int(r["n_players"]) for r in csv.DictReader(fh)}
    assert players == {12}
    with (out / "scalability_agg.csv").open(newline="", encoding="utf-8") as fh:
        agg_ids = {r["config_id"] for r in csv.DictReader(fh)}
    assert agg_ids == {"SMOKE_SCALE_12x3"}  # config id comes from the fixture's id
    manifest = json.loads((out / "scalability_raw.manifest.json").read_text(encoding="utf-8"))
    assert manifest["smoke_overrides"]["extension"] == {"enabled": False}
    assert manifest["smoke_overrides"]["scalability_bound"]["extension_rows_dropped"] == 0


@pytest.mark.criteria("14.4", "16.2")
def test_scalability_base_size_cut_by_budget_is_removed_and_run_fails(tmp_path, capsys):
    """A base size cut short by the budget never reaches the raw CSV, and the run exits non-zero.

    A zero budget stops the base size after its first replication. That partial
    size is removed, so the raw CSV has no data rows and the exit code is EXIT_FAILED.
    """
    smoke_root = tmp_path / "evaluation" / "smoke"
    smoke_root.mkdir(parents=True)
    config = _scalability_config(tmp_path / "configs")
    out = smoke_root / "cut"

    code = smoke_run.main(
        [
            str(config), "--out", str(out), "--seeds", "3",
            "--grid-players", "12", "--grid-games", "3", "--total-budget-s", "0",
        ],
        smoke_root=smoke_root,
        temp_parent=tmp_path,
    )

    assert code == smoke_run.EXIT_FAILED
    assert "incomplete base size(s)" in capsys.readouterr().err
    with (out / "scalability_raw.csv").open(newline="", encoding="utf-8") as fh:
        assert list(csv.DictReader(fh)) == []
    manifest = json.loads((out / "scalability_raw.manifest.json").read_text(encoding="utf-8"))
    assert manifest["smoke_overrides"]["scalability_bound"]["incomplete_base_sizes"] == ["12x3"]


@pytest.mark.criteria("14.5")
def test_scalability_raw_csv_has_memory_and_candidate_edge_values(scalability_smoke):
    """The scalability raw CSV carries n_edges, graph_build_s, runtime_total_s and
    peak_rss_mb, each with a non-empty, physically sensible value."""
    out = scalability_smoke["out"]
    with (out / "scalability_raw.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    row = rows[0]
    for col in ("n_edges", "graph_build_s", "runtime_total_s", "peak_rss_mb"):
        assert row[col] != "", f"{col} is empty"
    assert int(row["n_edges"]) > 0
    assert float(row["graph_build_s"]) >= 0.0
    assert float(row["runtime_total_s"]) >= float(row["graph_build_s"])
    assert float(row["peak_rss_mb"]) > 0.0
