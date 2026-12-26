"""V3.A27: the paper tables (Requirement 20.5) are checked against their configs and raw CSVs.

The synthetic tests write small configs and raw CSVs under ``tmp_path``. The one real-folder test
(``test_every_v312_experiment_appears_in_t1_on_real_results``) only reads
``evaluation/results/`` and ``evaluation/configs/``. No test writes to ``evaluation/results/``.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pandas as pd
import pytest

from evaluation import paper_tables as pt

REAL_RESULTS = pt.RESULTS_DIR
REAL_CONFIGS = pt.CONFIGS_DIR


def _real_results(tmp_path: Path) -> Path:
    """The real results folder, readable from any project location.

    The Manifests in ``evaluation/results/`` record each config file by the absolute path it had
    when the run was made. When the project has moved (for example a copy on another machine),
    those paths no longer point into this project's configs folder. In that case the results are
    copied to ``tmp_path`` and each recorded config path is pointed at the file of the same name
    in ``evaluation/configs/``; the CSV files are copied unchanged. Nothing is written to
    ``evaluation/results/``.
    """
    configs = Path(REAL_CONFIGS).resolve()

    def cited(manifest: dict) -> list[Path]:
        return [Path(e["path"]) for e in manifest.get("sources", [])
                if isinstance(e, dict) and str(e.get("path", "")).endswith(".toml")]

    manifests = sorted(Path(REAL_RESULTS).glob("*.manifest.json"))
    moved = any(
        path.is_absolute() and path.parent != configs
        for m in manifests
        for path in cited(json.loads(m.read_text(encoding="utf-8")))
    )
    if not moved:
        return REAL_RESULTS
    target = tmp_path / "results"
    shutil.copytree(REAL_RESULTS, target)
    for m in sorted(target.glob("*.manifest.json")):
        data = json.loads(m.read_text(encoding="utf-8"))
        for entry in data.get("sources", []):
            path = Path(str(entry.get("path", "")))
            if isinstance(entry, dict) and path.suffix == ".toml" and path.is_absolute() \
                    and path.parent != configs and path.parent.name == "configs":
                entry["path"] = str(configs / path.name)
        m.write_text(json.dumps(data), encoding="utf-8")
    return target

# The V3.12 experiment list (tasks.md V3.12 and V3.A27). Each name maps to the config id that
# labels its rows in T1. "TAU" is the tau config (id "tau"). "reduction_3dm" is the 3DM check,
# whose config id is "reduction" and whose raw file is reduction_3dm.csv.
V312_EXPERIMENTS = {
    "E1": "E1", "E2": "E2", "E3": "E3", "E3K": "E3K", "E3L": "E3L", "E3C": "E3C",
    "TAU": "tau", "E4": "E4", "E5": "E5", "E6": "E6", "E7": "E7", "GAMMA": "gamma",
    "REALGEO": "realgeo_check", "REALGEO_E1": "realgeo_check_e1",
    "A": "A", "B": "B", "C": "C", "D": "D", "E": "E", "F": "F", "G": "G", "H": "H",
    "alpha": "alpha", "scalability": "scalability", "reduction_3dm": "reduction",
}


def _baseline_text(n_seeds: int | None = 30, n_players: int | None = 10) -> str:
    lines = ['id = "baseline"', "[run]", "seed0 = 1000"]
    if n_seeds is not None:
        lines.append(f"n_seeds = {n_seeds}")
    lines.append('methods = ["B1", "Proposed"]')
    lines.append("[scenario]")
    lines.append('name = "baseline"')
    if n_players is not None:
        lines.append(f"n_players = {n_players}")
    lines.append("n_games = 2")
    return "\n".join(lines) + "\n"


def _config_text(config_id: str, *, n_seeds: int | None, methods: list[str],
                 simulate: bool = False, cancel_prob: float | None = None) -> str:
    lines = [f'id = "{config_id}"', 'base = "baseline"']
    if simulate:
        lines.append("simulate = true")
    lines.append("[run]")
    if n_seeds is not None:
        lines.append(f"n_seeds = {n_seeds}")
    lines.append("methods = [" + ", ".join(f'"{m}"' for m in methods) + "]")
    if cancel_prob is not None:
        lines += ["[sim]", f"cancel_prob = {cancel_prob}"]
    return "\n".join(lines) + "\n"


RAW_COLUMNS = (
    "config_id", "method", "seed", "n_players", "n_games", "formed_count", "formation_gap",
    "formation_gap_undefined", "solver_status", "exact_label", "recovery_rate",
    "recovery_rate_undefined",
)


def _row(config_id: str, method: str, seed: int, **values) -> dict:
    """One raw row with every column the tables read; ``values`` overrides the defaults."""
    row = {
        "config_id": config_id, "method": method, "seed": seed, "n_players": 10,
        "n_games": 2, "formed_count": 0, "formation_gap": None,
        "formation_gap_undefined": True, "solver_status": None, "exact_label": None,
        "recovery_rate": None, "recovery_rate_undefined": True,
    }
    row.update(values)
    return row


def _write_raw(results_dir: Path, name: str, rows: list[dict], config_file: Path) -> Path:
    """Write ``<name>_raw.csv`` and the Manifest that cites its config, as the runner does."""
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{name}_raw.csv"
    pd.DataFrame(rows, columns=list(RAW_COLUMNS)).to_csv(csv_path, index=False)
    manifest = {
        "result_file": csv_path.name,
        "sources": [{"path": str(Path(config_file).resolve())}],
        "config": {},
    }
    (results_dir / f"{name}_raw.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return csv_path


def _dirs(tmp_path: Path) -> tuple[Path, Path]:
    configs, results = tmp_path / "configs", tmp_path / "results"
    configs.mkdir()
    results.mkdir()
    return configs, results


def test_every_t1_row_matches_its_config(tmp_path: Path) -> None:
    """Synthetic config with n_seeds = 3, n_players = 10, n_games = 2, and a raw table with
    3 seeds for each of two methods. Every T1 row must agree with the config."""
    configs, results = _dirs(tmp_path)
    (configs / "baseline.toml").write_text(_baseline_text(n_seeds=30, n_players=10))
    syn = configs / "syn.toml"
    syn.write_text(_config_text("SYN", n_seeds=3, methods=["B1", "Proposed"]))
    rows = [_row("SYN", m, s) for m in ("B1", "Proposed") for s in (1000, 1001, 1002)]
    _write_raw(results, "syn", rows, syn)

    t1 = pt.build_t1_sizes(results, configs)

    assert list(t1["config_id"].unique()) == ["SYN"]
    assert len(t1) == 2
    assert (t1["n_seeds_config"] == 3).all()
    assert (t1["n_seeds_raw"] == 3).all()
    assert (t1["method_rows"] == 3).all()
    assert (t1["n_paired_instances"] == 3).all()
    assert (t1["n_players"] == 10).all() and (t1["n_games"] == 2).all()
    assert t1["seed_count_matches_config"].astype(bool).all()
    assert t1["method_rows_match_config"].astype(bool).all()
    assert set(t1["source_file"]) == {"syn_raw.csv"}
    assert set(t1["source_config"]) == {"syn.toml"}
    assert set(t1["n_seeds_config_source"]) == {"config file"}


@pytest.mark.parametrize("missing", ["n_seeds", "n_players"])
def test_config_missing_a_required_value_fails_naming_the_key(tmp_path: Path,
                                                             missing: str) -> None:
    """With the value unset in the config and in its base, the build stops and names the key."""
    configs, results = _dirs(tmp_path)
    (configs / "baseline.toml").write_text(_baseline_text(
        n_seeds=None if missing == "n_seeds" else 30,
        n_players=None if missing == "n_players" else 10,
    ))
    syn = configs / "syn.toml"
    syn.write_text(_config_text(
        "SYN", n_seeds=None if missing == "n_seeds" else 3, methods=["B1", "Proposed"]))
    _write_raw(results, "syn", [_row("SYN", "B1", 1000)], syn)

    with pytest.raises(pt.ConfigValueError) as info:
        pt.build_t1_sizes(results, configs)

    assert missing in info.value.key
    assert missing in str(info.value)


def test_every_v312_experiment_appears_in_t1_on_real_results(tmp_path: Path) -> None:
    """Runs the T1 build on the real evaluation/results folder and checks the V3.12 list.

    Each name must have rows, and each row must trace to a raw CSV in the results folder and a
    config file in the configs folder. Nothing is written.
    """
    results = _real_results(tmp_path)
    t1 = pt.build_t1_sizes(results, REAL_CONFIGS)
    labels = set(t1["experiment"].astype(str))

    missing = {name: label for name, label in V312_EXPERIMENTS.items() if label not in labels}
    assert not missing, f"V3.12 experiments absent from T1: {missing}"

    for name, label in V312_EXPERIMENTS.items():
        rows = t1[t1["experiment"].astype(str) == label]
        for source_file in set(rows["source_file"]):
            assert (results / source_file).is_file(), f"{name}: {source_file} not in results"
        for source_config in set(rows["source_config"]):
            assert (REAL_CONFIGS / source_config).is_file(), f"{name}: {source_config} missing"


def test_exact_cell_without_a_defined_gap_is_undefined_not_zero(tmp_path: Path) -> None:
    """Config XB: B5 forms 0, 2, 2 games. Proposed forms 1, 1, 2 (gaps undefined, 0.5, 0).
    Config XZ: no exact game forms on any seed, so every gap is undefined.

    XB's Proposed mean must be over the two defined seeds (0.25), not over all three.
    XZ's Proposed gap must be blank with status undefined, never 0.
    """
    configs, results = _dirs(tmp_path)
    (configs / "baseline.toml").write_text(_baseline_text())
    xb, xz = configs / "xb.toml", configs / "xz.toml"
    xb.write_text(_config_text("XB", n_seeds=3, methods=["B5", "Proposed"]))
    xz.write_text(_config_text("XZ", n_seeds=3, methods=["B5", "Proposed"]))
    exact = {"solver_status": "OPTIMAL", "exact_label": "exact"}
    rows_xb = [
        _row("XB", "B5", 1000, formed_count=0, **exact),
        _row("XB", "Proposed", 1000, formed_count=1),
        _row("XB", "B5", 1001, formed_count=2, **exact),
        _row("XB", "Proposed", 1001, formed_count=1, formation_gap=0.5,
             formation_gap_undefined=False),
        _row("XB", "B5", 1002, formed_count=2, **exact),
        _row("XB", "Proposed", 1002, formed_count=2, formation_gap=0.0,
             formation_gap_undefined=False),
    ]
    rows_xz = [row for seed in (1000, 1001, 1002)
               for row in (_row("XZ", "B5", seed, formed_count=0, **exact),
                           _row("XZ", "Proposed", seed, formed_count=0))]
    _write_raw(results, "xb", rows_xb, xb)
    _write_raw(results, "xz", rows_xz, xz)

    t3 = pt.build_t3_exact_grid(results, configs)

    prop_xb = t3[(t3["cell"] == "XB") & (t3["method"] == "Proposed")].iloc[0]
    assert prop_xb["n_gap_defined"] == 2
    assert prop_xb["n_gap_undefined"] == 1
    assert math.isclose(prop_xb["gap_mean"], 0.25, abs_tol=1e-12)
    assert prop_xb["n_gap_zero"] == 1

    prop_xz = t3[(t3["cell"] == "XZ") & (t3["method"] == "Proposed")].iloc[0]
    assert prop_xz["n_gap_defined"] == 0
    assert prop_xz["n_gap_undefined"] == 3
    assert pd.isna(prop_xz["gap_mean"])
    assert pd.isna(prop_xz["gap_min"])
    assert prop_xz["cell_gap_status"].startswith("undefined: no exact game forms")


def test_recovery_cell_below_the_d17_gate_is_flagged_and_one_above_is_not(tmp_path: Path) -> None:
    """Dynamic config XR, 30 seeds. B1 has 20 defined recovery rates (flagged, gate 25).
    Proposed has 26 (not flagged)."""
    configs, results = _dirs(tmp_path)
    (configs / "baseline.toml").write_text(_baseline_text())
    xr = configs / "xr.toml"
    xr.write_text(_config_text("XR", n_seeds=30, methods=["B1", "Proposed"], simulate=True,
                               cancel_prob=0.1))
    rows = []
    for seed in range(1000, 1030):
        for method, defined_until in (("B1", 1020), ("Proposed", 1026)):
            defined = seed < defined_until
            rows.append(_row("XR", method, seed, formed_count=1,
                             recovery_rate=0.5 if defined else None,
                             recovery_rate_undefined=not defined))
    _write_raw(results, "xr", rows, xr)

    t4 = pt.build_t4_recovery_disclosure(results, configs).set_index("method")

    assert int(t4.loc["B1", "n_recovery_defined"]) == 20
    assert int(t4.loc["B1", "gate_minimum_defined"]) == 25
    assert bool(t4.loc["B1", "shortfall_d17"]) is True
    assert int(t4.loc["B1", "defined_short_by"]) == 5
    assert int(t4.loc["Proposed", "n_recovery_defined"]) == 26
    assert bool(t4.loc["Proposed", "shortfall_d17"]) is False


def test_tables_t2_to_t5_build_on_real_results_and_keep_every_e6_cell(tmp_path: Path) -> None:
    """Builds T2 to T5 on the real folders (nothing is written). Every E6 cell stays in T3, and
    the 50 x 5 cell has an undefined gap on every seed with the protocol's reason."""
    results = _real_results(tmp_path)
    arms = pt.load_arms(results, REAL_CONFIGS)
    t2 = pt.build_t2_grid(results, REAL_CONFIGS, arms=arms)
    t3 = pt.build_t3_exact_grid(results, REAL_CONFIGS, arms=arms)
    t4 = pt.build_t4_recovery_disclosure(results, REAL_CONFIGS, arms=arms)
    t5 = pt.build_t5_zero_formation(results, REAL_CONFIGS, arms=arms)

    assert len(t2) == len(arms)
    assert not t4.empty and not t5.empty
    e6_cells = {"E6_50x5", "E6_100x10", "E6_200x20", "E6_250x25", "E6_300x30"}
    assert e6_cells <= set(t3["cell"])

    cell_50 = t3[t3["cell"] == "E6_50x5"]
    assert set(cell_50["method"]) == {"B5", "Proposed"}
    assert (cell_50["n_gap_defined"] == 0).all()
    assert cell_50["gap_mean"].isna().all()

    zero_50 = t5[t5["config_id"] == "E6_50x5"]
    assert set(zero_50["method"]) == {"B5", "Proposed"}
    assert zero_50["protocol_reason"].str.startswith("D20:").all()
