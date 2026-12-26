"""V3.8: ``[extension].enabled`` switches the doubling extension in ``run_scalability``.

CTO decision (2026-11-14). With ``enabled = false`` the run covers only the base
grid. With the key absent the base grid is followed by the doubling extension,
as before. A non-boolean value is refused before any simulation runs.

The tests call the real ``run_scalability`` on tiny configs with the repo
baseline as base. Nothing is mocked. The player-count sequence is read from the
runner's own progress lines.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from evaluation.runner import ConfigError, FailureLog, run_scalability

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BASELINE = _REPO_ROOT / "evaluation" / "configs" / "baseline.toml"

# The runner prints "[scalability] <label>: size <P>x<G> (<m> methods x <s> seeds) starting"
# before each size. The "done" line does not match this pattern.
_SIZE_RE = re.compile(r"size (\d+x\d+) \(\d+ methods x \d+ seeds\) starting")


def _config(
    config_dir: Path,
    name: str,
    *,
    extension_lines: str,
    total_budget_s: float,
    per_run_s: float,
) -> Path:
    """Write a 2-player-size, 1-game-count scalability config with a 2-method, 3-seed run.

    The extension would start at 48 players and 3 games. ``extension_lines`` is
    the ``[extension]`` table body, which may hold ``enabled`` or be empty.
    """
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / f"{name}.toml"
    base = json.dumps(str(_BASELINE.with_suffix("")))
    path.write_text(
        f'id = "{name.upper()}"\n'
        f"base = {base}\n"
        "[run]\n"
        'methods = ["B1", "B2"]\n'
        "n_seeds = 3\n"
        "[grid]\n"
        "players = [12, 24]\n"
        "games = [3]\n"
        "[limits]\n"
        f"per_run_time_limit_s = {per_run_s}\n"
        f"total_budget_s = {total_budget_s}\n"
        "[extension]\n"
        f"{extension_lines}"
        "start_players = 48\n"
        "game_count = 3\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.criteria("14.4")
def test_extension_disabled_runs_only_the_base_grid(tmp_path, capsys):
    """With ``[extension] enabled = false`` only the two base sizes run and are written."""
    config = _config(
        tmp_path / "configs", "switch_off",
        extension_lines="enabled = false\n", total_budget_s=600.0, per_run_s=60.0,
    )
    out = tmp_path / "out"

    run_scalability(config, out, failures=FailureLog())

    sizes_run = _SIZE_RE.findall(capsys.readouterr().out)
    assert sizes_run == ["12x3", "24x3"]
    with (out / "scalability_raw.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {int(r["n_players"]) for r in rows} == {12, 24}
    assert len(rows) == 2 * 2 * 3  # 2 sizes x 2 methods x 3 seeds
    with (out / "scalability_extension.csv").open(newline="", encoding="utf-8") as fh:
        assert {r["size"] for r in csv.DictReader(fh)} == {"12x3", "24x3"}


@pytest.mark.criteria("14.4")
def test_extension_key_absent_keeps_base_grid_then_doubles(tmp_path, capsys):
    """With the key absent the base grid runs in order, then the extension starts at 48 players."""
    config = _config(
        tmp_path / "configs", "switch_absent",
        extension_lines="", total_budget_s=30.0, per_run_s=10.0,
    )

    run_scalability(config, tmp_path / "out", failures=FailureLog())

    sizes_run = _SIZE_RE.findall(capsys.readouterr().out)
    assert sizes_run[:3] == ["12x3", "24x3", "48x3"]


@pytest.mark.criteria("14.4")
def test_non_boolean_extension_enabled_is_refused_before_any_run(tmp_path, capsys):
    """A non-boolean ``[extension].enabled`` raises ConfigError before the base grid starts."""
    config = _config(
        tmp_path / "configs", "switch_bad",
        extension_lines='enabled = "no"\n', total_budget_s=600.0, per_run_s=60.0,
    )
    out = tmp_path / "out"

    with pytest.raises(ConfigError, match=r"\[extension\]\.enabled must be a boolean"):
        run_scalability(config, out, failures=FailureLog())

    assert _SIZE_RE.findall(capsys.readouterr().out) == []
    assert not (out / "scalability_raw.csv").exists()
