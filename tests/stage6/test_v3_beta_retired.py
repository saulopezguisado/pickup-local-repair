"""V3.A10: the retired beta study config cannot run (design D26).

``evaluation/configs/beta.toml`` stays on disk as a record. ``run_experiment``
must refuse it by config ``id`` before it writes anything, so no results folder
is created and no CSV is produced. The results folder lives under pytest's
``tmp_path``; nothing is written under ``evaluation/results*`` or ``evaluation/data``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.runner import ConfigError, FailureLog, run_experiment

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BETA = _REPO_ROOT / "evaluation" / "configs" / "beta.toml"


@pytest.mark.criteria("13.13")
def test_run_experiment_refuses_retired_beta_config_and_writes_nothing(tmp_path):
    """``beta.toml`` (id "beta") is refused with a retirement error; no file is written."""
    results = tmp_path / "results"
    before = set(tmp_path.rglob("*"))

    with pytest.raises(ConfigError, match=r"'beta' is retired"):
        run_experiment(
            _BETA,
            results,
            failures=FailureLog(),
            per_run_timeout_s=60.0,
        )

    assert not results.exists()
    assert set(tmp_path.rglob("*")) == before
