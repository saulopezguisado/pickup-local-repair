"""V3.12 pre-run wiring: run_all registers the four V3.12 phase 5 runs (CTO decision 2026-11-16).

Audit finding F3 (``evaluation/pilot/step9_reruns/audit_v3_14.md``) found that
``python -m evaluation.run_all`` did not run ``e3c_correlated.toml``, ``tau.toml``,
``realgeo_check.toml`` or ``realgeo_check_e1.toml``. Each is now an item in
``run_all.EXPERIMENT_ITEMS``, so it is in ``KNOWN_ITEMS``, ``--only`` accepts it,
and a full run plans it. This test checks the four registrations. It does not run
any experiment: it only validates the names and builds the run plans, whose
callables are not invoked.
"""
from __future__ import annotations

import pytest

from evaluation import run_all
from evaluation.runner import FailureLog

#: The four V3.12 phase 5 items and the config file each one runs.
V3_RUN_ITEMS: dict[str, str] = {
    "E3C": "e3c_correlated.toml",
    "TAU": "tau.toml",
    "REALGEO": "realgeo_check.toml",
    "REALGEO_E1": "realgeo_check_e1.toml",
}


@pytest.mark.criteria("13.10", "13.13", "20.4")
def test_v3_run_items_are_registered_and_accepted_by_only(tmp_path):
    """E3C, TAU, REALGEO and REALGEO_E1 are registered to their configs, accepted by ``--only``, and planned by a full run.

    Checks, for each of E3C, TAU, REALGEO and REALGEO_E1:
    (a) ``EXPERIMENT_ITEMS`` maps the item to its config file, and that file exists;
    (b) the item is in ``KNOWN_ITEMS``;
    (c) ``validate_only`` accepts the item in upper and lower case, as ``--only`` does;
    (d) a full run (``items=None``) plans the item.
    """
    plans = run_all._build_run_plans(
        None,
        configs_dir=run_all.DEFAULT_CONFIGS_DIR,
        results_dir=tmp_path,
        failures=FailureLog(),
        per_run_timeout_s=run_all.DEFAULT_PER_RUN_TIMEOUT_S,
    )
    planned = {plan.item for plan in plans}

    for item, config_name in V3_RUN_ITEMS.items():
        assert run_all.EXPERIMENT_ITEMS[item] == config_name, (
            f"{item} must map to {config_name}"
        )
        assert (run_all.DEFAULT_CONFIGS_DIR / config_name).is_file(), (
            f"{item}: config file {config_name} is missing"
        )
        assert item in run_all.KNOWN_ITEMS, f"{item} is not in KNOWN_ITEMS"
        assert run_all.validate_only([item]) == [item], (
            f"--only does not accept {item}"
        )
        assert run_all.validate_only([item.lower()]) == [item], (
            f"--only does not accept {item.lower()} as {item}"
        )
        assert item in planned, f"a full run does not plan {item}"
