"""D40: arrival-repair control flag and the lost and restored Game counts.

The control ``Proposed-no_arrival_repair`` turns off the recovery and fill steps on
arrivals and leaves the cancellation step on. The counts ``lost_games`` and
``restored_games`` are the denominator and numerator of ``recovery_rate``.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from engine.methods import proposed_dynamic as pd
from evaluation import runner as rn


def _config(ablation):
    return SimpleNamespace(gamma=1.0, ablation=frozenset(ablation))


@pytest.mark.criteria("11.10")
def test_flag_is_a_dynamic_flag_and_resolves_from_the_method_id():
    assert "no_arrival_repair" in pd.DYNAMIC_FLAGS
    assert pd.ablation_from_method_id("Proposed-no_arrival_repair") == "no_arrival_repair"


@pytest.mark.criteria("11.10")
def test_handler_reads_the_flag_and_the_default_is_off():
    assert pd.make_proposed_handler(_config({"no_arrival_repair"})).no_arrival_repair is True
    assert pd.make_proposed_handler(_config(set())).no_arrival_repair is False


@pytest.mark.criteria("11.5", "11.10")
def test_arrival_with_the_flag_changes_nothing():
    handler = pd.make_proposed_handler(_config({"no_arrival_repair"}))
    event = SimpleNamespace(kind="arrive_player", time_s=0, entity_id="p1")
    # The flag returns before the state is read, so no state is needed here.
    record = handler._handle_arrival(None, event)
    assert record.added == frozenset()
    assert record.removed == frozenset()
    assert record.churn == 0
    assert record.reassignments == 0


@pytest.mark.criteria("16.1", "16.7")
def test_lost_and_restored_counts_are_flagged_raw_columns_and_aggregated():
    for name in ("lost_games", "restored_games"):
        assert name in rn._DYNAMIC_METRIC_KEYS
        assert name in rn.RAW_COLUMNS
        assert f"{name}_undefined" in rn.RAW_COLUMNS
        assert name in rn._DYNAMIC_AGG_METRICS


@pytest.mark.criteria("19.4")
def test_control_must_be_feasible_like_the_other_dynamic_variants():
    assert "Proposed-no_arrival_repair" in rn._MUST_BE_FEASIBLE
