"""Stage 6 wiring test for ``donor_candidate_events`` (V3.A25 part (a), Req 16.1, 16.7).

The metric is a flagged dynamic metric. Its name is in the flagged and dynamic
metric key lists and in ``RAW_COLUMNS`` with its ``_undefined`` flag column, and it is
aggregated. The row filled by the real ``_fill_row`` carries the value and the flag,
for a defined and an undefined metric. The check follows
``tests/stage6/test_v3_kickoff_left.py``.
"""

from __future__ import annotations

import math

import pytest

from evaluation import runner as rn

_NAME = "donor_candidate_events"


@pytest.mark.criteria("16.1", "16.7")
def test_donor_candidate_events_is_flagged_written_and_aggregated():
    """The name is a flagged metric, a RAW column with its flag, and an aggregated metric."""
    assert _NAME in rn._FLAGGED_METRIC_KEYS
    assert _NAME in rn._DYNAMIC_METRIC_KEYS
    assert _NAME in rn.RAW_COLUMNS
    assert f"{_NAME}_undefined" in rn.RAW_COLUMNS
    assert _NAME in rn._DYNAMIC_AGG_METRICS


@pytest.mark.criteria("16.1", "6.11")
def test_donor_candidate_events_row_carries_value_and_flag():
    """``_fill_row`` writes the count with its flag False, or NaN with its flag True."""
    defined = rn._ReplResult(metrics={_NAME: (3.0, False)}, info={}, violations={})
    row = rn._fill_row(rn._blank_row("E3L", "donor_wiring", "B1", 1000), defined)
    assert row[_NAME] == 3.0
    assert row[f"{_NAME}_undefined"] is False

    undefined = rn._ReplResult(
        metrics={_NAME: (math.nan, True)}, info={}, violations={}
    )
    row = rn._fill_row(rn._blank_row("E3L", "donor_wiring", "B1", 1001), undefined)
    assert math.isnan(row[_NAME])
    assert row[f"{_NAME}_undefined"] is True
