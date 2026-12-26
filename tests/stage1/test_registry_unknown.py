"""Stage 1 unit tests for the Method registry (Req 1.3, 1.6).

These are example tests complementing the registry resolution coverage in
Stage 4 (task 17.8). They are *not* optional: the Req 19.7 coverage check
(task 21.1) needs Req 1.3 and 1.6 exercised, so every test here carries
``@pytest.mark.criteria("1.3", "1.6")``.

They assert the public contract exported from :mod:`engine`:

* ``METHOD_IDS`` contains exactly the 15 expected identifiers (Req 1.3; B3-repair added at V3.11; Proposed-NER, Proposed-GR, Proposed-BLR added at V3.A17).
* ``get_method`` with an unknown id raises an error that names the unknown id
  and lists the valid ids (Req 1.6).
"""

from __future__ import annotations

import pytest

import engine
from engine import METHOD_IDS, get_method

EXPECTED_METHOD_IDS = (
    "B1",
    "B2",
    "B3",
    "B3-repair",
    "B4",
    "B5",
    "Proposed",
    "Proposed-no_distance",
    "Proposed-no_temporal",
    "Proposed-no_min_roster",
    "Proposed-no_recovery",
    "Proposed-no_churn_penalty",
    "Proposed-no_arrival_repair",
    "Proposed-NER",
    "Proposed-GR",
    "Proposed-BLR",
)


@pytest.mark.criteria("1.3", "1.6")
def test_method_ids_are_exactly_the_sixteen_expected():
    """METHOD_IDS contains exactly the 16 expected ids (Req 1.3; Proposed-no_arrival_repair added by D40)."""
    assert len(METHOD_IDS) == 16
    # Exact membership, no extras or omissions, order-independent.
    assert set(METHOD_IDS) == set(EXPECTED_METHOD_IDS)
    # No duplicates in the public tuple.
    assert len(set(METHOD_IDS)) == len(METHOD_IDS)


@pytest.mark.criteria("1.3", "1.6")
def test_method_ids_exported_from_top_level_package():
    """METHOD_IDS and get_method are part of the public API (Req 1.3)."""
    assert engine.METHOD_IDS == METHOD_IDS
    assert "METHOD_IDS" in engine.__all__
    assert "get_method" in engine.__all__


@pytest.mark.criteria("1.3", "1.6")
def test_get_method_unknown_id_names_id_and_lists_valid_ids():
    """An unknown id raises an error naming it and listing the valid ids (Req 1.6)."""
    with pytest.raises(KeyError) as excinfo:
        get_method("NOPE")

    message = str(excinfo.value)
    # The error names the unknown identifier...
    assert "NOPE" in message
    # ...and lists every valid identifier.
    for valid_id in EXPECTED_METHOD_IDS:
        assert valid_id in message, f"valid id {valid_id!r} missing from message"
