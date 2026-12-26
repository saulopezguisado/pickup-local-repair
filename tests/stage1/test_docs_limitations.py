"""Smoke tests for ``engine/LIMITATIONS.md`` (Requirements 3.7, 7.10).

The engine documentation must state two limitations unambiguously:

1. Haversine distance is a *reproducible proxy* for travel cost and road travel
   time is *out of scope* (Req 3.7, P14).
2. *Synthetic* behavior may *differ* from *real players* (Req 7.10).

These tests read the shipped document and assert both statements are present.
Matching is case-insensitive on substrings so minor wording changes do not break
the tests, while still requiring the key phrases to appear.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# engine/LIMITATIONS.md lives one directory above tests/ in engine/.
_LIMITATIONS_PATH = (
    Path(__file__).resolve().parent.parent.parent / "engine" / "LIMITATIONS.md"
)


def _doc_text() -> str:
    """Return the lower-cased contents of ``engine/LIMITATIONS.md``."""
    assert _LIMITATIONS_PATH.is_file(), (
        f"engine/LIMITATIONS.md not found at {_LIMITATIONS_PATH}"
    )
    return _LIMITATIONS_PATH.read_text(encoding="utf-8").lower()


@pytest.mark.criteria("3.7")
def test_haversine_is_reproducible_proxy_and_road_time_out_of_scope() -> None:
    """Statement 1: reproducible proxy + road travel time out of scope (Req 3.7)."""
    text = _doc_text()
    assert "haversine" in text, "LIMITATIONS.md must mention Haversine distance"
    assert "reproducible proxy" in text, (
        "LIMITATIONS.md must state Haversine distance is a 'reproducible proxy'"
    )
    assert "road travel time" in text, (
        "LIMITATIONS.md must mention 'road travel time'"
    )
    assert "out of scope" in text, (
        "LIMITATIONS.md must state road travel time is 'out of scope'"
    )


@pytest.mark.criteria("7.10")
def test_synthetic_behavior_may_differ_from_real_players() -> None:
    """Statement 2: synthetic behavior may differ from real players (Req 7.10)."""
    text = _doc_text()
    assert "synthetic" in text, "LIMITATIONS.md must mention 'synthetic' behavior"
    assert "differ" in text, (
        "LIMITATIONS.md must state synthetic behavior may 'differ'"
    )
    assert "real player" in text, (
        "LIMITATIONS.md must reference 'real players'"
    )


@pytest.mark.criteria("3.7", "7.10")
def test_both_limitation_statements_present() -> None:
    """Both required statements appear in the same document (Req 3.7, 7.10)."""
    text = _doc_text()
    # Statement 1 markers.
    assert "reproducible proxy" in text
    assert "road travel time" in text and "out of scope" in text
    # Statement 2 markers.
    assert "synthetic" in text
    assert "differ" in text and "real player" in text
