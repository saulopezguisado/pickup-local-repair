"""V1 and the code cannot disagree (task 13; R15.3, R15.9, R16.3).

Rebuilds every content-derived key from the code and compares it with the committed V1. A later
harness change that alters a V1 value fails the gate. The one allowed difference is
``counter_definitions``, compared with the head of the V1 chain (a successor, R15.3).
"""

from __future__ import annotations

import json

import pytest

from evaluation.s10 import amendment_builder as ab
from evaluation.s10 import constants as C
from evaluation.s10.guards import amendments as am

SPEC = C.REPO_ROOT / C.SPEC_DIR_REL


@pytest.mark.criteria("S10-R15.9")
def test_committed_v1_equals_the_code_derived_values(tmp_path):
    state = am.check_v1(SPEC, tmp_path / "no_lock.json")  # validates V1 and any successor chain
    v1 = json.loads((SPEC / "amendment_s10_v1.json").read_text(encoding="utf-8"))
    code = ab.content_keys()
    assert set(code) == set(ab.CONTENT_KEYS)
    for key, value in code.items():
        if key == "counter_definitions":
            assert state.head_data["counter_definitions"] == value
            continue
        assert v1[key] == value, f"V1 key {key!r} differs from the code"


@pytest.mark.criteria("S10-R16.1")
def test_committed_v1_is_approved_by_the_d16_text():
    v1 = json.loads((SPEC / "amendment_s10_v1.json").read_text(encoding="utf-8"))
    assert v1["approved_by"] == am.APPROVER_D16
    am.validate_v1_data(v1)
