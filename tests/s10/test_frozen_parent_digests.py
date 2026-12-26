"""S10 task 1: the frozen parent is byte-identical to the digests recorded at the start.

Covers R1.10 (recompute the SHA-256 of every Frozen_Parent_File) and R1.6 and R1.7
for the recorded commits. A mismatch means a Frozen_Parent_File changed.
"""

from __future__ import annotations

import json

import pytest

from evaluation.s10 import constants as C
from evaluation.s10 import record_frozen_digests as R


@pytest.fixture(scope="module")
def recorded() -> dict:
    path = C.REPO_ROOT / C.FROZEN_DIGESTS_REL
    assert path.is_file(), "frozen_parent_digests.json must exist"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.criteria("S10-R1.10")
def test_recorded_header_and_counts(recorded: dict) -> None:
    assert recorded["frozen_commit"] == C.FROZEN_COMMIT
    assert recorded["start_commit"] == C.START_COMMIT
    assert recorded["code_file_count"] == len(recorded["code_sha256"]) > 0
    assert recorded["record_file_count"] == len(recorded["record_sha256"]) > 0
    for group in ("code_sha256", "record_sha256"):
        for rel, digest in recorded[group].items():
            assert len(digest) == 64, rel
            assert not any(rel.startswith(r) for r in C.S10_ROOTS_REL), rel


@pytest.mark.criteria("S10-R1.10", "S10-R1.1")
def test_every_working_file_matches_recorded_digest(recorded: dict) -> None:
    differing = []
    for group in ("code_sha256", "record_sha256"):
        for rel, digest in recorded[group].items():
            if R.working_sha256(C.REPO_ROOT, rel) != digest:
                differing.append(f"{group}: {rel}")
    assert not differing, "Frozen_Parent_File changed:\n" + "\n".join(differing)


@pytest.mark.criteria("S10-R1.6", "S10-R1.7")
def test_no_tracked_frozen_file_is_missing_from_the_record(recorded: dict) -> None:
    tracked = R.tracked_files(C.REPO_ROOT)
    assert set(R.select_code_paths(tracked)) == set(recorded["code_sha256"])
    assert set(R.select_record_paths(tracked)) == set(recorded["record_sha256"])


@pytest.mark.criteria("S10-R1.6")
def test_recorded_digests_equal_git_blobs(recorded: dict) -> None:
    """The recorded values also equal the blobs at the commits (R1.6, R1.7)."""
    code = R.blob_sha256s(C.REPO_ROOT, C.FROZEN_COMMIT, sorted(recorded["code_sha256"]))
    assert code == recorded["code_sha256"]
    recs = R.blob_sha256s(C.REPO_ROOT, C.START_COMMIT, sorted(recorded["record_sha256"]))
    assert recs == recorded["record_sha256"]


@pytest.mark.criteria("S10-R1.10")
def test_recorder_refuses_to_overwrite(tmp_path) -> None:
    (tmp_path / "evaluation/s10").mkdir(parents=True)
    existing = tmp_path / C.FROZEN_DIGESTS_REL
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(R.DigestError, match="never overwritten"):
        R.write_record(tmp_path)
    assert existing.read_text(encoding="utf-8") == "{}"
