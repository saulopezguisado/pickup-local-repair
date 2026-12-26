"""Req 16.2: the Manifest ``git_commit`` ignores only the protected Results_Directories.

``manifest.git_commit`` returns the HEAD hash when the only changes are inside the
protected Results_Directories (the pilot writes new files there). Any other tracked
or untracked change returns ``"uncommitted"``. Each test builds a real git repository
under pytest's ``tmp_path`` and makes a real commit, so nothing touches the project
tree or its results.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from evaluation import manifest as mf


def _git(repo: Path, *args: str) -> str:
    """Run a git command in ``repo`` with a throwaway identity and return its stdout."""
    out = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=pitchup-test",
            "-c",
            "user.email=pitchup-test@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A temporary repository with one real commit and a clean working tree."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "README.md").write_text("pitchup temp repo\n", encoding="utf-8")
    (root / "evaluation" / "other").mkdir(parents=True)
    (root / "evaluation" / "other" / "tracked.txt").write_text("v1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD")


@pytest.mark.criteria("16.2")
def test_clean_tree_returns_head_hash(repo: Path):
    """(a) A clean working tree reports the HEAD commit hash."""
    assert mf.git_commit(repo) == _head(repo)


@pytest.mark.criteria("16.2")
def test_untracked_file_under_pilot_folder_keeps_head_hash(repo: Path):
    """(b) An untracked file under the protected pilot folder does not dirty the commit."""
    pilot = repo / "evaluation" / "results_v3_pilot"
    pilot.mkdir(parents=True)
    (pilot / "e1_raw.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    assert mf.git_commit(repo) == _head(repo)


@pytest.mark.criteria("16.2")
def test_untracked_scratch_file_at_root_is_uncommitted(repo: Path):
    """(c) An untracked scratch file outside the protected folders gives 'uncommitted'."""
    (repo / "scratch.txt").write_text("scratch\n", encoding="utf-8")
    assert mf.git_commit(repo) == "uncommitted"


@pytest.mark.criteria("16.2")
def test_modified_tracked_file_elsewhere_is_uncommitted(repo: Path):
    """(d) A modified tracked file outside the protected folders gives 'uncommitted'."""
    (repo / "evaluation" / "other" / "tracked.txt").write_text("v2\n", encoding="utf-8")
    assert mf.git_commit(repo) == "uncommitted"


@pytest.mark.criteria("16.2")
def test_prefix_sibling_of_protected_folder_is_uncommitted(repo: Path):
    """(e) A file whose name only starts with a protected folder name is not excluded."""
    (repo / "evaluation" / "results_v3_pilot_scratch.csv").write_text(
        "a,b\n", encoding="utf-8"
    )
    assert mf.git_commit(repo) == "uncommitted"


@pytest.mark.criteria("16.2")
def test_scratch_file_at_root_is_uncommitted_when_called_from_subdirectory(repo: Path):
    """(f) The check covers the whole repository even when repo_dir is a subdirectory."""
    (repo / "scratch.txt").write_text("scratch\n", encoding="utf-8")
    assert mf.git_commit(repo / "evaluation" / "other") == "uncommitted"
