"""V3.A12: run_all refuses to write to protected Results_Directories on a dirty git tree.

Requirement 20.12: while ``git status --porcelain`` reports any output, no file may be
written to ``evaluation/results/`` or ``evaluation/results_v3_pilot/``. The refusal
runs after argument validation and before the first write, prints one message,
writes nothing, and exits with ``run_all.EXIT_DIRTY_TREE``.

The tests point the git seam (``main(repo_root=...)``) at a temporary repository, so
they never touch the real project tree or its results. ``run_gates=False`` skips the
Stage 0-5 test gate, which is not part of what is being checked here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from evaluation import run_all

_CONFIGS_DIR = Path(__file__).parent / "configs"
_STATS_CONFIG = _CONFIGS_DIR / "stats.toml"


def _git(repo: Path, *args: str) -> None:
    """Run a git command in ``repo`` with a throwaway identity (no global config change)."""
    subprocess.run(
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


def _init_clean_repo(repo: Path) -> None:
    """Create a git repository with one commit and no uncommitted changes."""
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "README.md").write_text("pitchup temp repo\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "init")


def _run_e1_refusal_probe(repo: Path, results_dir: Path) -> int:
    """Call ``run_all.main`` against a temp repo with gates off, returning the exit code."""
    return run_all.main(
        ["--only", "E1"],
        run_gates=False,
        repo_root=repo,
        results_dir=results_dir,
        configs_dir=_CONFIGS_DIR,
        stats_config_path=_STATS_CONFIG,
    )


# ===========================================================================
# (a) Dirty temporary repository: refused, non-zero, nothing written.
# ===========================================================================
@pytest.mark.criteria("20.12")
@pytest.mark.parametrize("kind", ["untracked", "modified"])
def test_dirty_repo_refuses_and_writes_nothing(tmp_path, capsys, kind):
    """Any git output (an untracked file or a modified tracked file) blocks the write."""
    repo = tmp_path / "repo"
    _init_clean_repo(repo)
    if kind == "untracked":
        (repo / "scratch_note.txt").write_text("uncommitted\n", encoding="utf-8")
    else:
        (repo / "README.md").write_text("edited, not committed\n", encoding="utf-8")

    results_dir = repo / "evaluation" / "results"
    exit_code = _run_e1_refusal_probe(repo, results_dir)

    assert exit_code == run_all.EXIT_DIRTY_TREE
    assert exit_code != 0

    # No file appears under the temporary Results_Directory.
    written = (
        [p for p in results_dir.rglob("*") if p.is_file()]
        if results_dir.exists()
        else []
    )
    assert written == []

    # One clear message, naming the refusal and the rule.
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "Refusing to write to the Results_Directory" in err
    assert "Nothing was written" in err


# ===========================================================================
# (b) Clean temporary repository: the refusal does not fire.
# ===========================================================================
@pytest.mark.criteria("20.12")
def test_clean_repo_does_not_refuse(tmp_path, capsys):
    """On a clean tree the check passes, so the run reaches argument validation.

    An unknown ``--only`` item makes ``main`` return the validation exit code (4)
    without writing anything. That shows the refusal (exit 9) did not fire.
    """
    repo = tmp_path / "repo"
    _init_clean_repo(repo)
    results_dir = repo / "evaluation" / "results"

    exit_code = run_all.main(
        ["--only", "NOT_A_REAL_ITEM"],
        run_gates=False,
        repo_root=repo,
        results_dir=results_dir,
        configs_dir=_CONFIGS_DIR,
        stats_config_path=_STATS_CONFIG,
    )

    assert exit_code == 4
    assert "Refusing to write" not in capsys.readouterr().err
    assert not results_dir.exists()
    assert run_all._dirty_tree_refusal(results_dir, repo) is None


# ===========================================================================
# Scope: the check covers only the protected Results_Directories.
# ===========================================================================
@pytest.mark.criteria("20.12")
def test_dirty_repo_does_not_refuse_unprotected_directory(tmp_path):
    """A dirty repo does not block writes to a directory outside the protected set.

    This keeps the integration test (which writes to a temp directory) unaffected by
    the state of the real project tree.
    """
    repo = tmp_path / "repo"
    _init_clean_repo(repo)
    (repo / "scratch_note.txt").write_text("uncommitted\n", encoding="utf-8")

    unprotected = tmp_path / "elsewhere" / "results"
    assert run_all._dirty_tree_refusal(unprotected, repo) is None
    assert run_all._dirty_tree_refusal(repo / "evaluation" / "results_v3_pilot", repo) is not None
