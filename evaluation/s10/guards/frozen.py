"""Frozen-parent guard (design P4; R1.6, R1.7, R1.8).

Every Frozen_Code_Path file must equal its blob at the Frozen_Commit and every
Frozen_Record_Path file its blob at the S10 start commit. The path sets are the
union of the index and the commit tree, so a file deleted from the working tree or
from the index still counts as a difference. Nothing is written.
"""

from __future__ import annotations

from pathlib import Path

from evaluation.s10 import constants as C
from evaluation.s10.record_frozen_digests import (
    DigestError,
    _git,
    compute_group,
    select_code_paths,
    select_record_paths,
    tracked_files,
)

__all__ = ["FrozenGuardError", "GitUnavailableError", "find_differences", "assert_frozen"]


class FrozenGuardError(RuntimeError):
    """One or more frozen parent files differ from their commits."""

    def __init__(self, differences: list[str]) -> None:
        self.differences = list(differences)
        super().__init__(
            f"{len(differences)} frozen parent file(s) differ:\n" + "\n".join(differences)
        )


class GitUnavailableError(RuntimeError):
    """git could not be run or a commit could not be read (exit 9)."""


def _commit_paths(repo: Path, commit: str) -> list[str]:
    out = _git(["ls-tree", "-r", "-z", "--name-only", commit], repo)
    return [p.decode("utf-8") for p in out.split(b"\0") if p]


def find_differences(
    repo_root: str | Path = C.REPO_ROOT,
    frozen_commit: str = C.FROZEN_COMMIT,
    start_commit: str = C.START_COMMIT,
) -> list[str]:
    """Return one line per differing path (empty list when everything matches)."""
    repo = Path(repo_root)
    try:
        indexed = tracked_files(repo)
        code_paths = sorted(
            set(select_code_paths(indexed))
            | set(select_code_paths(_commit_paths(repo, frozen_commit)))
        )
        record_paths = sorted(
            set(select_record_paths(indexed))
            | set(select_record_paths(_commit_paths(repo, start_commit)))
        )
        _, code_diff = compute_group(repo, code_paths, frozen_commit)
        _, rec_diff = compute_group(repo, record_paths, start_commit)
    except (DigestError, OSError) as exc:
        raise GitUnavailableError(str(exc)) from exc
    lines = [f"code differs from {frozen_commit[:9]}: {p}" for p in code_diff]
    lines += [f"record differs from {start_commit[:9]}: {p}" for p in rec_diff]
    return lines


def assert_frozen(
    repo_root: str | Path = C.REPO_ROOT,
    frozen_commit: str = C.FROZEN_COMMIT,
    start_commit: str = C.START_COMMIT,
) -> None:
    """Raise :class:`FrozenGuardError` naming every differing path."""
    lines = find_differences(repo_root, frozen_commit, start_commit)
    if lines:
        raise FrozenGuardError(lines)
