"""Freeze guard, freeze record and final-access log (design P4; R2.10, R2.11, R16.4 to R16.9).

Command: ``python -m evaluation.s10.guards.freeze check`` prints the verdict and every
offending path and writes nothing (exit 0 clean, 4 refused, 9 git failure).

The clean check refuses every tracked change anywhere (staged or unstaged) and every
untracked file under ``engine/``, ``evaluation/``, ``tests/`` and the S10 spec folder,
except below the four ignored output roots. The test uses the lexical path and the
resolved path, so a symlink cannot escape an ignored root or hide in one.

After the freeze, the tree check compares the hashes and the commit id stored in the
freeze record. It reads no git status, so a tracked change made elsewhere in the
repository by another session does not fail it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.s9.freeze_guard import GitStatusEntry, git_status_entries
from evaluation.s10 import constants as C
from evaluation.s10.guards import amendments as am
from evaluation.s10.guards import frozen as frozen_guard
from evaluation.s10.guards import paths as s10_paths

__all__ = [
    "FreezeGuardError",
    "DirtyFreezeError",
    "FreezeRecordError",
    "RELEVANT_UNTRACKED_ROOTS",
    "IGNORED_OUTPUT_ROOTS",
    "FREEZE_RECORD_FILENAME",
    "ACCESS_LOG_FILENAME",
    "offending_entries",
    "dirty_freeze_entries",
    "assert_clean_for_freeze",
    "s10_file_hashes",
    "write_freeze_record",
    "load_freeze_record",
    "assert_tree_matches_freeze",
    "append_final_access",
    "main",
]

RELEVANT_UNTRACKED_ROOTS: tuple[str, ...] = (
    "engine",
    "evaluation",
    "tests",
    C.SPEC_DIR_REL,
)
IGNORED_OUTPUT_ROOTS: tuple[str, ...] = (
    "evaluation/s9_development",
    "evaluation/results_v4",
    C.DEVELOPMENT_ROOT_REL,
    C.RESULTS_ROOT_REL,
)
FREEZE_RECORD_FILENAME = Path(C.FREEZE_RECORD_REL).name
ACCESS_LOG_FILENAME = "s10_final_access_log.jsonl"
_SKIP_PARTS = frozenset({"__pycache__", ".pytest_cache", ".hypothesis"})


class FreezeGuardError(RuntimeError):
    """The freeze or post-freeze state is inconsistent."""


class DirtyFreezeError(FreezeGuardError):
    """Tracked changes or untracked S10-relevant files exist."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__(
            f"freeze refused: {len(self.problems)} offending path(s):\n" + "\n".join(self.problems)
        )


class FreezeRecordError(FreezeGuardError):
    """The freeze record is missing, malformed or no longer matches the tree."""


def _lexical_under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _resolved_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def offending_entries(entries: Iterable[GitStatusEntry], repo_root: str | Path) -> list[str]:
    """Pure classification of status entries (Property 15)."""
    root = Path(repo_root).resolve()
    relevant = tuple((root / r).resolve() for r in RELEVANT_UNTRACKED_ROOTS)
    ignored = tuple((root / r).resolve() for r in IGNORED_OUTPUT_ROOTS)
    problems: list[str] = []
    for entry in entries:
        if entry.is_ignored:
            continue
        if entry.is_tracked_change:
            problems.append(f"tracked {entry.status.strip() or entry.status}: {entry.path}")
            continue
        resolved = (root / entry.path).resolve()
        in_ignored = any(_lexical_under(entry.path, r) for r in IGNORED_OUTPUT_ROOTS) and any(
            _resolved_under(resolved, o) for o in ignored
        )
        if in_ignored:
            continue
        is_relevant = any(_lexical_under(entry.path, r) for r in RELEVANT_UNTRACKED_ROOTS) or any(
            _resolved_under(resolved, r) for r in relevant
        )
        if is_relevant:
            problems.append(f"untracked: {entry.path}")
    return problems


def dirty_freeze_entries(repo_root: str | Path = C.REPO_ROOT) -> list[str]:
    try:
        return offending_entries(git_status_entries(repo_root), repo_root)
    except RuntimeError as exc:
        raise frozen_guard.GitUnavailableError(str(exc)) from exc


def assert_clean_for_freeze(repo_root: str | Path = C.REPO_ROOT) -> None:
    problems = dirty_freeze_entries(repo_root)
    if problems:
        raise DirtyFreezeError(problems)


# ------------------------------------------------------------------ file hashes


def _hash_files(repo: Path, files: Iterable[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(files):
        if not path.is_file() or path.suffix == ".pyc" or path.name == ".DS_Store":
            continue
        if any(part in _SKIP_PARTS for part in path.parts):
            continue
        out[path.relative_to(repo).as_posix()] = am.sha256_path(path)
    return out


def s10_file_hashes(repo_root: str | Path = C.REPO_ROOT) -> dict[str, dict[str, str]]:
    """SHA-256 of S10 code, configs and analysis scripts (R16.8, R16.11)."""
    repo = Path(repo_root)
    base = repo / "evaluation" / "s10"
    analysis = list((base / "analysis").rglob("*.py")) if (base / "analysis").is_dir() else []
    analysis_set = set(analysis)
    code = [
        p for p in list(base.rglob("*.py")) + list(base.glob("*.json")) if p not in analysis_set
    ] if base.is_dir() else []
    configs = list((base / "configs").rglob("*.toml")) if (base / "configs").is_dir() else []
    return {
        "code": _hash_files(repo, code),
        "configs": _hash_files(repo, configs),
        "analysis": _hash_files(repo, analysis),
    }


def _head_commit(repo: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    commit = proc.stdout.strip()
    if proc.returncode != 0 or not commit:
        raise frozen_guard.GitUnavailableError(f"git rev-parse HEAD failed: {proc.stderr.strip()}")
    return commit


def _is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", ancestor, descendant],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode in (0, 1):
        return proc.returncode == 0
    raise frozen_guard.GitUnavailableError(f"git merge-base failed: {proc.stderr.strip()}")


# ------------------------------------------------------------------ freeze record


def write_freeze_record(
    *,
    repo_root: str | Path = C.REPO_ROOT,
    spec_dir: str | Path | None = None,
    lock_path: str | Path | None = None,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    frozen_commit: str = C.FROZEN_COMMIT,
    start_commit: str = C.START_COMMIT,
    now: datetime | None = None,
) -> Path:
    """Write the S10_Freeze_Record after every freeze check passes (R16.4 to R16.8).

    Refuses an unapproved or incomplete V2, a V2 whose recorded S10 hashes differ from
    the files, a dirty tree and a frozen-parent difference. Never overwrites.
    """
    repo = Path(repo_root)
    spec = Path(spec_dir) if spec_dir is not None else repo / C.SPEC_DIR_REL
    lock = Path(lock_path) if lock_path is not None else repo / C.V1_LOCK_REL
    v1_state = am.check_v1(spec, lock)
    v2, v2_sha = am.load_v2(spec)
    am.validate_v2(v2, v1_state, repo_root=repo, development_root=development_root)
    assert_clean_for_freeze(repo)
    frozen_guard.assert_frozen(repo, frozen_commit, start_commit)

    groups = s10_file_hashes(repo)
    for v2_key, group in (
        ("s10_code_sha256", "code"),
        ("config_sha256", "configs"),
        ("analysis_script_sha256", "analysis"),
    ):
        recorded = v2.get(v2_key)
        if isinstance(recorded, Mapping) and dict(recorded) != groups[group]:
            raise FreezeRecordError(f"V2 {v2_key} differs from the files on disk")

    digests_file = repo / C.FROZEN_DIGESTS_REL
    when = now or datetime.now(timezone.utc)
    record = {
        "schema": "s10_freeze_record_v1",
        "code_git_commit": _head_commit(repo),
        "amendment_v2_sha256": v2_sha,
        "amendment_v1_sha256": v1_state.first_sha256,
        "amendment_v1_chain_head_sha256": v1_state.head_sha256,
        "code_sha256": groups["code"],
        "config_sha256": groups["configs"],
        "analysis_script_sha256": groups["analysis"],
        "frozen_parent_digests_sha256": am.sha256_path(digests_file),
        "frozen_commit": frozen_commit,
        "start_commit": start_commit,
        "first_final_access_utc": when.isoformat(),
    }
    return s10_paths.atomic_write_json(
        Path(results_root) / FREEZE_RECORD_FILENAME,
        record,
        overwrite=False,
        development_root=development_root,
        results_root=results_root,
    )


def load_freeze_record(path: str | Path = C.REPO_ROOT / C.FREEZE_RECORD_REL) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FreezeRecordError(f"no S10_Freeze_Record exists: {p} (R2.10)")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FreezeRecordError(f"freeze record is unreadable: {exc}") from exc
    for key in (
        "code_git_commit",
        "amendment_v2_sha256",
        "code_sha256",
        "config_sha256",
        "analysis_script_sha256",
        "frozen_parent_digests_sha256",
        "first_final_access_utc",
    ):
        if not isinstance(data, dict) or key not in data:
            raise FreezeRecordError(f"freeze record lacks {key}")
    return data


def _diff_hashes(label: str, recorded: Mapping[str, str], current: Mapping[str, str]) -> list[str]:
    lines = []
    for key in sorted(set(recorded) | set(current)):
        if recorded.get(key) != current.get(key):
            lines.append(f"{label} changed since the freeze: {key}")
    return lines


def assert_tree_matches_freeze(
    record_path: str | Path | None = None,
    *,
    repo_root: str | Path = C.REPO_ROOT,
    spec_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Refuse when the tree differs from the freeze record (R2.11, R16.9)."""
    repo = Path(repo_root)
    spec = Path(spec_dir) if spec_dir is not None else repo / C.SPEC_DIR_REL
    record = load_freeze_record(record_path if record_path is not None else repo / C.FREEZE_RECORD_REL)
    problems: list[str] = []
    if not _is_ancestor(repo, record["code_git_commit"], _head_commit(repo)):
        problems.append(f"freeze commit {record['code_git_commit']} is not an ancestor of HEAD")
    try:
        am.check_v2_unchanged(spec / am.V2_FILENAME, record["amendment_v2_sha256"])
    except (am.AmendmentError, OSError) as exc:
        problems.append(str(exc))
    groups = s10_file_hashes(repo)
    problems += _diff_hashes("S10 code", record["code_sha256"], groups["code"])
    problems += _diff_hashes("S10 config", record["config_sha256"], groups["configs"])
    problems += _diff_hashes("S10 analysis script", record["analysis_script_sha256"], groups["analysis"])
    digests_file = repo / C.FROZEN_DIGESTS_REL
    if not digests_file.is_file() or am.sha256_path(digests_file) != record["frozen_parent_digests_sha256"]:
        problems.append("frozen parent digest file changed since the freeze")
    problems += frozen_guard.find_differences(
        repo, record.get("frozen_commit", C.FROZEN_COMMIT), record.get("start_commit", C.START_COMMIT)
    )
    if problems:
        raise FreezeRecordError(
            "the working tree no longer matches the S10_Freeze_Record; further final runs are refused:\n"
            + "\n".join(problems)
        )
    return record


def append_final_access(
    run_id: str,
    seed_list_hashes: Mapping[str, str],
    *,
    results_root: str | Path = C.RESULTS_ROOT,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    now: datetime | None = None,
) -> Path:
    """Append one line to the first-access log; a restart appends, never rewrites."""
    results = Path(results_root)
    record_file = results / FREEZE_RECORD_FILENAME
    if not record_file.is_file():
        raise FreezeRecordError("final seeds may not be accessed before the freeze record exists (R2.10)")
    log = s10_paths.assert_output_path(
        results / ACCESS_LOG_FILENAME, development_root=development_root, results_root=results_root
    )
    line = {
        "utc": (now or datetime.now(timezone.utc)).isoformat(),
        "run_id": run_id,
        "freeze_record_sha256": am.sha256_path(record_file),
        "seed_list_sha256_by_cell": dict(seed_list_hashes),
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, sort_keys=True) + "\n")
    return log


# ------------------------------------------------------------------ command line


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args != ["check"]:
        print("usage: python -m evaluation.s10.guards.freeze check", file=sys.stderr)
        return 2
    try:
        problems = dirty_freeze_entries(C.REPO_ROOT)
    except frozen_guard.GitUnavailableError as exc:
        print(f"git unavailable: {exc}", file=sys.stderr)
        return C.EXIT_GIT
    if problems:
        print(f"REFUSED: {len(problems)} offending path(s)")
        for line in problems:
            print(f"  {line}")
        return C.EXIT_GUARD
    print("CLEAN: the freeze check passes")
    return C.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
