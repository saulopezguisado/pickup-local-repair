"""Record the SHA-256 of every Frozen_Parent_File once, at the start of S10 (R1.10).

Run as ``PYTHONPATH=. .venv/bin/python -m evaluation.s10.record_frozen_digests``.

Each tracked file of the frozen paths is hashed twice: the working file, and the
blob at the Frozen_Commit (code paths) or the S10 start commit (record paths),
read with one ``git cat-file --batch`` process. The file is written only when
every pair matches, and an existing digest file is never overwritten.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from evaluation.s10 import constants as C


class DigestError(RuntimeError):
    """Raised when digests cannot be recorded or a git read fails."""


def _git(args: list[str], repo: Path) -> bytes:
    proc = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, check=False
    )
    if proc.returncode != 0:
        raise DigestError(f"git {' '.join(args)} failed: {proc.stderr.decode(errors='replace')}")
    return proc.stdout


def tracked_files(repo: Path) -> list[str]:
    """All tracked paths in the index, sorted, as POSIX relative paths."""
    out = _git(["ls-files", "-z"], repo)
    return sorted(p.decode("utf-8") for p in out.split(b"\0") if p)


def _under(path: str, prefixes: tuple[str, ...]) -> bool:
    return any(path.startswith(p) for p in prefixes)


def select_code_paths(tracked: list[str]) -> list[str]:
    return [
        p
        for p in tracked
        if _under(p, C.CODE_ROOTS_REL) and not _under(p, C.CODE_EXCLUDED_REL)
    ]


def select_record_paths(tracked: list[str]) -> list[str]:
    return [
        p
        for p in tracked
        if _under(p, C.RECORD_ROOTS_REL) and not _under(p, C.RECORD_EXCLUDED_REL)
    ]


def working_sha256(repo: Path, rel: str) -> str | None:
    """SHA-256 of the working file; a symlink hashes its target text as git stores it.

    Returns None when the file is missing.
    """
    path = repo / rel
    try:
        if path.is_symlink():
            return hashlib.sha256(os.readlink(path).encode("utf-8")).hexdigest()
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except (FileNotFoundError, IsADirectoryError):
        return None


def blob_sha256s(repo: Path, commit: str, paths: list[str]) -> dict[str, str | None]:
    """SHA-256 of each path's blob at ``commit`` (None if missing there).

    One ``git cat-file --batch`` process serves every path.
    """
    result: dict[str, str | None] = {}
    if not paths:
        return result
    for p in paths:
        if "\n" in p:
            raise DigestError(f"path contains a newline, cannot batch: {p!r}")
    proc = subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=repo,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None and proc.stdout is not None
    # Feed and read in lockstep, one path at a time, so no pipe buffer can fill.
    try:
        for p in paths:
            proc.stdin.write(f"{commit}:{p}\n".encode("utf-8"))
            proc.stdin.flush()
            header = proc.stdout.readline().decode("utf-8").rstrip("\n")
            parts = header.split(" ")
            if len(parts) == 2 and parts[1] == "missing":
                result[p] = None
                continue
            if len(parts) != 3 or parts[1] != "blob":
                raise DigestError(f"unexpected cat-file header for {p}: {header!r}")
            size = int(parts[2])
            data = proc.stdout.read(size)
            proc.stdout.read(1)  # trailing newline
            if len(data) != size:
                raise DigestError(f"short read for {p}")
            result[p] = hashlib.sha256(data).hexdigest()
    finally:
        proc.stdin.close()
        proc.stdout.close()
        proc.wait()
    return result


def compute_group(
    repo: Path, paths: list[str], commit: str
) -> tuple[dict[str, str], list[str]]:
    """Return (digests of working files, differing paths) for one path group."""
    blobs = blob_sha256s(repo, commit, paths)
    digests: dict[str, str] = {}
    differing: list[str] = []
    for p in paths:
        w = working_sha256(repo, p)
        b = blobs[p]
        if w is None or b is None or w != b:
            differing.append(p)
        else:
            digests[p] = w
    return digests, differing


def build_record(repo: Path) -> dict:
    """Compute the full digest record or raise DigestError listing differing paths."""
    tracked = tracked_files(repo)
    code_paths = select_code_paths(tracked)
    record_paths = select_record_paths(tracked)
    code, code_diff = compute_group(repo, code_paths, C.FROZEN_COMMIT)
    records, rec_diff = compute_group(repo, record_paths, C.START_COMMIT)
    if code_diff or rec_diff:
        lines = [f"code differs from {C.FROZEN_COMMIT[:9]}: {p}" for p in code_diff]
        lines += [f"record differs from {C.START_COMMIT[:9]}: {p}" for p in rec_diff]
        raise DigestError("refusing to write digests:\n" + "\n".join(lines))
    head = _git(["rev-parse", "HEAD"], repo).decode().strip()
    return {
        "schema": "s10_frozen_parent_digests_v1",
        "frozen_commit": C.FROZEN_COMMIT,
        "start_commit": C.START_COMMIT,
        "head_at_recording": head,
        "code_file_count": len(code),
        "record_file_count": len(records),
        "code_sha256": code,
        "record_sha256": records,
    }


def write_record(repo: Path, out_rel: str = C.FROZEN_DIGESTS_REL) -> Path:
    out = repo / out_rel
    if out.exists():
        raise DigestError(f"{out_rel} already exists; it is recorded once and never overwritten (R1.10)")
    record = build_record(repo)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return out


def main() -> int:
    try:
        out = write_record(C.REPO_ROOT)
    except DigestError as exc:
        print(str(exc), file=sys.stderr)
        return C.EXIT_GUARD
    print(f"wrote {out}")
    return C.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
