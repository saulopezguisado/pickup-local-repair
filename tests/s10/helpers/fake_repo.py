"""A temporary git repository with a fake Frozen_Commit and Start commit (design P8).

Layout after ``make_fake_repo``: code under ``engine/`` and ``evaluation/``, records
under ``tests/stage0/``, ``evaluation/results/`` and ``.kiro/specs/s2-research-engine/``.
The Frozen_Commit is the first commit. The Start commit is the second: it changes only a
record (a test file), as the real Start commit changes only test files. Commits pass
identity through ``-c`` flags, so no git configuration is changed anywhere.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

_ENV_DROP = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")


@dataclass
class FakeRepo:
    root: Path
    frozen_commit: str = ""
    start_commit: str = ""

    def git(self, *args: str) -> str:
        env = {k: v for k, v in os.environ.items() if k not in _ENV_DROP}
        env["GIT_CONFIG_GLOBAL"] = os.devnull
        env["GIT_CONFIG_SYSTEM"] = os.devnull
        proc = subprocess.run(
            ["git", "-C", str(self.root), *args],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        return proc.stdout.strip()

    def write(self, rel: str, text: str = "x\n") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def commit_all(self, message: str) -> str:
        self.git("add", "-A")
        self.git(
            "-c", "user.name=t", "-c", "user.email=t@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-q", "-m", message,
        )
        return self.git("rev-parse", "HEAD")

    def status(self) -> str:
        return self.git("status", "--porcelain", "-uall")


def make_fake_repo(root: Path) -> FakeRepo:
    root.mkdir(parents=True, exist_ok=True)
    repo = FakeRepo(root)
    repo.git("init", "-q")
    repo.write("engine/core.py", "CORE = 1\n")
    repo.write("engine/methods/registry.py", "REG = 1\n")
    repo.write("evaluation/runner.py", "RUN = 1\n")
    repo.write("evaluation/configs/baseline.toml", "a = 1\n")
    repo.write("evaluation/results/r.csv", "a,b\n1,2\n")
    repo.write("tests/stage0/test_a.py", "def test_a():\n    pass\n")
    repo.write(".kiro/specs/s2-research-engine/tasks.md", "s2\n")
    repo.write("docs/paper/p.md", "paper\n")
    repo.frozen_commit = repo.commit_all("frozen")
    repo.write("tests/stage0/test_a.py", "def test_a():\n    assert True\n")
    repo.start_commit = repo.commit_all("start")
    return repo
