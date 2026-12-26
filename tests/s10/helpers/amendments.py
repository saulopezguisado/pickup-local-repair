"""Valid and mutated V1 and V2 dictionaries (design P8)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from evaluation.s10 import constants as C
from evaluation.s10.guards import amendments as am

APPROVER = am.APPROVER_D16


def valid_v1() -> dict[str, Any]:
    return {
        "status": "approved",
        "approved_by": APPROVER,
        "approval_date": "2026-12-10",
        "parent_amendment_sha256": dict(am.S9_PARENT_SHA256),
        "cells": {c: {} for c in C.CELL_IDS},
        "methods_by_cell": {c: list(C.S10_METHOD_SET) for c in C.CELL_IDS},
        "seeds": {"final": [1700, 1899]},
        "metrics": ["formation_rate"],
        "cell_families": {"F1": list(C.CELL_IDS[:3])},
        "reliability_threshold": 168,
        "evidence_labels": ["exploratory"],
        "counter_definitions": {"c1": "count of x, unit: players"},
        "placement": {"sd_mi": 0.5},
        "arrivals": {"horizon_min": 120},
        "output_roots": ["evaluation/s10_development", "evaluation/results_v5"],
        "worker_model": "fresh_process_per_replication",
        "default_timeout_s": 300,
    }


def successor_of(prev: dict[str, Any], prev_sha: str, **changes: Any) -> dict[str, Any]:
    data = copy.deepcopy(prev)
    data["previous_v1_sha256"] = prev_sha
    data["reason"] = "clarify a Counter unit"
    data["performance_independent"] = True
    data["counter_definitions"] = {"c1": "count of x, unit: players", "c2": "added"}
    data.update(changes)
    return data


def write_json(path: Path, data: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def make_run(dev_root: Path, run_id: str, status: str = "complete") -> None:
    write_json(dev_root / "runs" / run_id / "run.json", {"status": status, "run_id": run_id})


def valid_v2(v1_sha: str, repo_root: Path, dev_root: Path) -> dict[str, Any]:
    """A V2 that passes ``validate_v2``; creates its run folders and development file."""
    for run_id in ("smoke1", "pilotA", "pilotB", "diag1", "repro1"):
        make_run(dev_root, run_id)
    dev_file = dev_root / "runs" / "smoke1" / "timing.csv"
    dev_file.write_text("a,b\n1,2\n", encoding="utf-8")
    rel = dev_file.resolve().relative_to(repo_root.resolve()).as_posix()
    return {
        "status": "approved",
        "approved_by": APPROVER,
        "approval_date": "2026-12-11",
        "v1_sha256": v1_sha,
        "decisions_d1_d12": "recorded",
        "smoke_run_id": "smoke1",
        "pilot_run_ids": {"A": "pilotA", "B": "pilotB"},
        "diagnostic_run_id": "diag1",
        "repro_run_id": "repro1",
        "identity_result": "pass",
        "repro_result": "pass",
        "timeouts_by_cell": {c: 300 for c in C.CELL_IDS},
        "n_final_run_seeds_by_cell": {c: 200 for c in C.CELL_IDS},
        "extension_seeds_by_cell": {},
        "development_file_sha256": {rel: hashlib.sha256(dev_file.read_bytes()).hexdigest()},
        "git_status_at_freeze_request": "",
    }
