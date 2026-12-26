"""Build S10_Amendment_V1 from the code constants (task 13; R16.1, R12.4, R21.1, R6.19, R3.1, R3.6).

``python -m evaluation.s10.amendment_builder v1`` writes ``amendment_s10_v1.json`` in the spec folder.
It refuses to overwrite an existing file (V1 is immutable once written, R16.3). Every content key is
computed from the code, so V1 and the code cannot disagree; ``tests/s10/test_v1_matches_code.py``
rebuilds those keys and compares them with the committed file.

``v2`` (task 16) builds S10_Amendment_V2 from the development run folders; it refuses to overwrite.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from evaluation.s10 import constants as C
from evaluation.s10 import config as s10_config
from evaluation.s10.guards import amendments as am

__all__ = [
    "V1_APPROVAL_DATE",
    "build_v1",
    "build_v2",
    "content_keys",
    "extension_fields_for_v2",
    "write_v1",
    "write_v2",
    "main",
]

#: Date of the CTO decision under D16 (the delegation date is the same day).
V1_APPROVAL_DATE = "2026-12-10"
D1_APPROVAL_DATE = "2026-12-09"
STATS_CONFIG_REL = "evaluation/configs/s9/stats.toml"
BASELINE_CONFIG_REL = "evaluation/configs/baseline.toml"

#: Keys computed from the code; the matching test compares exactly these.
CONTENT_KEYS: tuple[str, ...] = (
    "parent_amendment_sha256",
    "cells",
    "methods_by_cell",
    "seeds",
    "metrics",
    "cell_families",
    "reliability_threshold",
    "evidence_labels",
    "counter_definitions",
    "placement",
    "arrivals",
    "output_roots",
    "reading_rules",
    "default_timeout_s",
    "stats_config_path",
    "stats_config_sha256",
    "baseline_config_path",
    "baseline_config_sha256",
    "worker_model",
    "loop_order",
    "frozen_commit",
    "start_commit",
    "d1_approval",
)


def _sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cells() -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    import tomllib

    specs = s10_config.load_cells("smoke", development_root=Path("/nonexistent-s10-dev-root"))
    with (s10_config.CONFIG_DIR / "cells.toml").open("rb") as fh:
        overrides = {str(c["config_id"]): c for c in tomllib.load(fh)["cells"]}
    cells: list[dict[str, Any]] = []
    methods_by_cell: dict[str, list[str]] = {}
    for spec in specs:
        raw = overrides[spec.config_id]
        cells.append(
            {
                "config_id": spec.config_id,
                "factor": spec.factor,
                "overrides": {
                    k: raw[k] for k in ("scenario", "config", "sim") if k in raw
                },
                "field_count": spec.field_count,
                "placement_mode": spec.placement_mode,
                "arrival_mode": spec.arrival_mode,
                "is_gamma_cell": spec.is_gamma_cell,
                "resolved_table_sha256": spec.resolved_table_sha256,
            }
        )
        methods_by_cell[spec.config_id] = list(spec.methods)
    assert tuple(c["config_id"] for c in cells) == C.CELL_IDS
    return cells, methods_by_cell


def content_keys(repo_root: Path = C.REPO_ROOT) -> dict[str, Any]:
    """Every V1 value derived from code. No performance value enters here."""
    from evaluation.s10 import arrivals, placement
    from evaluation.s10.analysis import baseline_change, extension, rules
    from evaluation.s10.observer import COUNTER_DEFINITIONS
    from evaluation.s10.outputs import EVIDENCE_LABELS

    cells, methods_by_cell = _cells()
    stats_path = repo_root / STATS_CONFIG_REL
    base_path = repo_root / BASELINE_CONFIG_REL
    rules_text = dict(rules.READING_RULES)
    return {
        "parent_amendment_sha256": dict(am.S9_PARENT_SHA256),
        "cells": cells,
        "methods_by_cell": methods_by_cell,
        "seeds": {
            "smoke": [C.SMOKE_SEEDS[0], C.SMOKE_SEEDS[-1]],
            "diagnostic": [C.DIAGNOSTIC_SEEDS[0], C.DIAGNOSTIC_SEEDS[-1]],
            "pilot": [C.PILOT_SEEDS[0], C.PILOT_SEEDS[-1]],
            "final": [C.FINAL_SEEDS[0], C.FINAL_SEEDS[-1]],
            "extension_range": list(C.EXTENSION_SEED_RANGE),
            "repro": [C.REPRO_SEEDS[0], C.REPRO_SEEDS[-1]],
            "bounds": "inclusive",
            "protected": [list(r) for r in C.PROTECTED_SEED_RANGES],
            "fixture": list(C.FIXTURE_SEED_RANGE),
        },
        "metrics": {
            "primary": "recovery_rate",
            "change_from_baseline": list(baseline_change.CHANGE_METRICS),
            "reading_rule_inputs": ["recovery_rate", "churn_total", "runtime_s", "lost_games", "restored_games"],
            "definitions": "evaluation.s9 and engine.metrics.dynamic_metrics, unchanged (R10.1)",
        },
        "cell_families": {
            "non_gamma_cell": "LR minus each other method of S10_Method_Set on recovery_rate, paired by seed on Paired_Defined_Seeds (7 pairs)",
            "gamma_cell": "LR minus SG on recovery_rate, paired by seed on Paired_Defined_Seeds (1 pair)",
            "holm": "within each Cell_Family only; no correction across Cells",
            "lr": C.METHOD_LR,
            "gamma_cells": list(C.GAMMA_CELLS),
        },
        "reliability_threshold": {
            "defined_seeds_required": extension.THRESHOLD_DEFINED,
            "final_seeds": len(C.FINAL_SEEDS),
            "final_seed_range": [C.FINAL_SEEDS[0], C.FINAL_SEEDS[-1]],
            "extension_rule": {
                "margin_z": extension.MARGIN_Z,
                "step": extension.STEP_N,
                "base_n": extension.BASE_N,
                "max_n": extension.MAX_N,
                "q": "lowest, over the methods of the Cell_Family, of the share of Pilot_Seeds with lost_games > 0",
                "none_when_unreachable": True,
            },
        },
        "evidence_labels": sorted(EVIDENCE_LABELS),
        "counter_definitions": json.loads(json.dumps(COUNTER_DEFINITIONS)),
        "placement": {
            "modes": list(s10_config.PLACEMENT_MODES),
            "field_sd_mi": placement.FIELD_SD_MI,
            "stream_tag": C.PLACEMENT_STREAM_TAG,
            "stream_tag_hex": hex(C.PLACEMENT_STREAM_TAG),
            "rejection_rounds": 1000,
            "rejection_failure_prefix": placement.REJECTION_FAILURE_PREFIX,
            "max_fields": s10_config.MAX_FIELDS,
        },
        "arrivals": {
            "modes": list(s10_config.ARRIVAL_MODES),
            "peak_window_min": arrivals.PEAK_WINDOW_MIN,
            "burst_mean": arrivals.BURST_MEAN,
            "burst_spread_min": arrivals.BURST_SPREAD_MIN,
            "stream_tag": C.ARRIVAL_STREAM_TAG,
            "stream_tag_hex": hex(C.ARRIVAL_STREAM_TAG),
            "builder_names": dict(arrivals.BUILDER_NAMES),
        },
        "output_roots": {
            "development": C.DEVELOPMENT_ROOT_REL,
            "results": C.RESULTS_ROOT_REL,
            "configs": C.CONFIGS_REL,
            "tests": "tests/s10",
        },
        "reading_rules": {
            "text": rules_text,
            "sha256": _sha256_text(json.dumps(rules_text, sort_keys=True, separators=(",", ":"))),
        },
        "default_timeout_s": s10_config.DEFAULT_TIMEOUT_S,
        "stats_config_path": STATS_CONFIG_REL,
        "stats_config_sha256": am.sha256_path(stats_path),
        "baseline_config_path": BASELINE_CONFIG_REL,
        "baseline_config_sha256": am.sha256_path(base_path),
        "worker_model": "fresh_process_per_replication",
        "loop_order": "cell, then seed, then method in the order B1, B2, B3, B4, LR, SG, LQ-Greedy, Rolling",
        "frozen_commit": C.FROZEN_COMMIT,
        "start_commit": C.START_COMMIT,
        "d1_approval": {
            "date": D1_APPROVAL_DATE,
            "text": "The 168-of-200 rule stays the label of every Cell on Final_Seeds; the extension analysis of 12.12 to 12.16 is added for Cells the pilot projects to miss it.",
        },
    }


def build_v1(repo_root: Path = C.REPO_ROOT) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema": "s10_amendment_v1",
        "version": "v1",
        "status": "approved",
        "approved_by": am.APPROVER_D16,
        "approval_date": V1_APPROVAL_DATE,
    }
    data.update(content_keys(repo_root))
    am.validate_v1_data(data)
    return data


def write_v1(path: Path | None = None) -> tuple[Path, str]:
    target = Path(path) if path is not None else C.REPO_ROOT / C.AMENDMENT_V1_REL
    if target.exists():
        raise FileExistsError(f"V1 exists and is immutable (R16.3): {target}")
    data = build_v1()
    payload = (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return target, am.sha256_bytes(payload)


# --------------------------------------------------------------------------- V2 (task 16)

#: Gate wall time measured in task 13 (S10_STATUS.md, not hashed); two gate runs are planned (R8.8).
GATE_TIME_S_TASK13 = 831.84
EXCLUDED_LOGS = frozenset({"decision_log.md", "S10_STATUS.md", "development_log.jsonl"})
NONE_OUT_OF_REACH = "none, threshold out of reach"
NONE_MET_AT_200 = "none, projected threshold met at 200"


def extension_fields_for_v2(shares: Any, sizes: Any) -> dict[str, Any]:
    """R12.7, R12.12, R12.13: q, N and Extension_Seeds per Cell, with lists only.

    ``extension_seeds_by_cell`` and ``n_final_run_seeds_by_cell`` carry every Cell (a list, empty when none);
    the text reasons go to ``extension_note_by_cell``. N is recomputed from q by the pre-registered rule and
    must equal the pilot file's N, so a hand edit of the CSV cannot enter V2.
    """
    from evaluation.s10.analysis import extension
    from evaluation.s10.guards.seeds import extension_seeds_for

    fields = extension.v2_extension_fields(shares, sizes)
    n_by_cell: dict[str, int] = {}
    ext_by_cell: dict[str, list[int]] = {}
    notes: dict[str, str] = {}
    for rec in sizes.to_dict(orient="records"):
        cell = str(rec["config_id"])
        q = float(rec["q"])
        plan = extension.extension_plan(q)
        n = int(rec["n_final_run_seeds"])
        if plan.n_total != n:
            raise ValueError(f"{cell}: N in the pilot file ({n}) differs from the rule applied to q={q} ({plan.n_total})")
        n_by_cell[cell] = n
        ext_by_cell[cell] = [int(s) for s in extension_seeds_for(n)] if n > extension.BASE_N else []
        if ext_by_cell[cell]:
            notes[cell] = f"{ext_by_cell[cell][0]} to {ext_by_cell[cell][-1]} (N={n}, q={q:.4f}); {rec['reason']}"
        elif bool(rec["reachable"]):
            notes[cell] = f"{NONE_MET_AT_200} (q={q:.4f})"
        else:
            notes[cell] = f"{NONE_OUT_OF_REACH} (q={q:.4f}); {rec['reason']}"
    fields["n_final_run_seeds_by_cell"] = {c: n_by_cell[c] for c in C.CELL_IDS}
    fields["extension_seeds_by_cell"] = {c: ext_by_cell[c] for c in C.CELL_IDS}
    fields["extension_note_by_cell"] = {c: notes[c] for c in C.CELL_IDS}
    fields["q_by_cell"] = {c: fields["q_by_cell"][c] for c in C.CELL_IDS}
    return fields


def _decisions_d1_to_d16(repo_root: Path) -> dict[str, str]:
    import re

    text = (repo_root / ".kiro/specs/s10-robustness-v5/requirements.md").read_text(encoding="utf-8")
    out: dict[str, str] = {}
    for m in re.finditer(r"^\*\*(D\d+)\. ([^*]+?)\*\*", text, flags=re.M):
        out[m.group(1)] = m.group(2).strip()
    expected = [f"D{i}" for i in range(1, 17)]
    if sorted(out, key=lambda k: int(k[1:])) != expected:
        raise ValueError(f"requirements.md does not list D1 to D16 as expected: {sorted(out)}")
    return {k: out[k] for k in expected}


def _csv_rows(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _kv(path: Path) -> dict[str, str]:
    return {r["item"]: r["value"] for r in _csv_rows(path)}


def _timing_block(smoke_dir: Path, pilot_dir: Path, ext: dict[str, list[int]]) -> dict[str, Any]:
    """R8.8: measured timing and a projection for 200 + extension seeds, labelled estimate."""

    def total(run_dir: Path) -> dict[str, Any]:
        rows = _csv_rows(run_dir / "analysis" / "s10_projection.csv")
        t = next(r for r in rows if r["component"] == "TOTAL")
        return {
            "planned_replications_incl_reference": int(t["planned_replications"]),
            "projected_mean_s": float(t["projected_mean_s"]),
            "projected_worst_s": float(t["projected_worst_s"]),
            "status": t["status"],
            "source_file": (run_dir / "analysis" / "s10_projection.csv").relative_to(C.REPO_ROOT).as_posix(),
        }

    def addon(run_dir: Path) -> dict[str, float]:
        rows = _csv_rows(run_dir / "analysis" / "s10_projection.csv")
        mean = worst = 0.0
        reps = 0
        for cell, seeds in ext.items():
            if not seeds:
                continue
            for r in rows:
                if r["config_id"] != cell or r["component"] not in ("replication_wall", "reference_wall"):
                    continue
                mean += float(r["mean_measured_s"]) * len(seeds)
                worst += float(r["max_measured_s"]) * len(seeds)
                reps += len(seeds) if r["component"] == "replication_wall" else 0
        return {"mean_s": mean, "worst_s": worst, "extension_replications": reps}

    block: dict[str, Any] = {"label": "estimate"}
    for name, run_dir in (("smoke", smoke_dir), ("pilot_a", pilot_dir)):
        base, add = total(run_dir), addon(run_dir)
        block[name] = {
            "base_200_seeds": base,
            "extension_addon": add,
            "gate_time_s_two_runs": 2 * GATE_TIME_S_TASK13,
            "total_mean_s": base["projected_mean_s"] + add["mean_s"] + 2 * GATE_TIME_S_TASK13,
            "total_worst_s": base["projected_worst_s"] + add["worst_s"] + 2 * GATE_TIME_S_TASK13,
        }
    block["notes"] = (
        "Estimates. The base total is the TOTAL row of s10_projection.csv (200 seeds per Cell); it excludes the "
        "Shadow_Pass wall time (not supplied) and the gate time. The gate time is two runs of the 831.84 s measured "
        "in task 13. The extension add-on is the measured per-Replication mean (maximum for the worst case) of the "
        "Cell times its Extension_Seeds. Planned Replications: 30,000 on Final_Seeds plus 8 methods times the "
        "Extension_Seeds."
    )
    block["hardware"] = json.loads(
        next((smoke_dir / "raw").glob("*.manifest.json")).read_text(encoding="utf-8")
    ).get("hardware")
    return block


#: Post-pilot design decisions (R15.5): dated, each with a reason that does not depend on relative method performance.
POST_PILOT_DECISIONS: list[dict[str, str]] = [
    {
        "id": "T15-D1",
        "date": "2026-12-10",
        "decision": "Per-Cell timeout 900 s for S10_N2000G40, every method (R8.9).",
        "reason": "Fixed rule 8.9 on a measured time: one Rolling Replication took 212.96 s in pilot A run 1 (above 150 s). Applies to all methods of the Cell equally.",
    },
    {
        "id": "T15-D3",
        "date": "2026-12-10",
        "decision": "Smoke and pilot A rerun under new run ids after the timeout change; smoke-2 and pilotA-2 are the evidence.",
        "reason": "Task 15 requires a full rerun after a timeout change; not a failed attempt.",
    },
    {
        "id": "T15-D4",
        "date": "2026-12-12",
        "decision": "Identity test passes; one Rolling difference (seed 1316, S10_N2000G40) with differing solver traces is disclosed, not blocking (R9.19).",
        "reason": "Fixed rule 9.15/9.19: only Core_Method_Set differences or Rolling differences with identical traces block.",
    },
    {
        "id": "T15-D5",
        "date": "2026-12-12",
        "decision": "q, N and Extension_Seeds per Cell taken from pilot A run 2 by the rule of R12.12 and R12.13.",
        "reason": "Fixed arithmetic rule on the lowest share of Pilot_Seeds with a Lost_Game over the Cell_Family methods; estimate-based.",
    },
    {
        "id": "T15-D6",
        "date": "2026-12-12",
        "decision": "Diagnostic evidence is run s10d-20261212T011000Z-diag-2 (module evaluation.s10.diagnostic); diag-1 (runner diagnostic) is not evidence.",
        "reason": "diag-1 ran the generic S10 loop and produced no diagnostic tables; chosen by the command, not by any result.",
    },
    {
        "id": "T15-D7",
        "date": "2026-12-12",
        "decision": "Reproduction check s10d-20261212T004500Z-repro-1 accepted: no difference in 5,530 compared cells.",
        "reason": "Fixed rule 20.6.",
    },
    {
        "id": "T16-D1",
        "date": "2026-12-12",
        "decision": "extension_seeds_by_cell and n_final_run_seeds_by_cell are both written for all 21 Cells, as lists and integers; text reasons are in extension_note_by_cell.",
        "reason": "guards/amendments.py requires a list per Cell (T8-D8); a string would be refused. Carries no performance information.",
    },
]


def _dev_file_hashes(dev_root: Path, run_ids: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    paths: list[Path] = [dev_root / "cell_timeouts.json"]
    for rid in run_ids:
        paths += sorted(p for p in (dev_root / "runs" / rid).rglob("*") if p.is_file())
    paths += sorted(p for p in (dev_root / "codechecks").rglob("*") if p.is_file())
    for p in paths:
        if p.name in EXCLUDED_LOGS or p.name == ".DS_Store":
            continue
        out[p.relative_to(C.REPO_ROOT).as_posix()] = am.sha256_path(p)
    return out


def _git_status_record(repo_root: Path) -> dict[str, Any]:
    import subprocess
    from datetime import datetime, timezone

    proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"], capture_output=True, text=True, check=True
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    tracked = sorted(ln[3:] for ln in lines if not ln.startswith("??"))
    return {
        "command": "git status --porcelain",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "lines": lines,
        "modified_tracked_files": tracked,
        "note": "Tracked files under .kiro/specs/s10-robustness-v5/ are the task checkboxes; untracked paths are not guarded roots or are ignored output roots.",
    }


def build_v2(
    *,
    smoke_run_id: str,
    pilot_a_run_id: str,
    pilot_b_run_id: str,
    diagnostic_run_id: str,
    repro_run_id: str,
    repo_root: Path = C.REPO_ROOT,
    development_root: Path = C.DEVELOPMENT_ROOT,
) -> dict[str, Any]:
    from datetime import datetime, timezone

    import pandas as pd

    from evaluation.s10.guards.freeze import s10_file_hashes

    dev = Path(development_root)
    runs = dev / "runs"
    state = am.check_v1(Path(repo_root) / C.SPEC_DIR_REL, Path(repo_root) / C.V1_LOCK_REL)
    pilot_dir = runs / pilot_a_run_id
    fields = extension_fields_for_v2(
        pd.read_csv(pilot_dir / "analysis" / "s10_pilot_shares.csv"),
        pd.read_csv(pilot_dir / "analysis" / "s10_extension_sizes.csv"),
    )
    raw_timeouts = json.loads((dev / "cell_timeouts.json").read_text(encoding="utf-8"))
    unknown = sorted(set(raw_timeouts) - set(C.CELL_IDS))
    if unknown:
        raise ValueError(f"cell_timeouts.json names unknown Cell(s): {unknown}")
    timeouts = {c: float(raw_timeouts.get(c, s10_config.DEFAULT_TIMEOUT_S)) for c in C.CELL_IDS}

    ident = _kv(pilot_dir / "analysis" / "identity_verdict.csv")
    repro = _kv(runs / repro_run_id / "analysis" / "repro_verdict.csv")
    groups = s10_file_hashes(repo_root)
    status = _git_status_record(Path(repo_root))
    run_ids = [smoke_run_id, pilot_a_run_id, pilot_b_run_id, diagnostic_run_id, repro_run_id]

    data: dict[str, Any] = {
        "amendment_schema": "s10_amendment_v2",
        "amendment_version": "v2",
        "status": "approved",
        "approved_by": am.APPROVER_D16,
        "approval_date": datetime.now(timezone.utc).date().isoformat(),
        "v1_sha256": state.first_sha256,
        "v1_chain_head_sha256": state.head_sha256,
        "v1_chain_files": [e["file"] for e in state.full_chain],
        "decisions_d1_to_d16": _decisions_d1_to_d16(Path(repo_root)),
        "post_pilot_decisions": POST_PILOT_DECISIONS,
        "smoke_run_id": smoke_run_id,
        "pilot_run_ids": {"A": pilot_a_run_id, "B": pilot_b_run_id},
        "diagnostic_run_id": diagnostic_run_id,
        "repro_run_id": repro_run_id,
        "superseded_development_runs": {
            "s10d-20261210T165804Z-smoke-1": "superseded by smoke-2 after the 8.9 timeout change",
            "s10d-20261210T173000Z-pilotA-1": "superseded by pilotA-2; kept as the evidence of the 8.9 trigger",
            "s10d-20261212T000200Z-diag-1": "not diagnostic evidence (runner diagnostic ran the generic loop)",
        },
        "timeouts_by_cell": timeouts,
        "timeouts_note": "300 s everywhere except S10_N2000G40 at 900 s for every method (R8.9, T15-D1).",
        "timing": _timing_block(runs / smoke_run_id, pilot_dir, fields["extension_seeds_by_cell"]),
        "identity_result": {
            "result": ident["verdict"],
            "run_a": pilot_a_run_id,
            "run_b": pilot_b_run_id,
            "n_compared": int(ident["n_compared"]),
            "core_rows": int(ident["n_core_rows"]),
            "core_different": int(ident["n_core_different"]),
            "rolling_rows": int(ident["n_rolling_rows"]),
            "rolling_different": int(ident["n_rolling_different"]),
            "rolling_different_traces_differ": int(ident["n_rolling_different_traces_differ"]),
            "rolling_different_traces_identical": int(ident["n_rolling_different_traces_identical"]),
            "disclosure": "One Rolling difference (S10_N2000G40, seed 1316) with differing solver traces; disclosed, not blocking (R9.19).",
            "attempts_used": "1 of 3",
        },
        "repro_result": repro["verdict"],
        "repro_detail": {"run_id": repro_run_id, "expected_replications": int(repro["expected_replications"]), "attempts_used": "1 of 3"},
        "s10_code_sha256": groups["code"],
        "config_sha256": groups["configs"],
        "analysis_script_sha256": groups["analysis"],
        "frozen_parent_digests_file_sha256": am.sha256_path(Path(repo_root) / C.FROZEN_DIGESTS_REL),
        "git_status_at_freeze_request": status,
        "development_file_sha256": _dev_file_hashes(dev, run_ids),
        "development_files_excluded": sorted(EXCLUDED_LOGS),
        "label": "development numbers (smoke, pilot, diagnostic) and estimates; none is evidence for a final Cell",
    }
    data.update(fields)
    return data


def write_v2(path: Path | None = None, **kwargs: Any) -> tuple[Path, str]:
    target = Path(path) if path is not None else C.REPO_ROOT / C.AMENDMENT_V2_REL
    if target.exists():
        raise FileExistsError(f"V2 exists and is immutable (R16.3): {target}")
    data = build_v2(**kwargs)
    payload = (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    try:
        state = am.check_v1(target.parent, C.REPO_ROOT / C.V1_LOCK_REL)
        v2, _ = am.load_v2(target.parent)
        am.validate_v2(v2, state)
    except Exception:
        target.unlink()  # never leave an invalid V2 behind
        raise
    return target, am.sha256_bytes(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evaluation.s10.amendment_builder")
    parser.add_argument("mode", choices=["v1", "v2"])
    parser.add_argument("--smoke-run-id")
    parser.add_argument("--pilot-a-run-id")
    parser.add_argument("--pilot-b-run-id")
    parser.add_argument("--diagnostic-run-id")
    parser.add_argument("--repro-run-id")
    args = parser.parse_args(argv)
    if args.mode == "v2":
        ids = {
            "smoke_run_id": args.smoke_run_id,
            "pilot_a_run_id": args.pilot_a_run_id,
            "pilot_b_run_id": args.pilot_b_run_id,
            "diagnostic_run_id": args.diagnostic_run_id,
            "repro_run_id": args.repro_run_id,
        }
        if not all(ids.values()):
            print("v2 needs --smoke-run-id --pilot-a-run-id --pilot-b-run-id --diagnostic-run-id --repro-run-id", file=sys.stderr)
            return 2
        path, digest = write_v2(**ids)
        print(f"wrote {path}\nsha256 {digest}")
        return 0
    path, digest = write_v1()
    print(f"wrote {path}\nsha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
