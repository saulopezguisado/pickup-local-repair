"""R5 freeze procedure: verify, snapshot, and write the post-C freeze record.

Run once, after the clean code commit C exists::

    python3 -m evaluation.s9.freeze_run --expect-v2-sha256 <hash>

The procedure refuses to write anything unless the path-scoped clean-tree
guard passes, approved v2 has the expected hash, the frozen v3 digests verify,
the v1/v2/addendum chain holds, and every hash named by v2 still matches its
file.  It then writes, under ``evaluation/results_v4`` (never overwriting):

* ``frozen_digests_verified.json``: the verification evidence;
* ``amendment_freeze_snapshot.json`` and ``amendment_recovery_snapshot.json``:
  byte-identical copies of approved v2 and the active recovery addendum;
* ``freeze_record.json``: written last, with ``code_git_commit=C``.

The freeze record's hash is never stored in itself, in v2, or here; it appears
only in later access/Manifest artifacts.  No confirmatory seed is touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from evaluation.s9 import paths as s9_paths
from evaluation.s9 import freeze_guard
from evaluation.s9.amendment_guard import (
    AMENDMENT_V2_FILENAME,
    CONFIRMATORY_ACCESS_FILENAME,
    FREEZE_RECORD_FILENAME,
    ROLLING_SELECTION_FILENAME,
    SPEC_DIR,
    _require_addendum_named_by_v2,
    assert_development_selection_matches,
    assert_rolling_selection_ready,
    assert_v2_allows_confirmation,
    load_v1,
    load_v2,
)
from evaluation.s9.config import sha256_file
from evaluation.s9.frozen_guard import (
    FROZEN_DIGESTS_PATH,
    PERMITTED_ADAPTER_CHANGES,
    load_frozen_digests,
    verify_frozen_digests,
)
from evaluation.s9.seed_guard import assert_disjoint_seed_sets

__all__ = [
    "CONFIRMATORY_CONFIGS",
    "FREEZE_EXTRA_METHOD_FILES",
    "FreezeProcedureError",
    "execute_freeze",
    "main",
]

#: New confirmatory configs hashed at freeze (v2's config map predates them).
CONFIRMATORY_CONFIGS: tuple[str, ...] = (
    "evaluation/configs/s9/s9_confirmatory_static.toml",
    "evaluation/configs/s9/s9_confirmatory_exact.toml",
)
#: Files whose hashes move at freeze and so are not in v2's maps.  They are
#: frozen in the record, not in v2.
FREEZE_EXTRA_METHOD_FILES: tuple[str, ...] = (
    "engine/methods/registry.py",
    "engine/methods/s9_pending_freeze.py",
)
_PENDING_MODULE = "engine.methods.s9_pending_freeze"
_FALLBACK_MODULE = "engine.methods.s9_b3_repair_fallback"


class FreezeProcedureError(RuntimeError):
    """A freeze precondition failed; nothing was written for it."""


def _sha(path: str) -> str:
    return sha256_file(s9_paths.REPO_ROOT / path)


def _check(
    checks: list[dict[str, Any]], name: str, passed: bool, evidence: Any
) -> None:
    checks.append({"check": name, "passed": bool(passed), "evidence": evidence})
    if not passed:
        raise FreezeProcedureError(f"freeze check failed: {name}: {evidence}")


def _pre_freeze_checks(
    *, expect_v2_sha256: str, repo: Path, spec_dir: Path, results_dir: Path
) -> tuple[list[dict[str, Any]], Any, Any, Any, str]:
    from evaluation.s9 import runner
    from engine.methods import registry

    checks: list[dict[str, Any]] = []
    freeze_guard.assert_clean_for_freeze(repo)
    commit = freeze_guard.git_head_commit(repo)
    _check(checks, "clean_tree_path_scoped_and_real_commit", True, {"code_git_commit": commit})

    v1 = load_v1(spec_dir=spec_dir)
    v2 = load_v2(spec_dir=spec_dir, v1_sha256=v1.sha256)
    assert_v2_allows_confirmation(v2.data)
    _check(
        checks,
        "v2_hash_equals_approved_hash",
        v2.sha256 == expect_v2_sha256,
        {"v2_sha256": v2.sha256, "expected": expect_v2_sha256},
    )
    _check(
        checks,
        "v1_v2_ancestry",
        v2.data.get("parent_amendment_sha256") == v1.sha256
        and v2.data.get("status") == "approved",
        {"v1_sha256": v1.sha256, "v2_parent_amendment_sha256": v2.data.get("parent_amendment_sha256")},
    )
    addendum = _require_addendum_named_by_v2(
        v2.data, v1_sha256=v1.sha256, spec_dir=spec_dir, refs=None
    )
    _check(
        checks,
        "active_addendum_path_hash_and_v2_reference",
        addendum.sha256 == v2.data["active_recovery_addendum_sha256"]
        and Path(v2.data["active_recovery_addendum_path"]).name == addendum.path.name,
        {"path": v2.data["active_recovery_addendum_path"], "sha256": addendum.sha256},
    )
    _check(
        checks,
        "development_to_final_id_mapping",
        dict(v2.data["development_to_final_id_map"])
        == {
            f"S9D-Recovery-{tail}": f"S9-Recovery-{tail}"
            for tail in (
                "Main", "no_recovery", "no_arrival_repair", "NER", "GR", "BLR",
                "LQ-Greedy", "CPSAT", "Rolling",
            )
        }
        and dict(addendum.data["development_to_final_id_map"])
        == dict(v2.data["development_to_final_id_map"]),
        dict(v2.data["development_to_final_id_map"]),
    )
    dev_targets = {
        method_id: registry._METHOD_TARGETS[method_id].replace("engine.methods.", "")
        for method_id in sorted(registry.S9_DEVELOPMENT_ONLY_IDS)
    }
    assert_development_selection_matches(addendum, registry_static_targets=dev_targets)
    record = v2.data["development_selection_record"]
    _check(
        checks,
        "development_selection_record_hash",
        _sha(record["path"]) == record["sha256"]
        == addendum.data["development_selection_record"]["sha256"],
        {"path": record["path"], "sha256": record["sha256"], "n_development_ids_checked": len(dev_targets)},
    )
    constants = runner._rolling_module_constants()
    artifact = assert_rolling_selection_ready(
        addendum,
        selection_path=repo / "evaluation" / "s9_development" / ROLLING_SELECTION_FILENAME,
        module_constants=constants,
    )
    rolling = v2.data["rolling_selection_artifact"]
    _check(
        checks,
        "rolling_selection_artifact_and_final_H_Delta",
        _sha(rolling["path"]) == rolling["sha256"]
        and artifact["selected_constants_sha256"] == rolling["selected_constants_sha256"]
        and constants
        == {
            "SELECTED_H_MINUTES": v2.data["final_competitor_parameters"]["S9-Recovery-Rolling"]["H_minutes"],
            "SELECTED_DELTA_MINUTES": v2.data["final_competitor_parameters"]["S9-Recovery-Rolling"]["Delta_minutes"],
        },
        {
            "path": rolling["path"],
            "sha256": rolling["sha256"],
            "selected_constants_sha256": rolling["selected_constants_sha256"],
            "module_constants": constants,
        },
    )
    _check(
        checks,
        "mechanism_runtime_ordered_pairs_match_addendum",
        all(
            [list(pair) for pair in v2.data["families"][family]["ordered_pairs"]]
            == [list(pair) for pair in addendum.data["families"][family]["ordered_pairs"]]
            for family in ("S9_RECOVERY_MECHANISM", "S9_RECOVERY_RUNTIME")
        ),
        {
            family: v2.data["families"][family]["ordered_pairs"]
            for family in ("S9_RECOVERY_MECHANISM", "S9_RECOVERY_RUNTIME")
        },
    )
    final_ids = list(registry.S9_RECOVERY_COMPETITOR_IDS)
    current = runner.competitor_method_code_hashes(final_ids)
    frozen = v2.data["competitor_method_code_hashes"]
    mismatches: dict[str, Any] = {}
    for method_id in final_ids:
        for module, expected in frozen[method_id].items():
            if module == _PENDING_MODULE:
                continue  # the registry target moves at freeze (disclosed in v2)
            if current[method_id].get(module) != expected:
                mismatches[f"{method_id}:{module}"] = current[method_id].get(module)
        # The registry target is now the selected fallback module; the pending
        # module stays in the reused-module list with an unchanged hash.
        if current[method_id].get(_FALLBACK_MODULE) != _sha(
            "engine/methods/s9_b3_repair_fallback.py"
        ):
            mismatches[f"{method_id}:target"] = "not moved to the selected fallback"
        if current[method_id].get(_PENDING_MODULE) != frozen[method_id][_PENDING_MODULE]:
            mismatches[f"{method_id}:{_PENDING_MODULE}"] = "pending module hash changed"
    _check(
        checks,
        "competitor_method_code_hashes",
        not mismatches
        and _sha("engine/methods/s9_recovery_competitors.py")
        == v2.data["method_code_hashes"]["engine/methods/s9_recovery_competitors.py"],
        {
            "mismatches": mismatches,
            "competitor_module_sha256": _sha("engine/methods/s9_recovery_competitors.py"),
            "pending_module_sha256_unchanged": _sha("engine/methods/s9_pending_freeze.py")
            == frozen[final_ids[0]][_PENDING_MODULE],
        },
    )
    _check(
        checks,
        "final_aliases_resolve_to_selected_target",
        all(
            registry._METHOD_TARGETS[m] == registry.S9_FROZEN_STATIC_TARGET
            for m in registry.S9_ALL_PENDING_FREEZE_IDS
        )
        and runner.resolved_method_id_for("S9-Static-Main") == "B3-repair",
        {
            "target": registry.S9_FROZEN_STATIC_TARGET,
            "resolved_method_id": runner.resolved_method_id_for("S9-Static-Main"),
        },
    )
    assert_disjoint_seed_sets()
    _check(
        checks,
        "no_prior_confirmatory_access",
        not (results_dir / CONFIRMATORY_ACCESS_FILENAME).exists()
        and not (results_dir / FREEZE_RECORD_FILENAME).exists()
        and not any((results_dir / "runs").glob("*")),
        {"results_dir": str(results_dir)},
    )
    return checks, v1, v2, addendum, commit


def execute_freeze(
    *,
    expect_v2_sha256: str,
    repo_root: str | Path | None = None,
    spec_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run every check, then write the four artifacts (never overwriting)."""
    repo = Path(repo_root) if repo_root is not None else s9_paths.REPO_ROOT
    spec = Path(spec_dir) if spec_dir is not None else SPEC_DIR
    results = Path(results_dir) if results_dir is not None else s9_paths.RESULTS_V4_DIR
    checks, v1, v2, addendum, commit = _pre_freeze_checks(
        expect_v2_sha256=expect_v2_sha256,
        repo=repo,
        spec_dir=spec,
        results_dir=results,
    )

    # Frozen v3 digests (the Simulator adapter is the only allowed change).
    baseline = load_frozen_digests(FROZEN_DIGESTS_PATH)
    verify_frozen_digests(
        FROZEN_DIGESTS_PATH,
        repo_root=repo,
        allowed_changed=tuple(sorted(PERMITTED_ADAPTER_CHANGES)),
    )
    _check(
        checks,
        "frozen_v3_digests",
        True,
        {
            "baseline_path": str(FROZEN_DIGESTS_PATH.relative_to(repo)),
            "baseline_sha256": sha256_file(FROZEN_DIGESTS_PATH),
            "n_files": len(baseline["files"]),
            "allowed_changed": sorted(PERMITTED_ADAPTER_CHANGES),
        },
    )

    # Hash maps: v2's maps plus the files whose hashes move at freeze.
    config_hashes = dict(v2.data["config_hashes"])
    for relative in CONFIRMATORY_CONFIGS:
        config_hashes[relative] = _sha(relative)
    method_hashes = dict(v2.data["method_code_hashes"])
    for relative in FREEZE_EXTRA_METHOD_FILES:
        method_hashes[relative] = _sha(relative)
    analysis_hashes = dict(v2.data["analysis_script_hashes"])
    probe = {
        "config_hashes": config_hashes,
        "method_code_hashes": method_hashes,
        "analysis_script_hashes": analysis_hashes,
    }
    freeze_guard.verify_frozen_code(probe, repo_root=repo, v2_data=v2.data)
    _check(
        checks,
        "config_method_analysis_hashes_current",
        True,
        {k: len(v) for k, v in probe.items()},
    )

    results.mkdir(parents=True, exist_ok=True)
    verified = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "code_git_commit": commit,
        "v1_sha256": v1.sha256,
        "v2_sha256": v2.sha256,
        "active_recovery_addendum_sha256": addendum.sha256,
        "checks": checks,
        "all_passed": all(item["passed"] for item in checks),
    }
    verified_path = s9_paths.atomic_write_json(
        results / "frozen_digests_verified.json",
        verified,
        role="confirmatory",
        confirmatory_root=results,
        overwrite=False,
    )
    # Byte-identical snapshots: their SHA-256 equals the source file's.
    snapshots = {}
    for name, source in (
        ("amendment_freeze_snapshot.json", v2.path),
        ("amendment_recovery_snapshot.json", addendum.path),
    ):
        text = Path(source).read_bytes().decode("utf-8")
        target = s9_paths.atomic_write_text(
            results / name,
            text,
            role="confirmatory",
            confirmatory_root=results,
            overwrite=False,
        )
        if sha256_file(target) != sha256_file(source):
            raise FreezeProcedureError(f"snapshot {name} is not byte-identical")
        snapshots[name] = sha256_file(target)

    selection_path = str(v2.data["selection_path"])
    primary_family = dict(v1.data["primary_family"])
    primary_family.update(
        {
            "family_id": str(v2.data["fallback_family_id"]),
            "selection_path": selection_path,
            "selected_method_id": v2.data["selected_method_id"],
            "comparison": "S9-Static-Main (resolved to B3-repair) minus Proposed",
            "orientation": "method_minus_comparator",
            "primary_comparisons": [
                {
                    "config_id": config_id,
                    "method": "S9-Static-Main",
                    "resolved_method": "S9-B3-repair",
                    "comparator": "Proposed",
                    "metric": "formation_rate",
                }
                for config_id in primary_family["configs"]
            ],
            "improvement_over_B3_repair_claimed": False,
        }
    )
    exact_grid = {
        "sizes": v1.data["exact_sizes"],
        "config_ids": [f"S9C_EXACT_{size}" for size in v1.data["exact_sizes"]],
        "seeds": v1.data["confirmatory_seeds"],
        "keep_rule": v1.data["exact_keep_rule"],
        "status_rule": v1.data["exact_status_rule"],
        "config_path": CONFIRMATORY_CONFIGS[1],
        "methods": ["B5", "Proposed", "S9-Static-Main"],
    }
    recovery_plan = {
        "v1_recovery_plan": v1.data["recovery_plan"],
        "active_recovery_addendum_path": v2.data["active_recovery_addendum_path"],
        "active_recovery_addendum_sha256": addendum.sha256,
        "recovery_config_path": "evaluation/configs/s9/s9_recovery_final.toml",
        "recovery_time_zero_static_id": v2.data["recovery_time_zero_static_id"],
        "recovery_time_zero_resolved_method_id": v2.data["recovery_time_zero_resolved_method_id"],
        "recovery_start_rule": v2.data["recovery_start_rule"],
        "final_competitor_parameters": v2.data["final_competitor_parameters"],
        "families": v2.data["families"],
        "recovery_seeds": v1.data["recovery_seeds"],
    }
    success_rule = {
        "v1_success_rule": v1.data["success_rule"],
        "selection_path": selection_path,
        "fallback_note": (
            "Fallback tests S9-Static-Main (resolved to B3-repair) minus "
            "Proposed; it never claims improvement over B3-repair itself."
        ),
    }
    extra = {
        "selection_path": selection_path,
        "rolling_selection_artifact": dict(v2.data["rolling_selection_artifact"]),
        "development_selection_record": dict(v2.data["development_selection_record"]),
        "active_recovery_addendum": {
            "path": v2.data["active_recovery_addendum_path"],
            "sha256": addendum.sha256,
        },
        "amendment_ancestor_sha256": v1.sha256,
        "snapshots_sha256": snapshots,
        "recovery_time_zero_static_id": v2.data["recovery_time_zero_static_id"],
        "recovery_time_zero_resolved_method_id": v2.data["recovery_time_zero_resolved_method_id"],
    }
    record_path = freeze_guard.write_freeze_record(
        selected_method_id=str(v2.data["selected_method_id"]),
        pseudocode_version=(
            "s9-v1; fallback path: unchanged v3 B3-repair logic exposed by "
            "engine.methods.s9_b3_repair_fallback.match, no new S9 pseudocode"
        ),
        config_hashes=config_hashes,
        method_code_hashes=method_hashes,
        analysis_script_hashes=analysis_hashes,
        exact_grid=exact_grid,
        primary_family=primary_family,
        success_rule=success_rule,
        recovery_plan=recovery_plan,
        first_confirmatory_access_date=datetime.now(timezone.utc).date().isoformat(),
        spec_dir=spec,
        results_dir=results,
        repo_root=repo,
        extra_fields=extra,
    )
    return {
        "freeze_record_path": str(record_path),
        "freeze_record_sha256": sha256_file(record_path),
        "frozen_digests_verified_path": str(verified_path),
        "snapshots": snapshots,
        "code_git_commit": commit,
        "v2_sha256": v2.sha256,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S9 R5 freeze procedure")
    parser.add_argument("--expect-v2-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = execute_freeze(expect_v2_sha256=args.expect_v2_sha256)
    except Exception as exc:  # fail closed and report
        print(f"FREEZE REFUSED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
