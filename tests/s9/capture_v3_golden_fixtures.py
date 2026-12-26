"""Capture pre-change v3 golden fixtures for the S9 adapter regression (task 1).

This command records, for every one of the 16 public v3 method ids:

* the ordered ``MatchResult.raw`` assignment on each fixed instance, with the
  same static-ablation Config flags the v3 Experiment_Runner applies;
* the :class:`evaluation.simulator.SimRun` event log and final assignment on the
  same fixed instances, excluding runtime-only fields.

It also stores the ordered 16-id ``METHOD_IDS`` tuple and the v3 subset of the
``_METHOD_TARGETS`` resolution map in ``v3_registry.json``. The companion
``v3_baseline.manifest.json`` records the canonical serialization, excluded
runtime fields, fixed-instance definitions, package/config context, generator
command, source commit, and a SHA-256 for every fixture file.

Provenance guard
----------------
Capture is a precondition, not a post-change reconstruction. The command refuses
to run unless ``--source-commit`` resolves to the current ``HEAD`` and the
tracked ``engine/`` and ``evaluation/`` trees (plus any untracked files there)
match that commit. It also refuses to overwrite an existing fixture set captured
from a different commit. After the S9 registry or Simulator edit, these fixtures
must not be regenerated; an intended v3 behavior change requires Saul's new
protocol decision and a new baseline.

Usage
-----
``python3 -m tests.s9.capture_v3_golden_fixtures --source-commit <pre-S9-commit>``

Add ``--verify-only`` to re-check an existing fixture set without writing.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import platform
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from engine import Config, Instance, METHOD_IDS, get_method
from engine.methods.registry import _METHOD_TARGETS
from engine.serialization import dumps as dump_instance
from evaluation import generator as gen
from evaluation import simulator as sim
from evaluation.runner import _STATIC_ABLATION_FLAG

SCHEMA_VERSION = 1
FIXTURE_KIND = "v3_golden_baseline"

_TESTS_S9_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_S9_DIR.parents[1]
_FIXTURE_DIR = _TESTS_S9_DIR / "fixtures"
_EVENT_DIR = _FIXTURE_DIR / "v3_event_logs"
_RAW_DIR = _FIXTURE_DIR / "v3_raw_assignments"
_REGISTRY_PATH = _FIXTURE_DIR / "v3_registry.json"
_MANIFEST_PATH = _FIXTURE_DIR / "v3_baseline.manifest.json"

_GENERATOR_MODULE = "tests.s9.capture_v3_golden_fixtures"
_CHECKED_SOURCE_PATHS = ("engine", "evaluation")
_PACKAGE_NAMES = (
    "ortools",
    "numpy",
    "simpy",
    "scipy",
    "statsmodels",
    "pandas",
    "matplotlib",
    "pytest",
    "hypothesis",
    "python-dotenv",
    "osmium",
    "shapely",
    "pyshp",
)

# Runtime-only fields that are deliberately not serialized. Simulation-time
# fields (Event.time_s, origin_s, recovered_at_s, sim_time_min) are deterministic
# and are retained.
_EXCLUDED_RUNTIME_FIELDS: dict[str, Any] = {
    "event_record": ["wall_s"],
    "match_result": ["runtime_s"],
    "not_captured": [
        "wallclock_utc",
        "graph_build_s",
        "runtime_total_s",
        "peak_rss_mb",
        "handler_wall_s_mean",
    ],
    "note": (
        "wall_s is per-event handler wall time and runtime_s is MatchResult wall "
        "time; both vary between runs. No runtime timestamp or runtime column is "
        "part of a fixture's canonical bytes."
    ),
}


# ---------------------------------------------------------------------------
# Fixed instances
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FixedInstance:
    """One deterministic fixed instance and its Simulator parameters."""

    fixture_id: str
    seed: int
    scenario: gen.ScenarioParams
    config: Config
    sim_params: sim.SimParams

    def build(self) -> Instance:
        """Generate the Instance and re-stamp the fixed engine Config.

        The Generator supplies players, games, and metadata; the experiment
        Config governs eligibility, costs, and solver behavior, exactly as the
        v3 runner re-stamps its Config onto a generated Instance.
        """
        generated = gen.generate(self.seed, self.scenario)
        return Instance(
            players=generated.players,
            games=generated.games,
            config=self.config,
            metadata=generated.metadata,
        )


def _config(seed: int) -> Config:
    """Fixed engine Config shared by both instances (only ``seed`` differs)."""
    return Config(
        radius_mi=10.0,
        tau=0.3,
        alpha=0.5,
        beta=0.0,
        gamma=0.0,
        seed=seed,
        cpsat_max_time_s=10.0,
        cpsat_max_deterministic_time=10.0,
        cpsat_num_workers=1,
        cpsat_interleave_search=False,
        cost_scale=10_000,
        encoding="two-stage",
    )


def _scenario_a() -> gen.ScenarioParams:
    """Clustered/medium instance with method-dependent static formations."""
    return gen.ScenarioParams(
        name="s9_golden_fx_a",
        n_players=80,
        n_games=4,
        bbox=(37.70, -122.52, 37.83, -122.36),
        location="clustered",
        n_clusters=2,
        cluster_sd_mi=1.0,
        mixed_uniform_frac=0.3,
        n_fields=3,
        kickoff_slots=(("weekday_evening", 1.0), ("weekend_evening", 1.0)),
        durations_min=(60, 90),
        availability="medium",
        format_mix={"5v5": 1.0},
        formats={"5v5": (3, 5)},
        horizon_days=3,
        epoch_utc="2025-06-02T07:00:00Z",
        region="bbox",
    )


def _scenario_b() -> gen.ScenarioParams:
    """Uniform/broad instance with arrivals and near-kickoff cancellations."""
    return gen.ScenarioParams(
        name="s9_golden_fx_b",
        n_players=100,
        n_games=4,
        bbox=(37.70, -122.52, 37.83, -122.36),
        location="uniform",
        n_clusters=2,
        cluster_sd_mi=1.0,
        mixed_uniform_frac=0.3,
        n_fields=3,
        kickoff_slots=(("weekday_evening", 1.0), ("weekend_evening", 1.0)),
        durations_min=(60, 90),
        availability="broad",
        format_mix={"5v5": 1.0},
        formats={"5v5": (3, 5)},
        horizon_days=3,
        epoch_utc="2025-06-02T07:00:00Z",
        region="bbox",
    )


def _fixed_instances() -> tuple[FixedInstance, ...]:
    """Return the fixed instances in capture order."""
    return (
        FixedInstance(
            fixture_id="fx_a",
            seed=17,
            scenario=_scenario_a(),
            config=_config(17),
            sim_params=sim.SimParams(
                arrival_rate_per_min=0.02,
                horizon_min=120.0,
                cancel_prob=0.4,
                cancel_time_dist="uniform",
                correlation_rho=0.0,
            ),
        ),
        FixedInstance(
            fixture_id="fx_b",
            seed=23,
            scenario=_scenario_b(),
            config=_config(23),
            sim_params=sim.SimParams(
                arrival_rate_per_min=0.01,
                horizon_min=120.0,
                cancel_prob=0.3,
                cancel_time_dist="near_kickoff",
                correlation_rho=0.0,
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Canonical serialization helpers
# ---------------------------------------------------------------------------
def _json_text(obj: Any) -> str:
    """Canonical fixture JSON: sorted keys, compact, UTF-8, trailing newline."""
    return (
        json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _sorted_pairs(pairs) -> list[list[str]]:
    """Serialize a pair collection in deterministic lexicographic order."""
    return [[pid, gid] for pid, gid in sorted(pairs)]


def _config_obj(config: Config) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for field_def in dataclasses.fields(config):
        value = getattr(config, field_def.name)
        obj[field_def.name] = (
            sorted(value) if isinstance(value, frozenset) else value
        )
    return obj


def _scenario_obj(scenario: gen.ScenarioParams) -> dict[str, Any]:
    return {
        "name": scenario.name,
        "n_players": scenario.n_players,
        "n_games": scenario.n_games,
        "bbox": list(scenario.bbox),
        "location": scenario.location,
        "n_clusters": scenario.n_clusters,
        "cluster_sd_mi": scenario.cluster_sd_mi,
        "mixed_uniform_frac": scenario.mixed_uniform_frac,
        "n_fields": scenario.n_fields,
        "kickoff_slots": [list(entry) for entry in scenario.kickoff_slots],
        "durations_min": list(scenario.durations_min),
        "availability": scenario.availability,
        "format_mix": dict(scenario.format_mix),
        "formats": {
            name: list(bounds) for name, bounds in scenario.formats.items()
        },
        "horizon_days": scenario.horizon_days,
        "epoch_utc": scenario.epoch_utc,
        "region": scenario.region,
    }


def _event_obj(event) -> dict[str, Any]:
    return {
        "time_s": int(event.time_s),
        "kind": str(event.kind),
        "entity_id": str(event.entity_id),
    }


def _record_obj(record) -> dict[str, Any]:
    """Serialize one EventRecord, excluding the runtime-only ``wall_s``."""
    return {
        "event": _event_obj(record.event),
        "accepted": bool(record.accepted),
        "reason": record.reason,
        "added": _sorted_pairs(record.added),
        "removed": _sorted_pairs(record.removed),
        "affected_game": record.affected_game,
        "n_before": record.n_before,
        "n_after": record.n_after,
        "n_end": record.n_end,
        "churn": int(record.churn),
        "reassignments": int(record.reassignments),
        "recovered_at_s": record.recovered_at_s,
        "per_game": [list(entry) for entry in record.per_game],
        "recruits": int(record.recruits),
        "donor_candidate": bool(record.donor_candidate),
    }


def _failure_obj(failure) -> dict[str, Any] | None:
    if failure is None:
        return None
    return {
        "method_id": failure.method_id,
        "seed": int(failure.seed),
        "event": _event_obj(failure.event) if failure.event is not None else None,
        "sim_time_min": failure.sim_time_min,
        "error": failure.error,
    }


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------
def _raw_fixture(method_id: str, spec: FixedInstance, inst: Instance) -> dict[str, Any]:
    """Capture the ordered raw assignment for one method and fixed instance.

    Static-ablation ids receive the same Config flag the v3 runner applies via
    ``evaluation.runner._STATIC_ABLATION_FLAG``; every other id uses the fixed
    Config unchanged.
    """
    flag = _STATIC_ABLATION_FLAG.get(method_id)
    run_config = (
        dataclasses.replace(spec.config, ablation=frozenset({flag}))
        if flag is not None
        else spec.config
    )
    result = get_method(method_id)(inst.players, inst.games, run_config)
    return {
        "fixture_id": spec.fixture_id,
        "seed": spec.seed,
        "config_ablation": sorted(run_config.ablation),
        "n_raw_pairs": len(result.raw),
        "raw": [[pid, gid] for pid, gid in result.raw],
    }


def _event_fixture(method_id: str, spec: FixedInstance, inst: Instance) -> dict[str, Any]:
    """Capture the SimRun event log and final assignment for one method."""
    run = sim.run(inst, spec.sim_params, spec.seed, method_id)
    return {
        "fixture_id": spec.fixture_id,
        "seed": spec.seed,
        "sim_seed": spec.seed,
        "origin_s": int(run.origin_s),
        "arriving_player_ids": [player.id for player in run.arriving_players],
        "kickoff_formed": {
            game_id: bool(run.kickoff_formed[game_id])
            for game_id in sorted(run.kickoff_formed)
        },
        "event_log": [_record_obj(record) for record in run.event_log],
        "final_assignment": _sorted_pairs(run.final_assignment),
        "recovery_time_by_game": {
            game_id: int(run.recovery_time_by_game[game_id])
            for game_id in sorted(run.recovery_time_by_game)
        },
        "viability_instants_by_game": {
            game_id: [list(entry) for entry in run.viability_instants_by_game[game_id]]
            for game_id in sorted(run.viability_instants_by_game)
        },
        "failure": _failure_obj(run.failure),
    }


def _fixture_document(
    kind: str, method_id: str, source_commit: str, instances: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "method_id": method_id,
        "source_commit": source_commit,
        "instances": instances,
    }


# ---------------------------------------------------------------------------
# Git provenance
# ---------------------------------------------------------------------------
def _git_output(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=_REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _resolve_source_commit(value: str) -> str:
    """Resolve ``value`` and require it to be the current HEAD."""
    try:
        resolved = _git_output("rev-parse", "--verify", f"{value}^{{commit}}")
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"source commit {value!r} does not resolve: {exc}") from exc
    head = _git_output("rev-parse", "HEAD")
    if resolved != head:
        raise SystemExit(
            f"source commit {resolved} is not the current HEAD {head}; "
            "capture must run against the actual pre-change source commit"
        )
    return head


def _require_clean_source_tree(source_commit: str) -> None:
    """Refuse capture when tracked or untracked engine/evaluation files differ."""
    for extra in ((), ("--cached",)):
        completed = subprocess.run(
            [
                "git",
                "diff",
                "--quiet",
                *extra,
                source_commit,
                "--",
                *_CHECKED_SOURCE_PATHS,
            ],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise SystemExit(
                "engine/ or evaluation/ differs from the source commit; "
                "refusing to capture a post-change baseline"
            )
    untracked = _git_output(
        "ls-files",
        "--others",
        "--exclude-standard",
        "--",
        *_CHECKED_SOURCE_PATHS,
    )
    if untracked:
        raise SystemExit(
            "untracked files exist under engine/ or evaluation/; refusing to "
            f"capture a post-change baseline:\n{untracked}"
        )


# ---------------------------------------------------------------------------
# Manifest and verification
# ---------------------------------------------------------------------------
def _package_context() -> dict[str, Any]:
    versions: dict[str, str] = {}
    for name in _PACKAGE_NAMES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    requirements = _REPO_ROOT / "requirements.txt"
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": versions,
        "requirements_txt_sha256": (
            _sha256_bytes(requirements.read_bytes())
            if requirements.is_file()
            else None
        ),
    }


def _fixed_instance_record(spec: FixedInstance, inst: Instance) -> dict[str, Any]:
    canonical = dump_instance(inst)
    return {
        "fixture_id": spec.fixture_id,
        "seed": spec.seed,
        "sim_seed": spec.seed,
        "scenario": _scenario_obj(spec.scenario),
        "config": _config_obj(spec.config),
        "sim_params": {
            "arrival_rate_per_min": spec.sim_params.arrival_rate_per_min,
            "horizon_min": spec.sim_params.horizon_min,
            "cancel_prob": spec.sim_params.cancel_prob,
            "cancel_time_dist": spec.sim_params.cancel_time_dist,
            "correlation_rho": spec.sim_params.correlation_rho,
        },
        "n_players": len(inst.players),
        "n_games": len(inst.games),
        "instance_sha256": _sha256_text(canonical),
    }


def _relative(path: Path) -> str:
    return path.relative_to(_REPO_ROOT).as_posix()


def _fixture_entry(path: Path, kind: str, method_id: str | None = None) -> dict[str, Any]:
    data = path.read_bytes()
    entry: dict[str, Any] = {
        "path": _relative(path),
        "kind": kind,
        "sha256": _sha256_bytes(data),
        "bytes": len(data),
    }
    if method_id is not None:
        entry["method_id"] = method_id
    return entry


def _build_manifest(
    source_commit: str,
    command: str,
    fixed_records: Sequence[Mapping[str, Any]],
    fixture_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "fixture_kind": FIXTURE_KIND,
        "source_commit": source_commit,
        "head_commit": source_commit,
        "source_tree": {
            "checked_paths": list(_CHECKED_SOURCE_PATHS),
            "tracked_and_untracked_match": True,
        },
        "generator_command": command,
        "generated_at_utc": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "canonical_serialization": {
            "encoding": "utf-8",
            "format": "json",
            "sort_keys": True,
            "separators": [",", ":"],
            "ensure_ascii": False,
            "allow_nan": False,
            "trailing_newline": True,
            "raw_assignment": (
                "MatchResult.raw as an ordered array of [player_id, game_id] "
                "pairs; tuple order is preserved, including any duplicate"
            ),
            "event_log": (
                "SimRun.event_log as an ordered array of EventRecord objects; "
                "added/removed frozensets are sorted by (player_id, game_id); "
                "per_game order is preserved"
            ),
            "final_assignment": (
                "SimRun.final_assignment as a lexicographically sorted array of "
                "[player_id, game_id] pairs"
            ),
            "hashes": (
                "SHA-256 over the exact UTF-8 bytes of each fixture file, "
                "including its trailing newline"
            ),
        },
        "excluded_runtime_fields": _EXCLUDED_RUNTIME_FIELDS,
        "fixed_instances": list(fixed_records),
        "package_context": _package_context(),
        "method_ids": list(METHOD_IDS),
        "fixtures": list(fixture_entries),
    }


def _verify_manifest(manifest: Mapping[str, Any], source_commit: str) -> list[str]:
    """Independently recompute every fixture hash and check provenance."""
    errors: list[str] = []
    if manifest.get("source_commit") != source_commit:
        errors.append(
            f"manifest source_commit {manifest.get('source_commit')!r} "
            f"!= expected {source_commit!r}"
        )
    command = str(manifest.get("generator_command", ""))
    if f"--source-commit {source_commit}" not in command:
        errors.append("manifest generator_command does not name the source commit")

    entries = manifest.get("fixtures")
    if not isinstance(entries, list) or not entries:
        return errors + ["manifest has no fixture entries"]

    listed: set[str] = set()
    for entry in entries:
        rel = str(entry.get("path", ""))
        listed.add(rel)
        path = _REPO_ROOT / rel
        if not path.is_file():
            errors.append(f"missing fixture file: {rel}")
            continue
        data = path.read_bytes()
        actual = _sha256_bytes(data)
        if actual != entry.get("sha256"):
            errors.append(
                f"hash mismatch for {rel}: manifest {entry.get('sha256')}, "
                f"recomputed {actual}"
            )
        if len(data) != entry.get("bytes"):
            errors.append(
                f"byte count mismatch for {rel}: manifest {entry.get('bytes')}, "
                f"actual {len(data)}"
            )

    actual_files = {
        _relative(path)
        for path in _FIXTURE_DIR.rglob("*")
        if path.is_file() and path.name != _MANIFEST_PATH.name
    }
    for extra in sorted(actual_files - listed):
        errors.append(f"fixture file not covered by manifest: {extra}")
    for missing in sorted(listed - actual_files):
        errors.append(f"manifest lists absent fixture file: {missing}")
    return errors


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-commit",
        required=True,
        help="pre-S9 git commit the fixtures are captured against (must be HEAD)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify existing fixtures against the manifest without writing",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    source_commit = _resolve_source_commit(args.source_commit)
    command = shlex.join(
        [
            "python3",
            "-m",
            _GENERATOR_MODULE,
            "--source-commit",
            source_commit,
        ]
    )

    if args.verify_only:
        if not _MANIFEST_PATH.is_file():
            raise SystemExit(f"manifest not found: {_MANIFEST_PATH}")
        manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
        errors = _verify_manifest(manifest, source_commit)
        if errors:
            raise SystemExit("fixture verification failed:\n  - " + "\n  - ".join(errors))
        print(
            f"verified {len(manifest['fixtures'])} fixture files against "
            f"{_relative(_MANIFEST_PATH)} at {source_commit}"
        )
        return 0

    _require_clean_source_tree(source_commit)

    # Idempotent re-run: an existing complete, matching fixture set is verified,
    # never rewritten. A different source commit or partial set is refused.
    if _MANIFEST_PATH.is_file():
        manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
        if manifest.get("source_commit") != source_commit:
            raise SystemExit(
                "golden fixtures were already captured against "
                f"{manifest.get('source_commit')}; refusing to regenerate them "
                f"against {source_commit}"
            )
        errors = _verify_manifest(manifest, source_commit)
        if errors:
            raise SystemExit(
                "existing golden fixtures failed verification; refusing to "
                "overwrite them:\n  - " + "\n  - ".join(errors)
            )
        print(
            f"golden fixtures already captured and verified at {source_commit}; "
            "nothing rewritten"
        )
        return 0

    existing_files = [path for path in _FIXTURE_DIR.rglob("*") if path.is_file()]
    if existing_files:
        raise SystemExit(
            "fixture files exist without a manifest; refusing to overwrite: "
            + ", ".join(_relative(path) for path in existing_files)
        )

    specs = _fixed_instances()
    instances = {spec.fixture_id: spec.build() for spec in specs}
    fixed_records = [
        _fixed_instance_record(spec, instances[spec.fixture_id]) for spec in specs
    ]

    _EVENT_DIR.mkdir(parents=True, exist_ok=True)
    _RAW_DIR.mkdir(parents=True, exist_ok=True)

    fixture_entries: list[dict[str, Any]] = []
    for method_id in METHOD_IDS:
        raw_doc = _fixture_document(
            "v3_raw_assignment",
            method_id,
            source_commit,
            [
                _raw_fixture(method_id, spec, instances[spec.fixture_id])
                for spec in specs
            ],
        )
        raw_path = _RAW_DIR / f"{method_id}.json"
        raw_path.write_text(_json_text(raw_doc), encoding="utf-8")
        fixture_entries.append(
            _fixture_entry(raw_path, "v3_raw_assignment", method_id)
        )

        event_doc = _fixture_document(
            "v3_event_log",
            method_id,
            source_commit,
            [
                _event_fixture(method_id, spec, instances[spec.fixture_id])
                for spec in specs
            ],
        )
        event_path = _EVENT_DIR / f"{method_id}.json"
        event_path.write_text(_json_text(event_doc), encoding="utf-8")
        fixture_entries.append(
            _fixture_entry(event_path, "v3_event_log", method_id)
        )

    registry_doc = {
        "method_ids": list(METHOD_IDS),
        "method_targets": {
            method_id: _METHOD_TARGETS[method_id] for method_id in METHOD_IDS
        },
    }
    _REGISTRY_PATH.write_text(_json_text(registry_doc), encoding="utf-8")
    fixture_entries.append(_fixture_entry(_REGISTRY_PATH, "v3_registry"))

    fixture_entries.sort(key=lambda entry: entry["path"])
    manifest = _build_manifest(
        source_commit, command, fixed_records, fixture_entries
    )
    _MANIFEST_PATH.write_text(_json_text(manifest), encoding="utf-8")

    errors = _verify_manifest(manifest, source_commit)
    if errors:
        raise SystemExit(
            "post-write fixture verification failed:\n  - " + "\n  - ".join(errors)
        )

    print(
        f"captured {len(METHOD_IDS)} v3 methods on {len(specs)} fixed instances "
        f"at {source_commit}"
    )
    print(f"  raw assignments: {_relative(_RAW_DIR)}/")
    print(f"  event logs:      {_relative(_EVENT_DIR)}/")
    print(f"  registry:        {_relative(_REGISTRY_PATH)}")
    print(f"  manifest:        {_relative(_MANIFEST_PATH)}")
    print(f"  verified {len(fixture_entries)} fixture hashes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())