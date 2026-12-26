"""S9 Simulator dispatch adapter and v3 golden-fixture regression (task 13).

The v3 golden fixtures were captured before the S9 registry/Simulator edits.
These tests are read-only: they independently recompute every fixture hash and
rebuild every raw assignment and event log, then compare exact canonical
bytes.  They also exercise the narrow R11.13 call-time dispatch and the
pending-to-selected target transition.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from engine import (
    METHOD_IDS,
    DynamicState,
    Instance,
    ValidationError,
    build_graph,
    get_method,
)
from engine.methods import registry
from engine.methods.dynamic_base import BaselineHandler
from engine.methods.proposed_dynamic import make_dynamic_handler
from engine.methods.s9_pending_freeze import NotFrozenError
from engine.methods.s9_recovery import (
    S9_COMBINED_HANDLER_IDS,
    S9_RECOVERY_HANDLER_TARGETS,
    handler_argument_for,
    resolve_handler,
)
from engine.methods.s9_recovery_dispatch import (
    resolve_handler as resolve_handler_design_path,
)
from evaluation import simulator as sim
from evaluation.s9.runner import (
    SEARCH_STOP_REASON_COMPLETED,
    S9WorkerResult,
    build_s9_raw_row,
    dynamic_rule_for,
    method_code_sha256,
    method_role_for,
    resolved_method_id_for,
)
from tests.s9.capture_v3_golden_fixtures import (
    _event_fixture,
    _fixture_document,
    _fixed_instances,
    _json_text,
    _raw_fixture,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "tests" / "s9" / "fixtures"
MANIFEST_PATH = FIXTURE_DIR / "v3_baseline.manifest.json"


@pytest.fixture(scope="module")
def golden_specs():
    return _fixed_instances()


@pytest.fixture(scope="module")
def golden_instances(golden_specs):
    return {spec.fixture_id: spec.build() for spec in golden_specs}


def _manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Independent golden-fixture verification
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.3", "1.10", "11.13")
def test_v3_golden_manifest_hashes_and_file_set_are_exact():
    manifest = _manifest()
    assert manifest["fixture_kind"] == "v3_golden_baseline"
    assert manifest["source_commit"] == manifest["head_commit"]
    assert manifest["method_ids"] == list(METHOD_IDS)
    assert len(manifest["fixtures"]) == 33  # 16 raw + 16 event + registry

    listed: set[str] = set()
    for entry in manifest["fixtures"]:
        relative = str(entry["path"])
        listed.add(relative)
        data = (ROOT / relative).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        assert len(data) == entry["bytes"]

    actual = {
        path.relative_to(ROOT).as_posix()
        for path in FIXTURE_DIR.rglob("*")
        if path.is_file()
        and path.name != MANIFEST_PATH.name
        and (
            "v3_event_logs" in path.parts
            or "v3_raw_assignments" in path.parts
            or path.name == "v3_registry.json"
        )
    }
    assert listed == actual


@pytest.mark.criteria("1.3", "1.10", "11.13")
def test_v3_registry_fixture_matches_public_tuple_and_targets():
    fixture = json.loads(
        (FIXTURE_DIR / "v3_registry.json").read_text(encoding="utf-8")
    )
    assert tuple(fixture["method_ids"]) == METHOD_IDS
    assert len(METHOD_IDS) == 16
    for method_id in METHOD_IDS:
        assert registry._METHOD_TARGETS[method_id] == fixture["method_targets"][method_id]
    # The only additions to the resolution map are S9 ids.
    assert set(registry._METHOD_TARGETS) - set(METHOD_IDS) == set(
        registry.S9_METHOD_IDS
    )


@pytest.mark.criteria("1.3", "1.10", "11.13")
def test_all_sixteen_v3_raw_assignments_match_prechange_golden(
    golden_specs, golden_instances
):
    for method_id in METHOD_IDS:
        path = FIXTURE_DIR / "v3_raw_assignments" / f"{method_id}.json"
        stored = json.loads(path.read_text(encoding="utf-8"))
        rebuilt = _fixture_document(
            "v3_raw_assignment",
            method_id,
            stored["source_commit"],
            [
                _raw_fixture(method_id, spec, golden_instances[spec.fixture_id])
                for spec in golden_specs
            ],
        )
        assert _json_text(rebuilt).encode("utf-8") == path.read_bytes(), method_id


@pytest.mark.criteria("1.3", "1.10", "11.13")
def test_all_sixteen_v3_event_logs_match_prechange_golden(
    golden_specs, golden_instances
):
    for method_id in METHOD_IDS:
        path = FIXTURE_DIR / "v3_event_logs" / f"{method_id}.json"
        stored = json.loads(path.read_text(encoding="utf-8"))
        rebuilt = _fixture_document(
            "v3_event_log",
            method_id,
            stored["source_commit"],
            [
                _event_fixture(method_id, spec, golden_instances[spec.fixture_id])
                for spec in golden_specs
            ],
        )
        assert _json_text(rebuilt).encode("utf-8") == path.read_bytes(), method_id


# ---------------------------------------------------------------------------
# Call-time S9 dispatch
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.13")
def test_s9_recovery_dispatch_mapping_is_exact_and_shared():
    legacy = {
        "S9-Recovery-Main": "Proposed",
        "S9-Recovery-no_recovery": "Proposed-no_recovery",
        "S9-Recovery-no_arrival_repair": "Proposed-no_arrival_repair",
        "S9-Recovery-NER": "Proposed-NER",
        "S9-Recovery-GR": "Proposed-GR",
        "S9-Recovery-BLR": "Proposed-BLR",
    }
    # Task 17 extends the single mapping to the final competitors, every S9D-
    # counterpart and the nine rolling grid factories. The six legacy entries
    # keep their exact Proposed arguments, in their original order.
    assert S9_COMBINED_HANDLER_IDS[:6] == tuple(legacy)
    assert S9_COMBINED_HANDLER_IDS[:6] == tuple(registry.S9_RECOVERY_IDS)
    assert {k: S9_RECOVERY_HANDLER_TARGETS[k] for k in legacy} == legacy
    expected_ids = (
        tuple(legacy)
        + registry.S9_RECOVERY_COMPETITOR_IDS
        + registry.S9_DEVELOPMENT_RECOVERY_IDS
        + registry.S9_ROLLING_GRID_IDS
    )
    assert S9_COMBINED_HANDLER_IDS == expected_ids
    assert len(set(S9_COMBINED_HANDLER_IDS)) == 27
    # Both module names expose one function object, so they cannot drift.
    assert resolve_handler_design_path is resolve_handler
@pytest.mark.criteria("11.13")
@pytest.mark.parametrize(
    ("method_id", "expected_argument"),
    sorted(
        (k, v)
        for k, v in S9_RECOVERY_HANDLER_TARGETS.items()
        if not v.startswith("competitor:")
    ),
)
def test_s9_combined_ids_resolve_to_unchanged_proposed_handlers(
    method_id, expected_argument
):
    config = _fixed_instances()[0].config
    handler = resolve_handler(method_id, config)
    expected = make_dynamic_handler(expected_argument, config)
    assert handler == expected
    assert handler_argument_for(method_id) == expected_argument


@pytest.mark.criteria("11.13")
@pytest.mark.parametrize(
    "method_id",
    [
        "B1",
        "B2",
        "B3",
        "B4",
        "B5",
        "Proposed",
        "Proposed-no_recovery",
        "Proposed-NER",
        "S9-Diag-Add-all",
        "S9-V4-LS",
        "S9-B3-repair",
        "S9-Static-Main",
        "not-a-method",
    ],
)
def test_non_combined_ids_leave_v3_dispatch_untouched(method_id):
    assert resolve_handler(method_id, _fixed_instances()[0].config) is None


@pytest.mark.criteria("11.13")
def test_simulator_adapter_delegates_and_preserves_v3_branches():
    config = _fixed_instances()[0].config
    for method_id, argument in S9_RECOVERY_HANDLER_TARGETS.items():
        if argument.startswith("competitor:"):
            continue  # covered by tests/s9/test_recovery_competitors.py
        assert sim._resolve_handler(method_id, config) == make_dynamic_handler(
            argument, config
        )

    assert isinstance(sim._resolve_handler("B1", config), BaselineHandler)
    assert sim._resolve_handler("Proposed", config) == make_dynamic_handler(
        "Proposed", config
    )
    with pytest.raises(ValidationError, match="B5"):
        sim._resolve_handler("B5", config)
    with pytest.raises(ValidationError, match="unknown method id"):
        sim._resolve_handler("S9-Static-Main", config)
    with pytest.raises(ValidationError, match="unknown method id"):
        sim._resolve_handler("not-a-method", config)

    # The time-zero static phase remains the unchanged registry call; it must
    # not import or special-case S9.
    static_source = inspect.getsource(sim._static_assignment)
    assert "get_method(method_id)" in static_source
    assert "s9_" not in static_source


@pytest.mark.criteria("11.13")
def test_s9_handlers_match_proposed_on_fixed_state_and_events(golden_instances):
    spec = _fixed_instances()[0]
    inst = golden_instances[spec.fixture_id]
    stream = sim.sample_event_stream(inst, spec.sim_params, spec.seed)
    sim_inst = Instance(
        players=tuple(inst.players)
        + tuple(ap.player for ap in stream.arriving_players.values()),
        games=inst.games,
        config=inst.config,
        metadata=inst.metadata,
    )
    graph = build_graph(sim_inst)
    base_raw = get_method("Proposed")(
        inst.players, inst.games, inst.config
    ).raw
    arrival_s = {player.id: 0 for player in inst.players}
    arrival_s.update(
        {pid: ap.arrival_s for pid, ap in stream.arriving_players.items()}
    )
    sample_events = []
    for kind in ("cancel", "arrive_player"):
        sample_events.append(
            next(event for event in stream.events if event.kind == kind)
        )

    for method_id, argument in S9_RECOVERY_HANDLER_TARGETS.items():
        if argument.startswith("competitor:"):
            continue
        for event in sample_events:
            state_s9 = DynamicState(
                instance=sim_inst,
                graph=graph,
                assignment=set(base_raw),
                arrival_s=dict(arrival_s),
            )
            state_v3 = DynamicState(
                instance=sim_inst,
                graph=graph,
                assignment=set(base_raw),
                arrival_s=dict(arrival_s),
            )
            rec_s9 = resolve_handler(method_id, inst.config).handle(
                state_s9, event
            )
            rec_v3 = make_dynamic_handler(argument, inst.config).handle(
                state_v3, event
            )
            assert state_s9.assignment == state_v3.assignment
            assert dataclasses.replace(rec_s9, wall_s=0.0) == dataclasses.replace(
                rec_v3, wall_s=0.0
            )


# ---------------------------------------------------------------------------
# Registry resolution and raw method_id propagation
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.3", "11.13")
def test_pending_aliases_refuse_and_one_registry_edit_transitions_all(monkeypatch):
    # After the freeze edit the final aliases are no longer pending; re-point
    # them at the pending target so the pre-freeze refusal is still verified.
    for method_id in registry.S9_PENDING_FREEZE_IDS:
        monkeypatch.setitem(
            registry._METHOD_TARGETS, method_id, registry.S9_PENDING_FREEZE_TARGET
        )
    for method_id in registry.S9_PENDING_FREEZE_IDS:
        with pytest.raises(NotFrozenError, match="R5 method/config freeze"):
            get_method(method_id)([], [], object())

    # A protected Simulator run cannot start before the freeze: the unchanged
    # time-zero static path resolves the pending target and raises.
    spec = _fixed_instances()[0]
    inst = spec.build()
    with pytest.raises(NotFrozenError, match="R5 method/config freeze"):
        sim.run(inst, spec.sim_params, spec.seed, "S9-Recovery-Main")

    selected = "engine.methods.s9_b3_repair_fallback:match"
    expected_roles = {
        "S9-Static-Main": "fallback",
        "S9-Recovery-Main": "fallback",
        "S9-Recovery-no_recovery": "control",
        "S9-Recovery-no_arrival_repair": "control",
        "S9-Recovery-NER": "variant",
        "S9-Recovery-GR": "variant",
        "S9-Recovery-BLR": "variant",
    }
    for method_id in registry.S9_PENDING_FREEZE_IDS:
        monkeypatch.setitem(registry._METHOD_TARGETS, method_id, selected)
    for method_id in registry.S9_PENDING_FREEZE_IDS:
        assert get_method(method_id) is get_method("B3-repair")
        assert resolved_method_id_for(method_id) == "B3-repair"
        assert method_role_for(method_id, run_type="recovery") == expected_roles[method_id]

    # The same single-edit transition works for the candidate target.
    candidate = "engine.methods.s9_v4_local_search:match"
    for method_id in registry.S9_PENDING_FREEZE_IDS:
        monkeypatch.setitem(registry._METHOD_TARGETS, method_id, candidate)
    for method_id in registry.S9_PENDING_FREEZE_IDS:
        assert get_method(method_id) is get_method("S9-V4-LS")
        assert resolved_method_id_for(method_id) == "S9-V4-LS"
        expected = (
            "candidate"
            if method_id in {"S9-Static-Main", "S9-Recovery-Main"}
            else expected_roles[method_id]
        )
        assert method_role_for(method_id, run_type="recovery") == expected


@pytest.mark.criteria("11.13")
def test_static_s9_ids_resolve_to_their_own_modules():
    for method_id in registry.S9_METHOD_IDS:
        target = registry._METHOD_TARGETS[method_id]
        module_name, _, function_name = target.partition(":")
        assert module_name.startswith("engine.methods.s9_")
        assert callable(get_method(method_id))
        assert function_name
    assert get_method("S9-B3-repair") is get_method("B3-repair")


@pytest.mark.criteria("1.3", "11.13")
@pytest.mark.parametrize(
    "method_id",
    [
        "S9-Diag-Add-all",
        "S9-Diag-Sub-all",
        "S9-V4-LS",
        "S9-B3-repair",
        "S9-Recovery-Main",
        "S9-Recovery-no_recovery",
        "S9-Recovery-no_arrival_repair",
        "S9-Recovery-NER",
        "S9-Recovery-GR",
        "S9-Recovery-BLR",
    ],
)
def test_raw_row_keeps_requested_method_id_and_resolved_metadata(method_id):
    worker = S9WorkerResult(
        metrics={},
        info={
            "search_stop_reason": SEARCH_STOP_REASON_COMPLETED,
            "event_replay_mismatch": False,
        },
        violations={
            "ineligible": 0,
            "over_capacity": 0,
            "overlap": 0,
            "duplicate": 0,
        },
        raw=(),
    )
    config_id = (
        "S9R_p030"
        if method_id.startswith("S9-Recovery-")
        else "S9D_STATIC_500x10"
    )
    resolved = resolved_method_id_for(method_id)
    row = build_s9_raw_row(
        worker,
        experiment="S9R" if config_id.startswith("S9R") else "S9D",
        config_id=config_id,
        method=method_id,
        seed=1500 if config_id.startswith("S9R") else 1300,
        run_id="test-run",
        method_role=method_role_for(method_id, run_type="recovery"),
        family_id=(
            "S9_RECOVERY_PRIMARY"
            if config_id.startswith("S9R")
            else "S9_DEVELOPMENT"
        ),
        method_version="s9-v1",
        method_code_sha256=method_code_sha256(method_id),
        resolved_method_id=resolved,
        dynamic_rule=dynamic_rule_for(method_id),
    )
    assert row["method"] == method_id
    assert row["resolved_method_id"] == resolved
    if method_id == "S9-B3-repair":
        assert row["resolved_method_id"] == "B3-repair"
    if method_id.startswith("S9-Recovery-"):
        assert row["dynamic_rule"] == S9_RECOVERY_HANDLER_TARGETS[method_id]
        assert row["event_replay_mismatch"] is False

# ---------------------------------------------------------------------------
# Task 17: competitor and S9D- dispatch through the unchanged Simulator hunk
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.13", "11.16")
def test_simulator_resolves_s9d_proposed_and_competitor_ids_without_new_branch(monkeypatch):
    from engine.methods import s9_recovery_competitors as comp

    config = _fixed_instances()[0].config
    for dev_id in registry.S9_DEVELOPMENT_RECOVERY_IDS[:6]:
        final_id = "S9-Recovery-" + dev_id[len("S9D-Recovery-"):]
        assert sim._resolve_handler(dev_id, config) == sim._resolve_handler(
            final_id, config
        )
    assert isinstance(
        sim._resolve_handler("S9D-Recovery-LQ-Greedy", config), comp.LQGreedyHandler
    )
    assert isinstance(
        sim._resolve_handler("S9D-Recovery-Rolling-H30-D15", config),
        comp.RollingHandler,
    )
    # Task 19 selected H/Delta = (120, 30); before selection the id refused.
    rolling = sim._resolve_handler("S9-Recovery-Rolling", config)
    assert isinstance(rolling, comp.RollingHandler)
    assert (rolling.h_minutes, rolling.delta_minutes) == (120, 30)
    monkeypatch.setattr(comp, "SELECTED_H_MINUTES", None)
    monkeypatch.setattr(comp, "SELECTED_DELTA_MINUTES", None)
    with pytest.raises(comp.RollingNotSelectedError):
        sim._resolve_handler("S9-Recovery-Rolling", config)
    # Unknown S9 ids and Ramjattan stay unknown to the Simulator.
    for method_id in ("S9D-Recovery-Ramjattan", "S9-Recovery-Ramjattan"):
        with pytest.raises(ValidationError, match="unknown method id"):
            sim._resolve_handler(method_id, config)
    assert isinstance(sim._resolve_handler("B3", config), BaselineHandler)
# ---------------------------------------------------------------------------
# Task 20: Simulator adapter cross-process determinism (PYTHONHASHSEED 1, 2, 3)
# ---------------------------------------------------------------------------
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

_ADAPTER_PROBE = r"""
import json
from evaluation import simulator as sim
from engine import build_graph, evaluate
from engine.model import Instance
from tests.s9.capture_v3_golden_fixtures import _fixed_instances

out = {}
for spec in _fixed_instances():
    for mid in ("Proposed", "S9D-Recovery-Main", "S9D-Recovery-no_arrival_repair"):
        inst = spec.build()
        run = sim.run(inst, spec.sim_params, spec.seed, mid)
        assert run.failure is None
        players = tuple(inst.players) + tuple(run.arriving_players)
        full = Instance(players=players, games=inst.games, config=inst.config,
                        metadata=inst.metadata)
        ev = evaluate(full, build_graph(full), tuple(sorted(run.final_assignment)))
        out[f"{spec.fixture_id}/{mid}"] = {
            "final": sorted(map(list, run.final_assignment)),
            "events": [[repr(r.event), sorted(map(list, r.added)), sorted(map(list, r.removed))]
                       for r in run.event_log],
            "objective": [repr(v) for v in ev.static_obj],
        }
print(json.dumps(out, sort_keys=True, default=str))
"""


@pytest.mark.criteria("7.2", "13.3", "13.4")
def test_simulator_adapter_runs_are_cross_process_deterministic():
    outputs = []
    for hash_seed in ("1", "2", "3"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["HYPOTHESIS_PROFILE"] = "solver"
        completed = subprocess.run(
            [sys.executable, "-c", _ADAPTER_PROBE],
            cwd=ROOT, env=env, check=True, capture_output=True, text=True,
        )
        outputs.append(json.loads(completed.stdout))
    assert outputs[0] == outputs[1] == outputs[2]
    # The S9 development id with the Proposed rules matches v3 Proposed's dynamic phase
    # only through the shared handler; here we just require non-empty output.
    assert outputs[0]
