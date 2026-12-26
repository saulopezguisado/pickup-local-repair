"""Cross-process determinism gate for the float sums (Req 16.5, decision D37).

Each probe runs in its own interpreter with a different PYTHONHASHSEED and records
every metric value of a few replications as repr strings. Two interpreters must
give identical records. A float sum taken over a frozenset of string ids depends
on the hash seed through the order of its additions, so the records disagree while
those sums are unordered. The gate covers the E7 static and dynamic cells (seeds
1000 and 1001) and one B5 replication from the first E6 size (seed 1000). Wall-clock
fields are left out, because Req 16.5 excludes runtime and timestamp columns.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
HASH_SEEDS: tuple[str, ...] = ("1", "2", "3")

_PROBE = r"""
import json
from pathlib import Path
from evaluation import runner as R

CONFIGS = Path("evaluation/configs")
records = {}


TIMING = {"runtime_s", "runtime_total_s", "graph_build_s", "handler_wall_s_mean",
          "peak_rss_mb"}


def record(tag, metrics):
    records[tag] = {k: [repr(v), repr(u)] for k, (v, u) in sorted(metrics.items())
                    if k not in TIMING}


# E7 has [static] and [dynamic] blocks; build its two RunConfigs as run_experiment does.
e7_ec = R.load_config(CONFIGS / "e7_ablation.toml")
tables = R._merged_tables(e7_ec)
seeds = [1000, 1001]
static_blk = e7_ec.raw["static"]
dynamic_blk = e7_ec.raw["dynamic"]
dyn_config = R._deep_merge(tables["config"], dynamic_blk.get("config", {}))
sim_tbl = R._deep_merge(tables.get("sim", {}), dynamic_blk.get("sim", {}))
e7_runs = [
    R._make_run_config("E7", "E7_static", tables["scenario"], tables["config"],
                       tuple(static_blk["methods"]), seeds, False, None),
    R._make_run_config("E7", "E7_dynamic", tables["scenario"], dyn_config,
                       tuple(dynamic_blk["methods"]), seeds, True, sim_tbl),
]
for rc in e7_runs:
    for method in rc.methods:
        for seed in seeds:
            if rc.simulate:
                res = R._run_dynamic_replication(
                    rc.scenario, rc.config, seed, method, rc.sim_params
                )
            else:
                res = R._run_static_replication(
                    rc.scenario, rc.config, seed, method, None, rc.weighted_variant
                )
            record(f"{rc.config_id}|{method}|{seed}", res.metrics)

rc = R._resolve_run_configs(R.load_config(CONFIGS / "e6_exact_comparison.toml"))[0]
res = R._run_static_replication(rc.scenario, rc.config, 1000, "B5", None, rc.weighted_variant)
record(f"{rc.config_id}|B5|1000", res.metrics)

print("PROBE_JSON " + json.dumps(records, sort_keys=True))
"""


def _run_probe(hash_seed: str) -> dict:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = hash_seed
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE_JSON ")]
    assert len(lines) == 1, proc.stdout[-2000:]
    return json.loads(lines[0][len("PROBE_JSON "):])


def _differences(first: dict, other: dict) -> list[str]:
    out: list[str] = []
    for tag in sorted(first):
        a, b = first[tag], other.get(tag, {})
        for metric in sorted(set(a) | set(b)):
            if a.get(metric) != b.get(metric):
                out.append(f"{tag} {metric}: {a.get(metric)} vs {b.get(metric)}")
    return out


@pytest.mark.criteria("16.5")
def test_metric_records_identical_across_hash_seeds() -> None:
    runs = {hash_seed: _run_probe(hash_seed) for hash_seed in HASH_SEEDS}
    first_seed = HASH_SEEDS[0]
    first = runs[first_seed]
    # Not vacuous: the E7 static cells, the E7 dynamic cells and the B5 cell are present.
    assert len(first) >= 10
    assert any("E7_static" in tag for tag in first)
    assert any("E7_dynamic" in tag for tag in first)
    assert any("|B5|" in tag for tag in first)
    for hash_seed in HASH_SEEDS[1:]:
        diffs = _differences(first, runs[hash_seed])
        assert not diffs, (
            f"PYTHONHASHSEED {first_seed} and {hash_seed} disagree on "
            f"{len(diffs)} values; first five: {diffs[:5]}"
        )
