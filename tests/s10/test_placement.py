"""S10 task 3: placement overlay and instance descriptors (R5, R3.8)."""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings

from engine import Instance, build_graph, haversine_mi_np
from evaluation import generator as gen
from evaluation.realgeo.region import load_region
from evaluation.s10 import constants as C
from evaluation.s10.descriptors import (
    distance_binding_share,
    instance_descriptors,
    mean_player_nearest_pitch_mi,
    same_pitch_overlap_pairs,
)
from evaluation.s10.placement import (
    FIELD_SD_MI,
    MODE_CODES,
    PlacementRejectionError,
    build_instance,
    game_pitch_set,
    placement_rng,
)
from evaluation.s9.runner import _build_exp_instance
from tests.s10.helpers.fixtures import baseline_cell, cell, fixture_seeds, small_cell

MODES = ("uniform_land", "field_concentrated")
PBT = settings(max_examples=100, deadline=None, derandomize=True)


def _without_name(meta) -> dict:
    out = dict(meta)
    scenario = dict(out["scenario"])
    scenario.pop("name", None)
    out["scenario"] = scenario
    return out


def _same_except_player_coordinates(a: Instance, b: Instance) -> None:
    assert a.games == b.games
    assert a.config == b.config
    # Cells carry their own config id as scenario name (v4 convention); the simulator never reads it.
    assert _without_name(a.metadata) == _without_name(b.metadata)
    assert a.explicit_edges == b.explicit_edges
    assert len(a.players) == len(b.players)
    for p, q in zip(a.players, b.players):
        assert (p.id, p.avail_start, p.avail_end) == (q.id, q.avail_start, q.avail_end)


# Feature: s10-robustness-v5, Property 1: Placement changes only initial-player coordinates, and every placed player is on land
@pytest.mark.criteria("S10-R5.1", "S10-R5.2", "S10-R5.6", "S10-R5.8", "S10-R5.12", "S10-R5.15")
@pytest.mark.parametrize("mode", MODES)
@PBT
@given(seed=fixture_seeds)
def test_property_1_overlay_changes_only_coordinates_and_stays_on_land(mode, seed):
    base = small_cell()
    over = small_cell(placement_mode=mode)
    inst0 = build_instance(base, seed)
    inst1 = build_instance(over, seed)
    _same_except_player_coordinates(inst0, inst1)
    region = load_region("sf_city_land")
    min_lat, min_lon, max_lat, max_lon = over.scenario.bbox
    for p in inst1.players:
        assert min_lat <= p.lat <= max_lat and min_lon <= p.lon <= max_lon
        assert region.contains(p.lat, p.lon)


# Feature: s10-robustness-v5, Property 2: Placement is deterministic and does not consume the generator stream
@pytest.mark.criteria("S10-R5.7")
@pytest.mark.parametrize("mode", MODES)
@PBT
@given(seed=fixture_seeds)
def test_property_2_placement_deterministic_and_generator_stream_untouched(mode, seed):
    over = small_cell(placement_mode=mode)
    first = build_instance(over, seed)
    second = build_instance(over, seed)
    assert [(p.lat, p.lon) for p in first.players] == [(p.lat, p.lon) for p in second.players]
    base = small_cell()
    again = build_instance(base, seed)
    plain = gen.generate(seed, base.scenario)
    assert again == plain


# Feature: s10-robustness-v5, Property 3: Field-concentrated draws equal the generator's clustered draw around the Game_Pitch_Set
@pytest.mark.criteria("S10-R5.5")
@PBT
@given(seed=fixture_seeds)
def test_property_3_field_concentrated_equals_generator_clustered_draw(seed):
    over = small_cell(placement_mode="field_concentrated")
    inst = build_instance(over, seed)
    base_inst = gen.generate(seed, over.scenario)
    pitches = game_pitch_set(base_inst.games)
    lats = np.array([q[0] for q in pitches])
    lons = np.array([q[1] for q in pitches])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x53313050, 2]))
    bbox = tuple(float(v) for v in over.scenario.bbox)
    exp_lat, exp_lon = gen._rejection_sample(
        len(base_inst.players),
        lambda k: gen._sample_clustered(rng, k, lats, lons, 0.5, bbox),
        bbox,
        load_region("sf_city_land"),
    )
    assert FIELD_SD_MI == 0.5
    assert [p.lat for p in inst.players] == [float(v) for v in exp_lat]
    assert [p.lon for p in inst.players] == [float(v) for v in exp_lon]


@pytest.mark.criteria("S10-R5.7")
def test_placement_stream_depends_only_on_seed_tag_and_mode():
    a = placement_rng(7, "uniform_land").random(3)
    b = np.random.default_rng(np.random.SeedSequence([7, C.PLACEMENT_STREAM_TAG, MODE_CODES["uniform_land"]])).random(3)
    assert list(a) == list(b)
    assert list(placement_rng(7, "field_concentrated").random(3)) != list(a)


@pytest.mark.criteria("S10-R5.9")
def test_identical_coordinates_under_pythonhashseed_1_2_3():
    code = (
        "import hashlib\n"
        "from tests.s10.helpers.fixtures import cell\n"
        "from evaluation.s10.placement import build_instance\n"
        "out = []\n"
        "for cid in ('S10_PL_UNIFORM', 'S10_PL_FIELD'):\n"
        "    inst = build_instance(cell(cid), 11)\n"
        "    out.append(repr([(p.lat, p.lon) for p in inst.players]))\n"
        "print(hashlib.sha256('|'.join(out).encode()).hexdigest())\n"
    )
    digests = set()
    for hs in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": hs, "PYTHONPATH": str(C.REPO_ROOT)}
        res = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=C.REPO_ROOT, check=True
        )
        digests.add(res.stdout.strip())
    assert len(digests) == 1


@pytest.mark.criteria("S10-R5.2", "S10-R5.15")
def test_placement_cells_equal_baseline_instance_on_10_fixture_seeds():
    for seed in range(10):
        base = build_instance(baseline_cell(), seed)
        for cid in ("S10_PL_UNIFORM", "S10_PL_FIELD"):
            _same_except_player_coordinates(base, build_instance(cell(cid), seed))


@pytest.mark.criteria("S10-R5.10")
def test_field_concentrated_distance_ratio_limits_on_20_fixture_seeds():
    ratios = []
    for seed in range(20):
        c = baseline_cell()
        clustered = mean_player_nearest_pitch_mi(_build_exp_instance(build_instance(c, seed), c.config))
        f = cell("S10_PL_FIELD")
        field = mean_player_nearest_pitch_mi(_build_exp_instance(build_instance(f, seed), f.config))
        ratios.append(field / clustered)
    assert max(ratios) <= 0.75, ratios
    assert sum(ratios) / len(ratios) <= 0.5, ratios


class _NeverInside:
    """A stand-in region that accepts no point (impossible region)."""

    def contains(self, lat, lon):
        return False


@pytest.mark.criteria("S10-R5.11")
@pytest.mark.parametrize("mode", MODES)
def test_rejection_limit_raises_error_the_runner_records(mode):
    over = small_cell(placement_mode=mode)
    with pytest.raises(PlacementRejectionError, match="^placement_rejection_limit"):
        build_instance(over, 3, region=_NeverInside())


# ---------------------------------------------------------------------------
# Instance descriptors (R3.8, R5.14); Property 10 covers them against direct computation.
# ---------------------------------------------------------------------------
def _direct_binding_share(exp_inst: Instance):
    cfg = exp_inst.config
    total = beyond = 0
    for p in exp_inst.players:
        for g in exp_inst.games:
            a, b = p.avail_start, p.avail_end
            s, e = g.start, g.end
            overlap = (min(b, e) - max(a, s)).total_seconds()
            t = overlap / (e - s).total_seconds() if overlap > 0 else 0.0
            if t < cfg.tau:
                continue
            d = float(haversine_mi_np(p.lat, p.lon, g.lat, g.lon))
            total += 1
            beyond += d > cfg.radius_mi
    return None if total == 0 else beyond / total


# Feature: s10-robustness-v5, Property 10: Descriptors equal direct computation (instance part)
@pytest.mark.criteria("S10-R3.8", "S10-R5.14")
@pytest.mark.parametrize("config_id", [C.BASELINE_CELL, "S10_TAU075"])
@PBT
@given(seed=fixture_seeds)
def test_property_10_instance_descriptors_equal_direct_computation(config_id, seed):
    c = small_cell(config_id)
    # a small radius makes the distance actually bind on some pairs
    cfg = dataclasses.replace(c.config, radius_mi=2.0)
    exp = _build_exp_instance(build_instance(c, seed), cfg)
    d = instance_descriptors(exp, c.field_count)
    graph = build_graph(exp)
    assert d.eligible_edges_initial == graph.pi.size
    assert d.field_count == 4
    pitches = {(g.lat, g.lon) for g in exp.games}
    assert d.game_pitch_set_size == len(pitches)
    overlap = sum(
        1
        for i, a in enumerate(exp.games)
        for b in exp.games[i + 1 :]
        if (a.lat, a.lon) == (b.lat, b.lon) and a.start < b.end and b.start < a.end
    )
    assert d.same_pitch_overlap_pairs == overlap == same_pitch_overlap_pairs(exp.games)
    assert d.mean_eligible_players_per_game == graph.pi.size / len(exp.games)
    direct = _direct_binding_share(exp)
    if direct is None:
        assert d.distance_binding_share is None
    else:
        assert d.distance_binding_share == pytest.approx(direct, abs=1e-12)
    nearest = np.mean(
        [min(float(haversine_mi_np(p.lat, p.lon, la, lo)) for la, lo in pitches) for p in exp.players]
    )
    assert d.mean_player_nearest_pitch_mi == pytest.approx(float(nearest), abs=1e-9)
    assert distance_binding_share(exp) == d.distance_binding_share


@pytest.mark.criteria("S10-R3.8")
def test_same_pitch_overlap_counts_a_known_pair():
    inst = gen.generate(0, small_cell().scenario)
    g0 = inst.games[0]
    twin = dataclasses.replace(g0, id="twin")
    assert same_pitch_overlap_pairs((g0, twin)) == 1
    far = dataclasses.replace(twin, start=g0.end, end=g0.end + (g0.end - g0.start))
    assert same_pitch_overlap_pairs((g0, far)) == 0
