"""Tests for the San Francisco placement region in the Generator (v3, D14).

Players and game fields must lie inside the San Francisco city boundary and on land, and the
region must be recorded in the metadata so the round trip reproduces the same Instance.
"""

from __future__ import annotations

import csv
import dataclasses
import json

import pytest

from engine import ValidationError, dumps, loads
from evaluation import generator as gen
from evaluation.realgeo.region import PITCHES_CSV, load_region


def _baseline_like(**overrides) -> gen.ScenarioParams:
    base = gen.ScenarioParams(
        name="sf-region-test",
        n_players=80,
        n_games=6,
        bbox=(37.70, -122.52, 37.83, -122.36),
        location="clustered",
        n_clusters=4,
        cluster_sd_mi=2.0,
        mixed_uniform_frac=0.3,
        n_fields=6,
        kickoff_slots=(("weekday_evening", 1.0), ("weekend_morning", 1.0)),
        durations_min=(60, 90),
        availability="medium",
        format_mix={"5v5": 1.0},
        formats={"5v5": (8, 10)},
        horizon_days=7,
        epoch_utc="2025-06-02T00:00:00Z",
        region="sf_city_land",
    )
    return dataclasses.replace(base, **overrides)


def test_default_region_is_box_only():
    params = dataclasses.replace(_baseline_like(), region="bbox")
    assert params.region == "bbox"
    assert gen.ScenarioParams.__dataclass_fields__["region"].default == "bbox"


@pytest.mark.parametrize("location", ["uniform", "clustered", "mixed"])
def test_players_and_fields_lie_inside_city_and_on_land(location):
    region = load_region("sf_city_land")
    inst = gen.generate(1000, _baseline_like(location=location))
    outside_players = [p.id for p in inst.players if not region.contains(p.lat, p.lon)]
    assert outside_players == []
    field_points = {(g.lat, g.lon) for g in inst.games}
    assert field_points, "the Instance must contain games with field locations"
    assert all(region.contains(lat, lon) for lat, lon in field_points)


def test_every_game_field_is_a_real_pitch():
    """D16: game fields come from the 97 OpenStreetMap soccer pitches, never invented points."""
    with PITCHES_CSV.open(newline="", encoding="utf-8") as fh:
        pitches = {(round(float(r["lat"]), 7), round(float(r["lon"]), 7)) for r in csv.DictReader(fh)}
    assert len(pitches) == 97
    params = _baseline_like(n_fields=8)
    inst = gen.generate(1000, params)
    field_points = {(round(g.lat, 7), round(g.lon, 7)) for g in inst.games}
    assert field_points <= pitches
    assert 1 <= len(field_points) <= 8


def test_too_many_fields_for_the_pitch_list_is_rejected():
    with pytest.raises(ValidationError) as info:
        gen.generate(1000, _baseline_like(n_fields=98))
    assert "n_fields" in str(info.value)


def test_same_seed_gives_identical_instance():
    params = _baseline_like()
    assert dumps(gen.generate(1000, params)) == dumps(gen.generate(1000, params))


def test_region_round_trips_through_metadata():
    params = _baseline_like()
    inst = gen.generate(1000, params)
    assert inst.metadata["scenario"]["region"] == "sf_city_land"
    seed2, params2 = gen.params_from_metadata(inst.metadata)
    assert params2.region == "sf_city_land"
    assert dumps(gen.generate(seed2, params2)) == dumps(inst)


def test_real_geography_instance_cites_its_sources():
    """V3.9: a real-geography Instance carries the OSM, ACS and TIGER citations from the manifests."""
    inst = gen.generate(1000, _baseline_like())
    cit = inst.metadata["citations"]
    pitches = json.loads(PITCHES_CSV.with_name("sf_soccer_pitches.manifest.json").read_text("utf-8"))
    bg = json.loads(PITCHES_CSV.with_name("sf_block_groups.manifest.json").read_text("utf-8"))
    assert cit["osm"]["licence"] == pitches["licence"]
    assert "Contains information from OpenStreetMap, (c) OpenStreetMap contributors" in cit["osm"]["licence"]
    assert "ODbL 1.0" in cit["osm"]["licence"]
    assert cit["osm"]["date_utc"] == pitches["generated_utc"]
    assert cit["osm"]["date_kind"] == "generated"
    assert cit["acs"]["dataset"] == bg["acs_dataset"] == "2024 acs/acs5"
    assert cit["acs"]["date_utc"] == bg["retrieved_utc"]
    assert cit["acs"]["date_kind"] == "retrieved"
    assert cit["tiger"]["source"] == bg["tiger_source"] == "tl_2023_06_bg.shp"
    assert loads(dumps(inst)).metadata["citations"] == cit


def test_unknown_region_is_rejected_naming_the_field():
    with pytest.raises(ValidationError) as info:
        gen.generate(1000, _baseline_like(region="moon"))
    assert "region" in str(info.value)
