"""Tests for the San Francisco pitch extraction (v3, D7).

A small OpenStreetMap file is written with known objects, so every selection rule has a
known expected outcome. This covers the point-mapped path (nodes), which the real extract
did not exercise, and the multipolygon relations (located through their outer ways).
"""

from __future__ import annotations

import csv
import json

import osmium
import pytest
from shapely.geometry import Polygon

from evaluation.realgeo.extract_pitches import extract


def _write_fixture(path):
    w = osmium.SimpleWriter(str(path))
    # Inside the city polygon and the box: lon -122.42..-122.39, lat 37.74..37.77.
    for nid, lon, lat in [(1, -122.40, 37.75), (2, -122.41, 37.75), (3, -122.41, 37.76), (4, -122.40, 37.76)]:
        w.add_node(osmium.osm.mutable.Node(id=nid, location=(lon, lat), tags={}))
    # Point pitch inside: expected to be kept as a node.
    w.add_node(osmium.osm.mutable.Node(id=7, location=(-122.395, 37.745), tags={"leisure": "pitch", "sport": "soccer", "name": "Point inside"}))
    # Point pitch outside the city polygon: expected to be dropped.
    w.add_node(osmium.osm.mutable.Node(id=5, location=(-122.45, 37.72), tags={"leisure": "pitch", "sport": "soccer", "name": "Point outside"}))
    # Pitch for a different sport: expected to be dropped.
    w.add_node(osmium.osm.mutable.Node(id=6, location=(-122.395, 37.755), tags={"leisure": "pitch", "sport": "tennis"}))
    # Multi-sport tag that includes soccer: expected to be kept.
    w.add_node(osmium.osm.mutable.Node(id=8, location=(-122.398, 37.758), tags={"leisure": "pitch", "sport": "soccer;american_football"}))
    # Closed way pitch inside: expected to be kept as a way.
    w.add_way(osmium.osm.mutable.Way(id=10, tags={"leisure": "pitch", "sport": "soccer", "name": "Way inside"}, nodes=[1, 2, 3, 4, 1]))
    # Outer way of a relation that lies outside the city: relation expected to be dropped.
    w.add_node(osmium.osm.mutable.Node(id=9, location=(-122.46, 37.72), tags={}))
    w.add_node(osmium.osm.mutable.Node(id=11, location=(-122.47, 37.72), tags={}))
    w.add_node(osmium.osm.mutable.Node(id=12, location=(-122.47, 37.73), tags={}))
    w.add_way(osmium.osm.mutable.Way(id=11, tags={}, nodes=[9, 11, 12, 9]))
    # Multipolygon relation whose outer way is inside: expected to be kept as a relation.
    w.add_relation(osmium.osm.mutable.Relation(id=20, tags={"type": "multipolygon", "leisure": "pitch", "sport": "soccer", "name": "Relation inside"}, members=[("w", 10, "outer")]))
    # Multipolygon relation outside the city: expected to be dropped.
    w.add_relation(osmium.osm.mutable.Relation(id=21, tags={"type": "multipolygon", "leisure": "pitch", "sport": "soccer"}, members=[("w", 11, "outer")]))
    w.close()


@pytest.fixture
def city():
    # A rectangle around the inside objects. It excludes the points near -122.45 and -122.47.
    return Polygon([(-122.42, 37.74), (-122.39, 37.74), (-122.39, 37.77), (-122.42, 37.77)])


def test_extraction_keeps_only_soccer_pitches_inside_the_city(tmp_path, city):
    pbf = tmp_path / "fixture.osm.pbf"
    _write_fixture(pbf)
    out = tmp_path / "out"
    manifest = extract(pbf, city, box=(37.70, -122.52, 37.83, -122.36), out_dir=out, source_info={"source": "test polygon"})

    with (out / "sf_soccer_pitches.csv").open(encoding="utf-8") as fh:
        rows = {(r["kind"], int(r["osm_id"])) for r in csv.DictReader(fh)}

    # Point pitches (node 7 and multi-sport node 8), closed way 10, and relation 20 are kept.
    assert rows == {("node", 7), ("node", 8), ("way", 10), ("relation", 20)}

    # Node 5 and relation 21 are outside the city, node 6 is not soccer.
    assert manifest["outside_city_skipped_by_kind"] == {"node": 1, "way": 0, "relation": 1}
    assert manifest["rows_by_kind"] == {"node": 2, "way": 1, "relation": 1}
    assert manifest["relations_found"] == 2
    assert manifest["relations_unlocated_skipped"] == 0


def test_relation_is_placed_at_the_mean_of_its_outer_way(tmp_path, city):
    pbf = tmp_path / "fixture.osm.pbf"
    _write_fixture(pbf)
    out = tmp_path / "out"
    extract(pbf, city, box=(37.70, -122.52, 37.83, -122.36), out_dir=out, source_info={})
    with (out / "sf_soccer_pitches.csv").open(encoding="utf-8") as fh:
        rel = next(r for r in csv.DictReader(fh) if r["kind"] == "relation")
    # Way 10 nodes: (-122.40, 37.75), (-122.41, 37.75), (-122.41, 37.76), (-122.40, 37.76).
    assert float(rel["lon"]) == pytest.approx(-122.405, abs=1e-6)
    assert float(rel["lat"]) == pytest.approx(37.755, abs=1e-6)


def test_manifest_records_sources_and_versions(tmp_path, city):
    pbf = tmp_path / "fixture.osm.pbf"
    _write_fixture(pbf)
    out = tmp_path / "out"
    extract(pbf, city, box=(37.70, -122.52, 37.83, -122.36), out_dir=out, source_info={"placefp": "67000"})
    data = json.loads((out / "sf_soccer_pitches.manifest.json").read_text(encoding="utf-8"))
    assert data["source_sha256"] and data["source_md5"]
    assert data["boundary"]["placefp"] == "67000"
    assert "ODbL" in data["licence"]
    assert data["osmium_version"]
