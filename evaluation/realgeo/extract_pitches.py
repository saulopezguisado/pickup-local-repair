"""Extract soccer pitches inside San Francisco from an OpenStreetMap extract (v3, D7).

Input: a Geofabrik ``.osm.pbf`` (default: ``evaluation/data/raw/california-latest.osm.pbf``)
and the Census TIGER/Line place boundaries (default: ``evaluation/data/raw/place``).

Selection, in order:

1. ``leisure=pitch`` and ``sport`` listing ``soccer`` (OSM separates several sports with ``;``).
2. Location: a node is its own point; a closed way is the mean of its node coordinates; a
   multipolygon relation is the mean of the node coordinates of its outer member ways.
3. Box: the location must lie inside the simulation box (``BBOX``, the same box as
   ``evaluation/configs/baseline.toml``). This is a fast pre-filter only.
4. City: the location must lie inside the San Francisco place polygon (TIGER place code 67000).
   The polygon is the legal boundary, which includes some bay water. Pitches are on land, so
   water inside the polygon does not add any.

Outputs (derived data, committed):

- ``evaluation/data/derived/sf_soccer_pitches.csv``: ``kind, osm_id, name, lat, lon``, where
  ``kind`` is ``node``, ``way``, or ``relation``;
- ``evaluation/data/derived/sf_soccer_pitches.manifest.json``: source files and checksums,
  the boundary used, counts at each step, the software versions, and the licence.

Licence: OpenStreetMap data is under the ODbL. The derived CSV carries the attribution, and
it must be shared under the ODbL if it is published.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import osmium
import shapefile
from shapely.geometry import Point, shape

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PBF = ROOT / "evaluation" / "data" / "raw" / "california-latest.osm.pbf"
DEFAULT_PLACE_DIR = ROOT / "evaluation" / "data" / "raw" / "place"
OUT_DIR = ROOT / "evaluation" / "data" / "derived"

# Same box as evaluation/configs/baseline.toml: (min_lat, min_lon, max_lat, max_lon).
BBOX = (37.70, -122.52, 37.83, -122.36)
CITY_PLACEFP = "67000"  # TIGER place code for San Francisco city (verified: NAME "San Francisco")

LICENCE = "Contains information from OpenStreetMap, (c) OpenStreetMap contributors, ODbL 1.0"


def _is_soccer(tags) -> bool:
    if tags.get("leisure") != "pitch":
        return False
    return "soccer" in [s.strip() for s in tags.get("sport", "").split(";")]


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_city_polygon(place_dir: Path):
    """Return ``(geometry, record)`` for the San Francisco place polygon."""
    shp = next(place_dir.glob("*.shp"))
    reader = shapefile.Reader(str(shp))
    for rec, shp_obj in zip(reader.records(), reader.shapes()):
        if rec["PLACEFP"] == CITY_PLACEFP and rec["NAME"] == "San Francisco":
            return shape(shp_obj.__geo_interface__), {
                "source": shp.name,
                "placefp": rec["PLACEFP"],
                "geoid": rec["GEOID"],
                "aland_km2": round(rec["ALAND"] / 1e6, 1),
                "awater_km2": round(rec["AWATER"] / 1e6, 1),
            }
    raise ValueError("San Francisco place (PLACEFP 67000) not found in the boundary file")


class _RelationScan(osmium.SimpleHandler):
    """Pass 1: find soccer multipolygon relations and the ids of their outer ways."""

    def __init__(self) -> None:
        super().__init__()
        self.relations: dict[int, dict] = {}

    def relation(self, r) -> None:
        if not _is_soccer(r.tags):
            return
        outer = [m.ref for m in r.members if m.type == "w" and m.role == "outer"]
        self.relations[r.id] = {"name": r.tags.get("name", ""), "outer_ways": outer}


class _PitchHandler(osmium.SimpleHandler):
    """Pass 2: collect coordinates of soccer nodes, soccer ways, and member ways."""

    def __init__(self, member_way_ids: set[int]) -> None:
        super().__init__()
        self.member_way_ids = member_way_ids
        self.nodes: list[tuple] = []
        self.ways: list[tuple] = []
        self.member_way_coords: dict[int, list[tuple[float, float]]] = {}

    def node(self, n) -> None:
        if _is_soccer(n.tags) and n.location.valid():
            self.nodes.append((n.id, n.tags.get("name", ""), n.location.lat, n.location.lon))

    def way(self, w) -> None:
        # Each node counts once: a closed way repeats its first node at the end.
        unique = {nd.ref: (nd.location.lat, nd.location.lon) for nd in w.nodes if nd.location.valid()}
        coords = list(unique.values())
        if w.id in self.member_way_ids:
            self.member_way_coords[w.id] = coords
        if _is_soccer(w.tags) and coords:
            lat = sum(c[0] for c in coords) / len(coords)
            lon = sum(c[1] for c in coords) / len(coords)
            self.ways.append((w.id, w.tags.get("name", ""), lat, lon))


def extract(pbf: Path, city, box=BBOX, out_dir: Path | None = None, source_info: dict | None = None) -> dict:
    """Run the extraction and return the manifest. Writes outputs when ``out_dir`` is set."""
    scan = _RelationScan()
    scan.apply_file(str(pbf))  # pass 1: relations (no coordinates needed)

    member_ids = {wid for rel in scan.relations.values() for wid in rel["outer_ways"]}
    handler = _PitchHandler(member_ids)
    handler.apply_file(str(pbf), locations=True)  # pass 2: coordinates (locations cached)

    min_lat, min_lon, max_lat, max_lon = box
    candidates: list[tuple] = []  # (kind, osm_id, name, lat, lon)
    for oid, name, lat, lon in handler.nodes:
        candidates.append(("node", oid, name, lat, lon))
    for oid, name, lat, lon in handler.ways:
        candidates.append(("way", oid, name, lat, lon))

    unlocated = 0
    for rid, rel in scan.relations.items():
        pts = [c for wid in rel["outer_ways"] for c in handler.member_way_coords.get(wid, [])]
        if not pts:
            unlocated += 1
            continue
        lat = sum(p[0] for p in pts) / len(pts)
        lon = sum(p[1] for p in pts) / len(pts)
        candidates.append(("relation", rid, rel["name"], lat, lon))

    kinds = ("node", "way", "relation")
    outside_box = {k: 0 for k in kinds}
    outside_city = {k: 0 for k in kinds}
    rows: list[tuple] = []
    for kind, oid, name, lat, lon in candidates:
        if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
            outside_box[kind] += 1
            continue
        if not city.covers(Point(lon, lat)):
            outside_city[kind] += 1
            continue
        rows.append((kind, oid, name, round(lat, 7), round(lon, 7)))
    rows.sort(key=lambda r: (r[0], r[1]))

    manifest = {
        "source_file": pbf.name,
        "source_md5": _digest(pbf, "md5"),
        "source_sha256": _digest(pbf, "sha256"),
        "source_bytes": pbf.stat().st_size,
        "boundary": {"kind": "TIGER/Line place (legal boundary)", **(source_info or {})},
        "box_min_lat_min_lon_max_lat_max_lon": list(box),
        "selection": "leisure=pitch and sport contains 'soccer'",
        "candidates_before_filters": len(candidates),
        "outside_box_skipped_by_kind": outside_box,
        "outside_city_skipped_by_kind": outside_city,
        "relations_found": len(scan.relations),
        "relations_unlocated_skipped": unlocated,
        "rows_written": len(rows),
        "rows_by_kind": {k: sum(1 for r in rows if r[0] == k) for k in ("node", "way", "relation")},
        "licence": LICENCE,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "osmium_version": importlib.metadata.version("osmium"),
        "shapely_version": importlib.metadata.version("shapely"),
        "pyshp_version": importlib.metadata.version("pyshp"),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "sf_soccer_pitches.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["kind", "osm_id", "name", "lat", "lon"])
            writer.writerows(rows)
        (out_dir / "sf_soccer_pitches.manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


def main(argv: list[str]) -> int:
    pbf = Path(argv[1]) if len(argv) > 1 else DEFAULT_PBF
    place_dir = Path(argv[2]) if len(argv) > 2 else DEFAULT_PLACE_DIR
    if not pbf.exists() or not place_dir.exists():
        print(f"missing input: {pbf} or {place_dir}", file=sys.stderr)
        return 2
    city, info = load_city_polygon(place_dir)
    manifest = extract(pbf, city, BBOX, OUT_DIR, info)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
