"""Land mask for the San Francisco simulation (v3, D14 input).

Land is decided from OpenStreetMap coastline ways (``natural=coastline``) in the California
extract. OSM convention: land is on the LEFT of each coastline way and water is on the RIGHT.
For a point, the nearest coastline segment decides the side: the point is land when it lies
to the left of that segment. Inland water such as lakes is not coastline, so it counts as
land. The Pacific and the bay count as water.

Two steps:

1. ``extract_coastline``: read the coastline ways that touch the search box (the simulation
   box plus a margin) from the ``.osm.pbf`` and write them to a derived CSV. Run once.
2. ``LandMask``: load that CSV and answer ``classify(lat, lon)``. Runtime code uses only the
   derived CSV, so the raw extract is not needed.

Outputs (derived data, committed):

- ``evaluation/data/derived/sf_coastline.csv``: ``way_id, seq, lat, lon``;
- ``evaluation/data/derived/sf_coastline.manifest.json``: source checksums, boxes, counts, licence.

Licence: OpenStreetMap data is under the ODbL. Attribution is in the manifest.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import osmium
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from evaluation.realgeo.extract_pitches import BBOX, DEFAULT_PBF, LICENCE, OUT_DIR

MARGIN_DEG = 0.10  # about 8 to 11 km around the simulation box

# Local equirectangular projection in metres. Error is far below 0.1 % over the box.
LAT0 = 37.77
LON0 = -122.44
M_PER_DEG_LAT = 110_574.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))


class AmbiguousSideError(ValueError):
    """The nearest coastline point is a vertex whose adjacent segments disagree on the side."""


class UnsafeDistanceError(ValueError):
    """The nearest loaded coastline is not guaranteed to be the true nearest coastline."""


def search_box() -> tuple[float, float, float, float]:
    """Box within which coastline ways were loaded: the simulation box plus ``MARGIN_DEG``."""
    min_lat, min_lon, max_lat, max_lon = BBOX
    return (min_lat - MARGIN_DEG, min_lon - MARGIN_DEG, max_lat + MARGIN_DEG, max_lon + MARGIN_DEG)


def _proj(lat: float, lon: float) -> tuple[float, float]:
    return ((lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT)


def _ccw_angle(ax: float, ay: float, bx: float, by: float) -> float:
    """Counterclockwise angle in [0, 2*pi) from vector a to vector b."""
    return math.atan2(ax * by - ay * bx, ax * bx + ay * by) % (2.0 * math.pi)


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _CoastHandler(osmium.SimpleHandler):
    """Collect every natural=coastline way whose bounding box touches the search box."""

    def __init__(self, search: tuple[float, float, float, float]) -> None:
        super().__init__()
        self.search = search  # (min_lat, min_lon, max_lat, max_lon)
        self.ways: list[tuple[int, list[tuple[float, float]]]] = []
        self.coastline_ways_seen = 0

    def way(self, w) -> None:
        if w.tags.get("natural") != "coastline":
            return
        self.coastline_ways_seen += 1
        coords = [(nd.location.lat, nd.location.lon) for nd in w.nodes if nd.location.valid()]
        if len(coords) < 2:
            return
        lats = [c[0] for c in coords]
        lons = [c[1] for c in coords]
        s_min_lat, s_min_lon, s_max_lat, s_max_lon = self.search
        touches = not (
            max(lats) < s_min_lat
            or min(lats) > s_max_lat
            or max(lons) < s_min_lon
            or min(lons) > s_max_lon
        )
        if touches:
            self.ways.append((w.id, coords))


def extract_coastline(pbf: Path, box=BBOX, out_dir: Path | None = None) -> dict:
    """Read coastline ways near ``box`` from ``pbf``. Writes the derived CSV when ``out_dir`` is set."""
    search = search_box()
    handler = _CoastHandler(search)
    handler.apply_file(str(pbf), locations=True)

    n_nodes = sum(len(c) for _, c in handler.ways)
    manifest = {
        "source_file": pbf.name,
        "source_md5": _digest(pbf, "md5"),
        "source_sha256": _digest(pbf, "sha256"),
        "box_min_lat_min_lon_max_lat_max_lon": list(box),
        "margin_deg": MARGIN_DEG,
        "search_box_min_lat_min_lon_max_lat_max_lon": list(search),
        "coastline_ways_in_extract": handler.coastline_ways_seen,
        "coastline_ways_written": len(handler.ways),
        "coastline_nodes_written": n_nodes,
        "convention": "land on the left of each way (OSM wiki); water on the right",
        "inland_water": "not modelled: lakes and other natural=water count as land",
        "licence": LICENCE,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "osmium_version": importlib.metadata.version("osmium"),
        "shapely_version": importlib.metadata.version("shapely"),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "sf_coastline.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["way_id", "seq", "lat", "lon"])
            for way_id, coords in handler.ways:
                for seq, (lat, lon) in enumerate(coords):
                    writer.writerow([way_id, seq, round(lat, 7), round(lon, 7)])
        (out_dir / "sf_coastline.manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


class LandMask:
    """Answers whether a point is land, from coastline ways loaded for ``search_box()``."""

    def __init__(self, ways: list[list[tuple[float, float]]]) -> None:
        self._segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for coords in ways:
            pts = [_proj(lat, lon) for lat, lon in coords]
            for a, b in zip(pts, pts[1:]):
                if a != b:
                    self._segs.append((a, b))
        if not self._segs:
            raise ValueError("no coastline segments loaded")
        self._tree = STRtree([LineString([a, b]) for a, b in self._segs])
        self._search = search_box()

    @classmethod
    def from_csv(cls, path: Path = OUT_DIR / "sf_coastline.csv") -> "LandMask":
        ways: dict[str, list[tuple[float, float]]] = {}
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ways.setdefault(row["way_id"], []).append((float(row["lat"]), float(row["lon"])))
        return cls(list(ways.values()))

    def classify(self, lat: float, lon: float) -> tuple[bool, float]:
        """Return ``(is_land, distance_to_coast_m)`` for a point inside the search box.

        Raises ``ValueError`` outside the search box, ``UnsafeDistanceError`` when the nearest
        loaded coastline could be beaten by a way that was not loaded, and
        ``AmbiguousSideError`` when the nearest point is a vertex and its segments disagree.
        """
        s_min_lat, s_min_lon, s_max_lat, s_max_lon = self._search
        if not (s_min_lat <= lat <= s_max_lat and s_min_lon <= lon <= s_max_lon):
            raise ValueError(f"({lat}, {lon}) is outside the coastline search box")

        # Any way not loaded lies outside the search box, so it is at least this far away.
        safe_m = min(
            (lat - s_min_lat) * M_PER_DEG_LAT,
            (s_max_lat - lat) * M_PER_DEG_LAT,
            (lon - s_min_lon) * M_PER_DEG_LON,
            (s_max_lon - lon) * M_PER_DEG_LON,
        )

        px, py = _proj(lat, lon)
        point = Point(px, py)
        _, dists = self._tree.query_nearest(point, return_distance=True)
        approx = float(min(dists))
        # Every segment within 1 m of the closest distance, so ties at a shared vertex are kept.
        candidates = []  # (dist, t, cross, clamped_x, clamped_y, dx, dy)
        for i in self._tree.query(point.buffer(approx + 1.0)):
            (ax, ay), (bx, by) = self._segs[int(i)]
            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy
            t = ((px - ax) * dx + (py - ay) * dy) / length2
            t_c = min(max(t, 0.0), 1.0)
            qx, qy = ax + t_c * dx, ay + t_c * dy
            dist = math.hypot(px - qx, py - qy)
            cross = dx * (py - ay) - dy * (px - ax)  # > 0 means the point is left of the way
            candidates.append((dist, t, cross, qx, qy, dx, dy))

        d_min = min(c[0] for c in candidates)
        if d_min >= safe_m:
            raise UnsafeDistanceError(
                f"nearest loaded coastline {d_min:.0f} m is not below the safe radius {safe_m:.0f} m"
            )
        if d_min < 1e-6:
            raise AmbiguousSideError(f"point lies on the coastline at ({lat}, {lon})")
        near = [c for c in candidates if c[0] <= d_min + 1e-6]

        # Nearest point inside one segment: the side of that segment decides.
        inside = [c for c in near if 0.0 < c[1] < 1.0]
        if inside:
            sides = {c[2] > 0 for c in inside}
            if len(sides) != 1:
                raise AmbiguousSideError(f"coastline segments disagree on the side at ({lat}, {lon})")
            return sides.pop(), d_min

        # Nearest point is a shared vertex v: the incoming segment ends at v, the outgoing one starts at v.
        # Walking the coast u -> v -> w with land on the left, a point is land when its direction from v
        # lies counterclockwise from the outgoing direction and before the direction back to u.
        incoming = [c for c in near if c[1] >= 1.0]
        outgoing = [c for c in near if c[1] <= 0.0]
        if len(incoming) != 1 or len(outgoing) != 1:
            raise AmbiguousSideError(f"nearest coastline vertex is not a simple corner at ({lat}, {lon})")
        _, _, _, vx, vy, in_dx, in_dy = incoming[0]
        _, _, _, wx, wy, out_dx, out_dy = outgoing[0]
        if math.hypot(vx - wx, vy - wy) > 1e-6:
            raise AmbiguousSideError(f"incoming and outgoing segments do not meet at ({lat}, {lon})")
        qx, qy = px - vx, py - vy
        back_dx, back_dy = -in_dx, -in_dy  # direction from v back toward u
        ang_q = _ccw_angle(out_dx, out_dy, qx, qy)
        ang_back = _ccw_angle(out_dx, out_dy, back_dx, back_dy)
        return ang_q < ang_back, d_min


def main(argv: list[str]) -> int:
    pbf = Path(argv[1]) if len(argv) > 1 else DEFAULT_PBF
    if not pbf.exists():
        print(f"missing input: {pbf}", file=sys.stderr)
        return 2
    manifest = extract_coastline(pbf, BBOX, OUT_DIR)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
