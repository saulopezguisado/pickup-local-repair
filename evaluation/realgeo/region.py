"""Placement region for the San Francisco baseline (v3, D14).

Players and cluster centres may only sit inside the San Francisco city boundary and on land.
The boundary is the TIGER/Line place outline, which includes bay water, so the land mask from
``land_mask`` is applied on top of it. Cluster centres follow block-group population (D15).
Game fields are real soccer pitches (D16).

Outputs (derived data, committed):

- ``evaluation/data/derived/sf_city_boundary.wkt``: the place polygon in lon/lat (WKT);
- ``evaluation/data/derived/sf_city_boundary.manifest.json``: source file, PLACEFP, licence.

The U.S. Census Bureau publishes TIGER/Line data in the public domain.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import importlib.metadata
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from shapely import wkt
from shapely.geometry import Point

from evaluation.manifest import manifest_path_for
from evaluation.realgeo.extract_pitches import DEFAULT_PLACE_DIR, OUT_DIR, load_city_polygon
from evaluation.realgeo.land_mask import LandMask

CITY_WKT = OUT_DIR / "sf_city_boundary.wkt"
BLOCK_GROUPS_CSV = OUT_DIR / "sf_block_groups.csv"
PITCHES_CSV = OUT_DIR / "sf_soccer_pitches.csv"
REGION_NAMES = ("bbox", "sf_city_land")
_MAX_CENTRE_ATTEMPTS = 100_000
TIGER_LICENCE = "U.S. Census Bureau TIGER/Line, public domain (U.S. government work)"


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_city_boundary(place_dir: Path = DEFAULT_PLACE_DIR, out_dir: Path | None = None) -> dict:
    """Write the San Francisco place polygon as WKT and return its manifest."""
    geom, info = load_city_polygon(place_dir)
    shp = next(place_dir.glob("*.shp"))
    manifest = {
        "source_file": shp.name,
        "source_md5": _digest(shp, "md5"),
        "boundary": {"kind": "TIGER/Line place (legal boundary, includes bay water)", **info},
        "geometry_type": geom.geom_type,
        "bounds_min_lon_min_lat_max_lon_max_lat": [round(v, 7) for v in geom.bounds],
        "licence": TIGER_LICENCE,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "shapely_version": importlib.metadata.version("shapely"),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sf_city_boundary.wkt").write_text(geom.wkt + "\n", encoding="utf-8")
        (out_dir / "sf_city_boundary.manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


class SFCityLand:
    """San Francisco placement region: inside the city boundary and on land (D14).

    It also holds the block-group polygons and populations (D15) used to choose cluster centres.
    """

    def __init__(
        self,
        city,
        mask: LandMask,
        block_groups: list[tuple[str, float, object]],
        pitches: list[tuple[float, float]],
    ) -> None:
        self._city = city
        self._mask = mask
        self._polys = [poly for _, _, poly in block_groups]
        pops = np.array([float(pop) for _, pop, _ in block_groups], dtype=float)
        if pops.sum() <= 0:
            raise ValueError("block-group populations sum to zero")
        self._weights = pops / pops.sum()
        if not pitches:
            raise ValueError("no soccer pitches loaded")
        self._pitch_lats = np.array([p[0] for p in pitches], dtype=float)
        self._pitch_lons = np.array([p[1] for p in pitches], dtype=float)

    @property
    def n_pitches(self) -> int:
        """Number of real pitches available as field locations (D16)."""
        return int(self._pitch_lats.size)

    @classmethod
    def from_files(
        cls,
        wkt_path: Path = CITY_WKT,
        bg_path: Path = BLOCK_GROUPS_CSV,
        pitch_path: Path = PITCHES_CSV,
    ) -> "SFCityLand":
        city = wkt.loads(wkt_path.read_text(encoding="utf-8"))
        groups: list[tuple[str, float, object]] = []
        with bg_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                groups.append((row["geoid"], float(row["population"]), wkt.loads(row["wkt"])))
        pitches: list[tuple[float, float]] = []
        with pitch_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pitches.append((float(row["lat"]), float(row["lon"])))
        return cls(city, LandMask.from_csv(), groups, pitches)

    def sample_fields(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Choose ``n`` distinct real pitches uniformly at random (D16).

        Each seed selects its own field set from the OpenStreetMap soccer pitches inside the
        city boundary. Every pitch was checked to lie on land (see ``test_land_mask``).
        """
        if n > self.n_pitches:
            raise ValueError(f"n_fields {n} exceeds the {self.n_pitches} available pitches")
        idx = rng.choice(self.n_pitches, size=n, replace=False)
        return self._pitch_lats[idx].copy(), self._pitch_lons[idx].copy()

    def contains(self, lat: float, lon: float) -> bool:
        """Raises ``ValueError`` outside the coastline search box; callers check the box first."""
        if not self._city.covers(Point(lon, lat)):
            return False
        is_land, _ = self._mask.classify(lat, lon)
        return is_land

    def sample_centres(self, rng: np.random.Generator, n: int, bbox) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``n`` cluster centres (D15).

        Each centre picks a block group with probability proportional to its ACS population,
        then a point drawn uniformly over that block group's land inside the city and the box.
        Every centre therefore lies on land, and the choice of block group follows population.
        """
        min_lat, min_lon, max_lat, max_lon = bbox
        lats = np.empty(n)
        lons = np.empty(n)
        for i in range(n):
            g = int(rng.choice(len(self._weights), p=self._weights))
            poly = self._polys[g]
            min_x, min_y, max_x, max_y = poly.bounds
            for _ in range(_MAX_CENTRE_ATTEMPTS):
                lon = float(rng.uniform(min_x, max_x))
                lat = float(rng.uniform(min_y, max_y))
                if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
                    continue
                if not poly.covers(Point(lon, lat)):
                    continue
                if not self.contains(lat, lon):
                    continue
                lats[i] = lat
                lons[i] = lon
                break
            else:
                raise RuntimeError(
                    f"no land point found in block group {g} after {_MAX_CENTRE_ATTEMPTS} attempts"
                )
        return lats, lons


@functools.lru_cache(maxsize=None)
def load_region(name: str) -> SFCityLand | None:
    """Return the region object for ``name``. ``"bbox"`` returns ``None`` (box clipping only)."""
    if name == "bbox":
        return None
    if name == "sf_city_land":
        return SFCityLand.from_files()
    raise ValueError(f"unknown region {name!r}; valid: {', '.join(REGION_NAMES)}")


def _derived_manifest(data: Path) -> dict:
    """Read the ``.manifest.json`` sidecar of a derived file. A missing sidecar raises."""
    sidecar = manifest_path_for(data)
    if not sidecar.is_file():
        raise FileNotFoundError(f"real-geography manifest missing: {sidecar}")
    return json.loads(sidecar.read_text(encoding="utf-8"))


def real_geography_citations() -> dict[str, dict[str, str]]:
    """Source citations for the real-geography inputs, read from the derived manifests (V3.9).

    The OpenStreetMap pitch list gives its ODbL licence and generation time. The derived
    manifests record no OpenStreetMap download time, so its ``date_kind`` is ``generated``.
    The ACS 2024 population and TIGER/Line 2023 block groups give their dataset names,
    licences and the retrieval time recorded in the block-group manifest.
    """
    osm = _derived_manifest(PITCHES_CSV)
    bg = _derived_manifest(BLOCK_GROUPS_CSV)
    return {
        "osm": {
            "file": PITCHES_CSV.name,
            "licence": osm["licence"],
            "date_utc": osm["generated_utc"],
            "date_kind": "generated",
        },
        "acs": {
            "file": BLOCK_GROUPS_CSV.name,
            "dataset": bg["acs_dataset"],
            "variable": bg["acs_variable"],
            "licence": bg["licence_acs"],
            "date_utc": bg["retrieved_utc"],
            "date_kind": "retrieved",
        },
        "tiger": {
            "file": BLOCK_GROUPS_CSV.name,
            "source": bg["tiger_source"],
            "licence": bg["licence_tiger"],
            "date_utc": bg["retrieved_utc"],
            "date_kind": "retrieved",
        },
    }


def main(argv: list[str]) -> int:
    place_dir = Path(argv[1]) if len(argv) > 1 else DEFAULT_PLACE_DIR
    manifest = extract_city_boundary(place_dir, OUT_DIR)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
