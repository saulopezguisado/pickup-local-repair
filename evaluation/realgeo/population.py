"""San Francisco block-group population (v3, D7, D15).

Joins two public sources by GEOID:

- U.S. Census Bureau American Community Survey 5-year estimates, total population
  (table B01003, variable B01003_001E), fetched from the Census Data API with the key in
  ``.env`` (see ``census.py``);
- TIGER/Line 2023 block-group polygons (``tl_2023_06_bg``), San Francisco County (06075).

Output (derived data, committed):

- ``evaluation/data/derived/sf_block_groups.csv``: ``geoid, population, wkt``;
- ``evaluation/data/derived/sf_block_groups.manifest.json``: ACS vintage, variable, retrieval
  time, counts, source checksums, and licence. The API key is never written to the manifest.

Both sources are U.S. government works in the public domain.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import ssl
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import certifi
import shapefile
from shapely.geometry import shape

from evaluation.realgeo.census import load_census_key
from evaluation.realgeo.extract_pitches import OUT_DIR, ROOT

ACS_YEAR = 2024  # latest ACS 5-year release available on the Census API when checked (2026-11-10)
ACS_DATASET = "acs/acs5"
ACS_VARIABLE = "B01003_001E"  # "Estimate!!Total", table B01003 "Total Population"
STATE_FIPS = "06"
COUNTY_FIPS = "075"  # San Francisco County
TIGER_DIR = ROOT / "evaluation" / "data" / "raw" / "bg"
TIGER_STEM = "tl_2023_06_bg"
TIGER_LICENCE = "U.S. Census Bureau TIGER/Line, public domain (U.S. government work)"
ACS_LICENCE = "U.S. Census Bureau ACS, public domain (U.S. government work); Census API terms apply"
MISSING_CODES = {-666666666, -999999999, -888888888, -555555555, -333333333, -222222222}


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def acs_url(key: str, year: int = ACS_YEAR) -> str:
    return (
        f"https://api.census.gov/data/{year}/{ACS_DATASET}"
        f"?get=NAME,{ACS_VARIABLE}&for=block%20group:*"
        f"&in=state:{STATE_FIPS}&in=county:{COUNTY_FIPS}&in=tract:*&key={key}"
    )


def fetch_acs_population(key: str, year: int = ACS_YEAR) -> dict[str, int]:
    """Return ``{GEOID: population}`` for every San Francisco block group in the ACS.

    The request URL contains the key, so errors are re-raised without the URL.
    """
    ctx = ssl.create_default_context(cafile=certifi.where())
    try:
        with urllib.request.urlopen(acs_url(key, year), context=ctx, timeout=120) as resp:
            rows = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Census API returned HTTP {exc.code} for ACS {year}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Census API request failed: {type(exc.reason).__name__}") from None

    header = rows[0]
    if header[:2] != ["NAME", ACS_VARIABLE]:
        raise RuntimeError(f"unexpected Census API header: {header}")
    pop: dict[str, int] = {}
    for row in rows[1:]:
        value = int(row[1])
        if value in MISSING_CODES or value < 0:
            raise RuntimeError(f"missing or negative population code for GEOID {row[2:]}")
        geoid = row[header.index("state")] + row[header.index("county")] + row[header.index("tract")] + row[header.index("block group")]
        if geoid in pop:
            raise RuntimeError(f"duplicate GEOID {geoid} in ACS response")
        pop[geoid] = value
    return pop


def read_tiger_block_groups(tiger_dir: Path = TIGER_DIR) -> dict[str, object]:
    """Return ``{GEOID: polygon}`` for San Francisco block groups from the TIGER/Line shapefile."""
    shp = tiger_dir / f"{TIGER_STEM}.shp"
    reader = shapefile.Reader(str(shp))
    out: dict[str, object] = {}
    for rec, shp_obj in zip(reader.records(), reader.shapes()):
        if rec["STATEFP"] == STATE_FIPS and rec["COUNTYFP"] == COUNTY_FIPS:
            if rec["GEOID"] in out:
                raise RuntimeError(f"duplicate TIGER GEOID {rec['GEOID']}")
            out[rec["GEOID"]] = shape(shp_obj.__geo_interface__)
    return out


def build_block_groups(key: str, out_dir: Path | None = OUT_DIR, year: int = ACS_YEAR) -> dict:
    """Join ACS population to TIGER polygons, write the derived CSV, and return the manifest.

    Raises ``RuntimeError`` unless the two sources contain exactly the same GEOIDs.
    """
    shp = TIGER_DIR / f"{TIGER_STEM}.shp"
    polygons = read_tiger_block_groups()
    population = fetch_acs_population(key, year)

    only_tiger = sorted(set(polygons) - set(population))
    only_acs = sorted(set(population) - set(polygons))
    if only_tiger or only_acs:
        raise RuntimeError(
            f"GEOID mismatch: {len(only_tiger)} only in TIGER, {len(only_acs)} only in ACS"
        )

    rows = [
        {"geoid": g, "population": population[g], "wkt": polygons[g].wkt}
        for g in sorted(polygons)
    ]
    total = sum(r["population"] for r in rows)
    manifest = {
        "acs_dataset": f"{year} {ACS_DATASET}",
        "acs_variable": ACS_VARIABLE,
        "acs_label": "Estimate!!Total (Total Population)",
        "geography": "block group, San Francisco County (06075)",
        "block_groups": len(rows),
        "block_groups_with_zero_population": sum(1 for r in rows if r["population"] == 0),
        "population_total": total,
        "tiger_source": f"{TIGER_STEM}.shp",
        "tiger_source_md5": _digest(shp, "md5"),
        "join_key": "GEOID (state + county + tract + block group)",
        "licence_tiger": TIGER_LICENCE,
        "licence_acs": ACS_LICENCE,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "shapely_version": importlib.metadata.version("shapely"),
        "pyshp_version": importlib.metadata.version("pyshp"),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "sf_block_groups.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["geoid", "population", "wkt"])
            writer.writeheader()
            writer.writerows(rows)
        (out_dir / "sf_block_groups.manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


def main(argv: list[str]) -> int:
    manifest = build_block_groups(load_census_key(), OUT_DIR)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
