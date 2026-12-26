"""V3.A11 goal (b): OSRM road-distance calibration sample and ratio (D32).

Draws 200 pitch to block-group pairs from the San Francisco derived files, routes each pair
on the local OSRM server, and reports the ratio of road distance to Haversine distance.

Usage (from the repository root):

    .venv/bin/python3 evaluation/calibration/make_calibration.py http://127.0.0.1:5001

Writes (only these two files under evaluation/calibration/):

    osrm_sample.csv                  one row per sampled pair
    osrm_calibration_manifest.json   provenance, sample, failures, and summary statistics

Raw OSRM responses go to /tmp/osrm_work/calibration_responses.jsonl (override with --raw-log).

Exit codes:

    0  every sampled route returned code "Ok"; summary statistics were computed.
    2  one or more routes did not return "Ok". Each failure is recorded in the CSV and the
       manifest. Summary statistics are withheld until the owner decides whether to replace
       or exclude those pairs.
    1  setup or server error (missing input, checksum mismatch, OSRM server unreachable).
       No output files are written.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats
from shapely import wkt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from engine import R_MI, haversine_mi_np  # noqa: E402  (repo Haversine, Req 3.7)

CALIB_DIR = ROOT / "evaluation" / "calibration"
SAMPLE_CSV = CALIB_DIR / "osrm_sample.csv"
MANIFEST_JSON = CALIB_DIR / "osrm_calibration_manifest.json"
PROTOCOL_MD = ROOT / "evaluation" / "PROTOCOL_v3.md"
PITCHES_CSV = ROOT / "evaluation" / "data" / "derived" / "sf_soccer_pitches.csv"
PITCHES_MANIFEST = ROOT / "evaluation" / "data" / "derived" / "sf_soccer_pitches.manifest.json"
BLOCK_GROUPS_CSV = ROOT / "evaluation" / "data" / "derived" / "sf_block_groups.csv"
BLOCK_GROUPS_MANIFEST = ROOT / "evaluation" / "data" / "derived" / "sf_block_groups.manifest.json"
PBF_SOURCE = ROOT / "evaluation" / "data" / "raw" / "california-latest.osm.pbf"
DEFAULT_RAW_LOG = Path("/tmp/osrm_work/calibration_responses.jsonl")

# Values recorded in /tmp/osrm_work/build_record.txt (V3.A11 goal a). The script checks them
# against the build record when it exists, and against the files when they exist.
BUILD_RECORD = Path("/tmp/osrm_work/build_record.txt")
PBF_SOURCE_SHA256 = "a57cd1265bf249be047839a694402b726ad9c3b3698d3eb19a762913b0c87cf8"
PBF_SOURCE_BYTES = 1335418542
PBF_CLIP = Path("/tmp/osrm_work/sf_clip.osm.pbf")
PBF_CLIP_SHA256 = "e1a5ef82d8cab6c3dca6c245bad767c709dbac24fe08a2728f9f91aef1a40f06"
PBF_CLIP_BYTES = 19649757
CLIP_BBOX_LBRT = "-122.54,37.68,-122.34,37.85"  # osmium extract -b left,bottom,right,top
IMAGE = "osrm/osrm-backend:v5.25.0"
IMAGE_DIGEST = "sha256:bdfa60e64ae1376bff6ff5605991be50600132a27469a4a9e77c23afd3a6d555"
IMAGE_ID = "sha256:264acb7eb3274127c6d424c04225083846d50e7f4f8c201138ffe2e38005dd49"
CONTAINER_NAME = "osrm_sf_calib"
HOST_PORT = 5001
CONTAINER_PORT = 5000
OSRM_COMMANDS = [
    "osrm-extract -p /opt/car.lua /data/sf_clip.osm.pbf",
    "osrm-partition /data/sf_clip.osrm",
    "osrm-customize /data/sf_clip.osrm",
    "osrm-routed --algorithm mld /data/sf_clip.osrm",
]
OSRM_PROFILE = "/opt/car.lua"

SEED = 20250602
N_RESAMPLES = 9999
CONFIDENCE = 0.95
MILE_M = 1609.344  # 1 mile in metres (exact, by definition)
REQUEST_TIMEOUT_S = 30.0

# (label, lower mile bound, upper mile bound, pairs to draw). Bounds are [lo, hi) except the
# last stratum, which is [lo, hi]. Pairs beyond 10 miles are outside the sample frame.
STRATA = (
    ("0-2", 0.0, 2.0, 67),
    ("2-5", 2.0, 5.0, 67),
    ("5-10", 5.0, 10.0, 66),
)

CSV_FIELDS = [
    "stratum",
    "pitch_id",
    "pitch_lat",
    "pitch_lon",
    "geoid",
    "centroid_lat",
    "centroid_lon",
    "haversine_mi",
    "haversine_m",
    "road_m",
    "duration_s",
    "ratio",
    "osrm_code",
    "osrm_message",
]


class SetupError(RuntimeError):
    """Stops the run before any output file is written."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pkg_version(name: str) -> str:
    return importlib.metadata.version(name)


def _osmium_version() -> str | None:
    exe = shutil.which("osmium")
    if exe is None:
        return None
    out = subprocess.run([exe, "--version"], capture_output=True, text=True, check=False)
    lines = (out.stdout or out.stderr).strip().splitlines()
    return " ".join(lines[:2]) if lines else None


def protocol_version(path: Path = PROTOCOL_MD) -> str:
    """Latest dated entry in the change log of the protocol (Req 20.8, V3.A12)."""
    text = path.read_text(encoding="utf-8")
    section = text.split("## 5. Change log", 1)[1]
    dates = re.findall(r"^- (\d{4}-\d{2}-\d{2})", section, flags=re.MULTILINE)
    if not dates:
        raise SetupError("no dated entries in the protocol change log")
    return max(dates)


def check_inputs() -> dict:
    """Verify the source and clipped PBF checksums against the recorded values."""
    if not PBF_SOURCE.exists():
        raise SetupError(f"source PBF missing: {PBF_SOURCE}")
    src_sha = _digest(PBF_SOURCE, "sha256")
    if src_sha != PBF_SOURCE_SHA256:
        raise SetupError(f"source PBF SHA-256 {src_sha} differs from the build record")
    info = {"source_pbf": {"path": str(PBF_SOURCE.relative_to(ROOT)), "sha256": src_sha,
                           "bytes": PBF_SOURCE.stat().st_size}}
    if PBF_CLIP.exists():
        clip_sha = _digest(PBF_CLIP, "sha256")
        if clip_sha != PBF_CLIP_SHA256:
            raise SetupError(f"clipped PBF SHA-256 {clip_sha} differs from the build record")
        info["clipped_pbf"] = {"path": str(PBF_CLIP), "sha256": clip_sha,
                               "bytes": PBF_CLIP.stat().st_size, "present": True}
    else:
        info["clipped_pbf"] = {"path": str(PBF_CLIP), "sha256": PBF_CLIP_SHA256,
                               "bytes": PBF_CLIP_BYTES, "present": False}
    if BUILD_RECORD.exists():
        text = BUILD_RECORD.read_text(encoding="utf-8")
        missing = [s for s in (IMAGE_DIGEST, PBF_SOURCE_SHA256, PBF_CLIP_SHA256) if s not in text]
        if missing:
            raise SetupError(f"build record does not contain: {', '.join(missing)}")
        info["build_record_checked"] = True
    else:
        info["build_record_checked"] = False
    return info


def load_pitches(path: Path) -> list[tuple[str, float, float]]:
    """Return ``(pitch_id, lat, lon)`` for every OSM soccer pitch in the derived file (D16)."""
    rows = []
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append((f"{r['kind']}/{r['osm_id']}", round(float(r["lat"]), 7),
                         round(float(r["lon"]), 7)))
    if len({r[0] for r in rows}) != len(rows):
        raise SetupError("duplicate pitch ids in the pitch file")
    return rows


def load_block_group_centroids(path: Path) -> tuple[list[tuple[str, float, float]], int]:
    """Return ``(geoid, lat, lon)`` centroids and the count lying outside their own polygon.

    The centroid is the shapely planar centroid of each TIGER polygon (WKT in lon/lat degrees),
    rounded to 7 decimals to match the pitch file precision.
    """
    rows = []
    outside = 0
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            geom = wkt.loads(r["wkt"])
            c = geom.centroid
            if not geom.covers(c):
                outside += 1
            rows.append((r["geoid"], round(c.y, 7), round(c.x, 7)))
    if len({r[0] for r in rows}) != len(rows):
        raise SetupError("duplicate GEOIDs in the block-group file")
    return rows, outside


def request_route(base: str, lat1: float, lon1: float, lat2: float, lon2: float):
    """Call ``/route/v1/driving`` and return ``(url, http_status, parsed_body_or_None)``."""
    url = (f"{base}/route/v1/driving/{lon1:.7f},{lat1:.7f};{lon2:.7f},{lat2:.7f}"
           f"?overview=false")
    try:
        with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_S) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        reason = getattr(exc, "reason", exc)
        raise SetupError(f"no response from {base}: {reason}") from None
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        body = None
    return url, status, body


def classify(status: int, body) -> dict:
    """Map one OSRM response to a result. Only code "Ok" with a route counts as a success."""
    if not isinstance(body, dict):
        return {"ok": False, "code": f"HTTP_{status}", "message": "response was not JSON"}
    code = str(body.get("code", f"HTTP_{status}"))
    if code == "Ok":
        routes = body.get("routes") or []
        if not routes:
            return {"ok": False, "code": "NoRouteObject", "message": "code Ok but no routes"}
        r = routes[0]
        return {"ok": True, "code": "Ok", "message": "",
                "distance_m": float(r["distance"]), "duration_s": float(r["duration"])}
    return {"ok": False, "code": code, "message": str(body.get("message", ""))}


def bca_interval(ratios: np.ndarray, statistic, name: str) -> dict:
    res = stats.bootstrap(
        (ratios,),
        statistic,
        n_resamples=N_RESAMPLES,
        confidence_level=CONFIDENCE,
        method="BCa",
        random_state=np.random.default_rng(SEED),
    )
    return {
        "statistic": name,
        "low": float(res.confidence_interval.low),
        "high": float(res.confidence_interval.high),
        "confidence_level": CONFIDENCE,
        "method": "BCa",
        "n_resamples": int(res.bootstrap_distribution.shape[0]),
        "random_state_seed": SEED,
        "implementation": "scipy.stats.bootstrap",
    }


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------
def run(base: str, raw_log: Path) -> int:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    inputs = check_inputs()

    pitches = load_pitches(PITCHES_CSV)
    centroids, centroids_outside = load_block_group_centroids(BLOCK_GROUPS_CSV)
    if len(pitches) != 97 or len(centroids) != 681:
        raise SetupError(f"expected 97 pitches and 681 block groups, got {len(pitches)} and "
                         f"{len(centroids)}")

    p_lat = np.array([p[1] for p in pitches])
    p_lon = np.array([p[2] for p in pitches])
    b_lat = np.array([c[1] for c in centroids])
    b_lon = np.array([c[2] for c in centroids])
    # Repo Haversine (miles), vectorised over all 97 x 681 pitch to block-group pairs.
    mi = haversine_mi_np(p_lat[:, None], p_lon[:, None], b_lat[None, :], b_lon[None, :])

    pairs_total = int(mi.size)
    beyond = int(np.sum(mi > 10.0))
    zero = int(np.sum(mi == 0.0))
    if zero:
        raise SetupError(f"{zero} pair(s) at zero Haversine distance; ratio is undefined")

    # Sample (D32). One Generator, strata drawn in order. Candidates sorted before drawing.
    rng = np.random.default_rng(SEED)
    chosen = []  # (stratum, pitch_index, centroid_index)
    stratum_info = {}
    for label, lo, hi, k in STRATA:
        last = hi == STRATA[-1][2]
        mask = (mi >= lo) & ((mi <= hi) if last else (mi < hi))
        cands = [(pitches[p][0], centroids[b][0], int(p), int(b))
                 for p, b in np.argwhere(mask)]
        cands.sort(key=lambda t: (t[0], t[1]))
        if len(cands) < k:
            raise SetupError(f"stratum {label} has {len(cands)} candidates, needs {k}")
        pick = rng.choice(len(cands), size=k, replace=False)
        for i in pick:
            _, _, p, b = cands[int(i)]
            chosen.append((label, p, b))
        stratum_info[label] = {"lower_mi": lo, "upper_mi": hi,
                               "upper_inclusive": last, "candidates": len(cands), "drawn": k}

    # Route every sampled pair (pitch first, block-group centroid second).
    raw_log.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with raw_log.open("w", encoding="utf-8") as raw_fh:
        for idx, (label, p, b) in enumerate(chosen):
            hav_mi = float(mi[p, b])
            url, status, body = request_route(base, pitches[p][1], pitches[p][2],
                                              centroids[b][1], centroids[b][2])
            raw_fh.write(json.dumps({"index": idx, "stratum": label,
                                     "pitch_id": pitches[p][0], "geoid": centroids[b][0],
                                     "url": url, "http_status": status, "response": body})
                         + "\n")
            res = classify(status, body)
            hav_m = hav_mi * MILE_M
            row = {
                "stratum": label,
                "pitch_id": pitches[p][0],
                "pitch_lat": pitches[p][1],
                "pitch_lon": pitches[p][2],
                "geoid": centroids[b][0],
                "centroid_lat": centroids[b][1],
                "centroid_lon": centroids[b][2],
                "haversine_mi": hav_mi,
                "haversine_m": hav_m,
                "road_m": "",
                "duration_s": "",
                "ratio": "",
                "osrm_code": res["code"],
                "osrm_message": res["message"],
            }
            if res["ok"]:
                row["road_m"] = res["distance_m"]
                row["duration_s"] = res["duration_s"]
                row["ratio"] = res["distance_m"] / hav_m
            rows.append(row)

    # Write the CSV (failures included, with code and message).
    rows.sort(key=lambda r: (r["stratum"], r["pitch_id"], r["geoid"]))
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    with SAMPLE_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    ok_rows = [r for r in rows if r["osrm_code"] == "Ok"]
    failures = [
        {"stratum": r["stratum"], "pitch_id": r["pitch_id"], "geoid": r["geoid"],
         "osrm_code": r["osrm_code"], "osrm_message": r["osrm_message"]}
        for r in rows if r["osrm_code"] != "Ok"
    ]
    for label in stratum_info:
        stratum_info[label]["routed_ok"] = sum(1 for r in ok_rows if r["stratum"] == label)

    summary: dict
    exit_code: int
    if failures:
        summary = {
            "status": "withheld",
            "reason": f"{len(failures)} route(s) did not return code Ok. The owner decides "
                      "whether to replace or exclude them before statistics are computed.",
        }
        exit_code = 2
    else:
        ratios = np.array([r["ratio"] for r in ok_rows], dtype=float)
        summary = {
            "status": "computed",
            "n_pairs": int(ratios.size),
            "ratio_mean": float(np.mean(ratios)),
            "ratio_median": float(np.median(ratios)),
            "ratio_mean_ci95_bca": bca_interval(ratios, np.mean, "mean"),
            "ratio_median_ci95_bca": bca_interval(ratios, np.median, "median"),
            "ratio_min": float(np.min(ratios)),
            "ratio_max": float(np.max(ratios)),
        }
        exit_code = 0

    pitch_manifest = json.loads(PITCHES_MANIFEST.read_text(encoding="utf-8"))
    bg_manifest = json.loads(BLOCK_GROUPS_MANIFEST.read_text(encoding="utf-8"))
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_started_utc": started,
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "protocol_version": protocol_version(),
        "protocol_version_source": str(PROTOCOL_MD.relative_to(ROOT)),
        "protocol_sha256": _digest(PROTOCOL_MD, "sha256"),
        "docker": {
            "image": IMAGE,
            "image_digest": IMAGE_DIGEST,
            "image_id": IMAGE_ID,
            "container_name": CONTAINER_NAME,
        },
        "osrm": {
            "server_url_used": base,
            "host_port": HOST_PORT,
            "container_port": CONTAINER_PORT,
            "profile": OSRM_PROFILE,
            "algorithm": "mld",
            "commands": OSRM_COMMANDS,
            "request": "/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=false",
            "distance_field": "routes[0].distance (metres)",
            "duration_field": "routes[0].duration (seconds)",
            "build_record": str(BUILD_RECORD),
        },
        "osmium": {
            "cli_version": _osmium_version(),
            "cli_version_from_build_record": "1.19.1 (libosmium 2.23.1)",
            "clip_command": f"osmium extract -b {CLIP_BBOX_LBRT} <source> -o {PBF_CLIP}",
            "clip_bbox_left_bottom_right_top": CLIP_BBOX_LBRT,
            "clip_bbox_note": "core box [37.70, -122.52, 37.83, -122.36] plus 0.02 degree margin",
        },
        "pbf": {
            "source": inputs["source_pbf"],
            "clipped": inputs["clipped_pbf"],
        },
        "sources": {
            "pitches": {
                "path": str(PITCHES_CSV.relative_to(ROOT)),
                "sha256": _digest(PITCHES_CSV, "sha256"),
                "md5": _digest(PITCHES_CSV, "md5"),
                "rows": len(pitches),
                "manifest_path": str(PITCHES_MANIFEST.relative_to(ROOT)),
                "manifest_sha256": _digest(PITCHES_MANIFEST, "sha256"),
                "licence": pitch_manifest.get("licence"),
                "generated_utc": pitch_manifest.get("generated_utc"),
            },
            "block_groups": {
                "path": str(BLOCK_GROUPS_CSV.relative_to(ROOT)),
                "sha256": _digest(BLOCK_GROUPS_CSV, "sha256"),
                "md5": _digest(BLOCK_GROUPS_CSV, "md5"),
                "rows": len(centroids),
                "manifest_path": str(BLOCK_GROUPS_MANIFEST.relative_to(ROOT)),
                "manifest_sha256": _digest(BLOCK_GROUPS_MANIFEST, "sha256"),
                "tiger_source_md5": bg_manifest.get("tiger_source_md5"),
                "acs_dataset": bg_manifest.get("acs_dataset"),
                "retrieved_utc": bg_manifest.get("retrieved_utc"),
                "centroid_method": "shapely Polygon.centroid of each WKT polygon (lon/lat "
                                   "degrees), rounded to 7 decimals",
                "centroids_outside_own_polygon": centroids_outside,
            },
        },
        "haversine": {
            "function": "engine.cost.haversine_mi_np",
            "earth_radius_mi": R_MI,
            "unit": "miles, converted to metres with 1 mile = 1609.344 m",
        },
        "sample": {
            "design": "D32: every pitch with every block-group centroid, stratified by "
                      "Haversine distance in miles",
            "seed": SEED,
            "rng": "numpy.random.default_rng(seed), one Generator; strata drawn in the order "
                   "listed; Generator.choice(n, size=k, replace=False) on the candidate list "
                   "sorted by (pitch_id, geoid)",
            "strata": stratum_info,
            "pairs_total": pairs_total,
            "pairs_beyond_10_mi_outside_frame": beyond,
            "zero_distance_pairs": zero,
            "pairs_sampled": len(rows),
        },
        "routing": {
            "routes_requested": len(rows),
            "routes_ok": len(ok_rows),
            "routes_failed": len(failures),
            "failed_pairs": failures,
            "raw_responses": str(raw_log),
        },
        "summary": summary,
        "versions": {
            "python": platform.python_version(),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "shapely": _pkg_version("shapely"),
        },
        "outputs": {
            "sample_csv": str(SAMPLE_CSV.relative_to(ROOT)),
            "manifest": str(MANIFEST_JSON.relative_to(ROOT)),
        },
        "exit_code": exit_code,
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")

    # Console report.
    print(f"strata drawn: " + ", ".join(f"{k} mi: {v['drawn']}" for k, v in stratum_info.items()))
    print(f"routes ok: {len(ok_rows)} of {len(rows)}; failed: {len(failures)}")
    if exit_code == 0:
        print(f"ratio mean {summary['ratio_mean']:.4f}, median {summary['ratio_median']:.4f}")
        mc, dc = summary["ratio_mean_ci95_bca"], summary["ratio_median_ci95_bca"]
        print(f"mean 95% BCa [{mc['low']:.4f}, {mc['high']:.4f}]; "
              f"median 95% BCa [{dc['low']:.4f}, {dc['high']:.4f}]")
    else:
        for f in failures:
            print(f"FAILED {f['stratum']} {f['pitch_id']} {f['geoid']}: "
                  f"{f['osrm_code']} {f['osrm_message']}", file=sys.stderr)
        print("summary statistics withheld until the owner decides on the failed pairs",
              file=sys.stderr)
    print(f"wrote {SAMPLE_CSV.relative_to(ROOT)} and {MANIFEST_JSON.relative_to(ROOT)}")
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("server_url", help="OSRM base URL, e.g. http://127.0.0.1:5001")
    parser.add_argument("--raw-log", type=Path, default=DEFAULT_RAW_LOG,
                        help="JSON-lines file for raw OSRM responses (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        return run(args.server_url.rstrip("/"), args.raw_log)
    except SetupError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
