"""The S10 package manifest (R18.11).

Lists, with SHA-256, the S10 code, configs, seed lists, the raw per-seed CSVs of the final run, the
analysis scripts, the table and figure scripts, and the Python and package versions. The licence and the
place to publish are left to Saul (``"left to Saul"``) and block nothing. Written to
``evaluation/results_v5/package_manifest.json`` (design "Output layout").
"""
from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

from evaluation.manifest import package_versions
from evaluation.s10 import constants as C
from evaluation.s10.guards import amendments as am
from evaluation.s10.guards import paths as s10_paths

__all__ = ["PACKAGE_MANIFEST_REL", "LEFT_TO_SAUL", "build_package_manifest", "write_package_manifest"]

PACKAGE_MANIFEST_REL = "evaluation/results_v5/package_manifest.json"
LEFT_TO_SAUL = "left to Saul"
_TABLE_SCRIPTS = ("tables.py", "figures.py", "claims.py", "report.py", "package.py")


def _sha_map(repo: Path, paths: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(paths):
        if path.is_file() and path.suffix != ".pyc" and path.name != ".DS_Store" and "__pycache__" not in path.parts:
            try:
                key = path.relative_to(repo).as_posix()
            except ValueError:  # a run folder outside the repository (tests, a copied results root)
                key = path.as_posix()
            out[key] = am.sha256_path(path)
    return out


def _seed_lists() -> dict[str, Any]:
    return {role: {"first": seeds[0], "last": seeds[-1], "count": len(seeds)} for role, seeds in C.SEEDS_BY_RUN_TYPE.items() if seeds} | {
        "extension": {"first": C.EXTENSION_SEED_RANGE[0], "last": C.EXTENSION_SEED_RANGE[1], "note": "per-Cell lists in S10_Amendment_V2"},
    }


def build_package_manifest(
    repo_root: str | Path = C.REPO_ROOT,
    *,
    run_dir: Optional[str | Path] = None,
    v2: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """The manifest as a dictionary (nothing is written)."""
    repo = Path(repo_root)
    base = repo / "evaluation" / "s10"
    analysis = base / "analysis"
    code = [p for p in base.rglob("*.py") if analysis not in p.parents]
    configs = list((base / "configs").rglob("*.toml")) if (base / "configs").is_dir() else []
    analysis_scripts = list(analysis.rglob("*.py")) if analysis.is_dir() else []
    table_scripts = [analysis / name for name in _TABLE_SCRIPTS]
    raw: list[Path] = []
    run_id = ""
    if run_dir is not None:
        rd = Path(run_dir)
        raw = list((rd / "raw").glob("*_raw.csv"))
        run_id = rd.name
    spec_dir = repo / C.SPEC_DIR_REL
    return {
        "schema": "s10_package_manifest_v1",
        "run_id": run_id,
        "code": _sha_map(repo, code),
        "configs": _sha_map(repo, configs),
        "seed_lists": _seed_lists(),
        "raw_per_seed_csv": _sha_map(repo, raw) if raw else {},
        "analysis_scripts": _sha_map(repo, analysis_scripts),
        "table_and_figure_scripts": _sha_map(repo, table_scripts),
        "amendments": _sha_map(repo, [spec_dir / "amendment_s10_v1.json", spec_dir / "amendment_s10_v2.json"]),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": package_versions(),
        "analysis_script_sha256_in_v2": dict(v2.get("analysis_script_sha256", {})) if v2 else {},
        "licence": LEFT_TO_SAUL,
        "publication_place": LEFT_TO_SAUL,
    }


def write_package_manifest(
    repo_root: str | Path = C.REPO_ROOT,
    *,
    run_dir: Optional[str | Path] = None,
    v2: Optional[Mapping[str, Any]] = None,
    out_path: Optional[str | Path] = None,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    overwrite: bool = False,
) -> Path:
    """Write the manifest through the S10 path guard."""
    target = Path(out_path) if out_path is not None else Path(repo_root) / PACKAGE_MANIFEST_REL
    payload = build_package_manifest(repo_root, run_dir=run_dir, v2=v2)
    return s10_paths.atomic_write_json(
        target, payload, overwrite=overwrite, development_root=development_root, results_root=results_root
    )
