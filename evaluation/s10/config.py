"""S10 Cell configs and loader (design "Config and Cells"; R1.4, R3, R4).

``load_cells(run_type, v2=None)`` deep-merges ``evaluation/configs/baseline.toml``,
``evaluation/s10/configs/base.toml`` and each Cell of ``cells.toml`` and builds
``ScenarioParams``, the engine ``Config`` and ``SimParams`` with the frozen v3
helpers ``evaluation.runner._scenario_from``, ``_config_from`` and ``_sim_from``.
Loading a config runs nothing and writes nothing.
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from evaluation import runner as v3_runner
from evaluation.generator import ScenarioParams
from evaluation.s10 import constants as C
from evaluation.simulator import SimParams

CONFIG_DIR = C.REPO_ROOT / "evaluation" / "s10" / "configs"
BASELINE_PATH = C.REPO_ROOT / "evaluation" / "configs" / "baseline.toml"
#: SHA-256 of baseline.toml at S10_Start_Commit (R3.3).
BASELINE_SHA256 = "4f2a51fcf4b7bfc0ca104dc0b35abfc50bbc1eafb14fba4f83b02810f0dacda4"

RUN_TYPES: tuple[str, ...] = ("smoke", "pilot", "diagnostic", "repro", "final")
PLACEMENT_MODES: tuple[str, ...] = ("clustered", "uniform_land", "field_concentrated")
ARRIVAL_MODES: tuple[str, ...] = ("constant", "peak_hour", "bursty")
MAX_FIELDS = 97  # real pitches in region sf_city_land (R3.7)
DEFAULT_TIMEOUT_S = 300.0
DIAGNOSTIC_TIMEOUT_S = 900.0
CELL_TIMEOUTS_FILE = "cell_timeouts.json"


class S10ConfigError(ValueError):
    """A malformed or refused S10 config."""


@dataclass(frozen=True)
class CellSpec:
    """One resolved Cell (design "Config and Cells")."""

    config_id: str
    factor: str
    scenario: ScenarioParams
    config: Any  # engine.Config (first seed of the Cell's seed list)
    config_table: Mapping[str, Any]
    sim_params: SimParams
    placement_mode: str
    arrival_mode: str
    field_count: int
    methods: tuple[str, ...]
    seeds: tuple[int, ...]
    timeout_s: float
    resolved_table_sha256: str
    scenario_table: Mapping[str, Any] = field(default_factory=dict)
    sim_table: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_gamma_cell(self) -> bool:
        return self.config_id in C.GAMMA_CELLS


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_toml(path: Path) -> dict[str, Any]:
    with Path(path).open("rb") as fh:
        return tomllib.load(fh)


def _deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    # The frozen v3 merge: over wins, nested tables merge.
    return v3_runner._deep_merge(base, over)


def _canonical_sha256(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seeds_for_run_type(run_type: str) -> tuple[int, ...]:
    """Seed list of a run type, read from its TOML and checked against constants."""
    run = _read_toml(CONFIG_DIR / f"{run_type}.toml")["run"]
    seeds = tuple(range(int(run["seed0"]), int(run["seed0"]) + int(run["n_seeds"])))
    if seeds != C.SEEDS_BY_RUN_TYPE[run_type]:
        raise S10ConfigError(
            f"{run_type}.toml seed list differs from evaluation.s10.constants"
        )
    return seeds


def _dev_timeouts(development_root: Path) -> dict[str, float]:
    path = Path(development_root) / CELL_TIMEOUTS_FILE
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    data = data.get("timeouts_by_cell", data)
    out: dict[str, float] = {}
    for cell_id, value in data.items():
        if cell_id not in C.CELL_IDS:
            raise S10ConfigError(f"{CELL_TIMEOUTS_FILE}: unknown Cell id {cell_id!r}")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < DEFAULT_TIMEOUT_S:
            raise S10ConfigError(
                f"{CELL_TIMEOUTS_FILE}: timeout of {cell_id} must be a number >= {DEFAULT_TIMEOUT_S:g}"
            )
        out[cell_id] = float(value)
    return out


def _v2_timeouts(v2: Mapping[str, Any]) -> dict[str, float]:
    raw = v2.get("timeouts_by_cell")
    if not isinstance(raw, Mapping):
        raise S10ConfigError("V2 has no timeouts_by_cell")
    out: dict[str, float] = {}
    for cell_id in C.CELL_IDS:
        value = raw.get(cell_id, DEFAULT_TIMEOUT_S)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < DEFAULT_TIMEOUT_S:
            raise S10ConfigError(f"V2 timeout of {cell_id} must be a number >= {DEFAULT_TIMEOUT_S:g}")
        out[cell_id] = float(value)
    for cell_id in raw:
        if cell_id not in C.CELL_IDS:
            raise S10ConfigError(f"V2 timeouts_by_cell names unknown Cell {cell_id!r}")
    return out


def _v2_extension_seeds(v2: Mapping[str, Any], cell_id: str) -> tuple[int, ...]:
    raw = v2.get("extension_seeds_by_cell")
    if not isinstance(raw, Mapping):
        raise S10ConfigError("V2 has no extension_seeds_by_cell")
    value = raw.get(cell_id)
    if value is None or isinstance(value, str):  # "none, threshold out of reach"
        return ()
    seeds = tuple(int(s) for s in value)
    lo, hi = C.EXTENSION_SEED_RANGE
    if seeds and seeds != tuple(range(lo, lo + len(seeds))):
        raise S10ConfigError(f"V2 Extension_Seeds of {cell_id} are not 1900 upward in order")
    if seeds and seeds[-1] > hi:
        raise S10ConfigError(f"V2 Extension_Seeds of {cell_id} leave the range {lo} to {hi}")
    return seeds


def _validate_cell(cell: CellSpec, run_type: str) -> None:
    from engine.methods import registry

    if cell.field_count > MAX_FIELDS:
        raise S10ConfigError(f"{cell.config_id}: field count {cell.field_count} exceeds {MAX_FIELDS}")
    for m in cell.methods:
        if m not in registry.ALL_METHOD_IDS:
            raise S10ConfigError(f"{cell.config_id}: method {m!r} is not in registry.ALL_METHOD_IDS")
    if C.METHOD_GLOBAL_CP in cell.methods and run_type != "diagnostic":
        raise S10ConfigError(f"{cell.config_id}: {C.METHOD_GLOBAL_CP} is allowed only in the diagnostic run")
    if cell.config_id in C.GAMMA_CELLS and set(cell.methods) != set(C.GAMMA_METHOD_SET):
        raise S10ConfigError(f"{cell.config_id}: a Gamma_Cell runs only LR and SG")
    if cell.placement_mode not in PLACEMENT_MODES:
        raise S10ConfigError(f"{cell.config_id}: unknown placement_mode {cell.placement_mode!r}")
    if cell.arrival_mode not in ARRIVAL_MODES:
        raise S10ConfigError(f"{cell.config_id}: unknown arrival_mode {cell.arrival_mode!r}")


def _resolve_cell(
    cell_tbl: Mapping[str, Any],
    base: Mapping[str, Any],
    s10_base: Mapping[str, Any],
    *,
    seeds: tuple[int, ...],
    timeout_s: float,
    methods_override: Optional[tuple[str, ...]] = None,
) -> CellSpec:
    config_id = str(cell_tbl["config_id"])
    tables: dict[str, dict[str, Any]] = {}
    for section in ("scenario", "config", "sim"):
        merged = _deep_merge(
            _deep_merge(base.get(section, {}), s10_base.get(section, {})),
            cell_tbl.get(section, {}),
        )
        tables[section] = merged
    tables["scenario"]["name"] = config_id  # v4 convention: scenario name = config id
    scenario = v3_runner._scenario_from(tables["scenario"])
    engine_config = v3_runner._config_from(tables["config"], seeds[0])
    sim_params = v3_runner._sim_from(tables["sim"])

    methods = methods_override or tuple(
        cell_tbl.get("methods") or s10_base.get("run", {}).get("methods") or ()
    )
    placement_mode = str(cell_tbl.get("placement_mode", s10_base.get("placement_mode", "clustered")))
    arrival_mode = str(cell_tbl.get("arrival_mode", s10_base.get("arrival_mode", "constant")))
    digest = _canonical_sha256(
        {
            "config_id": config_id,
            "tables": tables,
            "methods": list(methods),
            "placement_mode": placement_mode,
            "arrival_mode": arrival_mode,
        }
    )
    return CellSpec(
        config_id=config_id,
        factor=str(cell_tbl.get("factor", "")),
        scenario=scenario,
        config=engine_config,
        config_table=dict(tables["config"]),
        sim_params=sim_params,
        placement_mode=placement_mode,
        arrival_mode=arrival_mode,
        field_count=int(scenario.n_fields),
        methods=tuple(str(m) for m in methods),
        seeds=tuple(seeds),
        timeout_s=float(timeout_s),
        resolved_table_sha256=digest,
        scenario_table=dict(tables["scenario"]),
        sim_table=dict(tables["sim"]),
    )


def _load_repro() -> tuple[CellSpec, ...]:
    """Reproduction run (R20.1): the v4 ``S9R_FINAL_p030`` cell, seeds and methods replaced."""
    from evaluation.s9.config import load_s9_config
    from evaluation.s9.runner import resolve_cells

    rt = _read_toml(CONFIG_DIR / "repro.toml")
    seeds = seeds_for_run_type("repro")
    s9_config = load_s9_config(C.REPO_ROOT / rt["source_config"])
    cells = {c.config_id: c for c in resolve_cells(s9_config, run_type="recovery")}
    src = cells[str(rt["source_cell"])]
    methods = tuple(str(m) for m in rt["methods"])
    tables = {
        "scenario": dict(src.scenario.__dict__),
        "sim": dict(src.sim_params.__dict__),
        "config": dict(src.config.__dict__),
    }
    digest = _canonical_sha256(
        {"config_id": src.config_id, "tables": tables, "methods": list(methods), "source_sha256": s9_config.config_sha256}
    )
    cell = CellSpec(
        config_id=src.config_id,
        factor="reproduction of v4 cell",
        scenario=src.scenario,
        config=src.config,
        config_table=dict(src.config.__dict__),
        sim_params=src.sim_params,
        placement_mode="clustered",
        arrival_mode="constant",
        field_count=int(src.scenario.n_fields),
        methods=methods,
        seeds=seeds,
        timeout_s=float(rt["default_timeout_s"]),
        resolved_table_sha256=digest,
    )
    _validate_cell(cell, "repro")
    return (cell,)


def load_cells(
    run_type: str,
    *,
    v2: Optional[Mapping[str, Any]] = None,
    development_root: Optional[Path] = None,
) -> tuple[CellSpec, ...]:
    """Resolve the Cells of ``run_type``.

    ``final`` needs ``v2`` (its ``timeouts_by_cell`` and ``extension_seeds_by_cell``) and
    refuses without it. Development run types read raised timeouts from
    ``<development_root>/cell_timeouts.json`` when that file exists.
    """
    if run_type not in RUN_TYPES:
        raise S10ConfigError(f"unknown run type {run_type!r}")
    if run_type == "repro":
        return _load_repro()
    if run_type == "final" and v2 is None:
        raise S10ConfigError("the final run needs S10_Amendment_V2 (timeouts and Extension_Seeds)")

    rt = _read_toml(CONFIG_DIR / f"{run_type}.toml")
    base = _read_toml(BASELINE_PATH)
    s10_base = _read_toml(CONFIG_DIR / "base.toml")
    cells_doc = _read_toml(CONFIG_DIR / "cells.toml")["cells"]
    seeds = seeds_for_run_type(run_type)

    selected = rt.get("cells", "all")
    if selected != "all":
        unknown = set(selected) - set(C.CELL_IDS)
        if unknown:
            raise S10ConfigError(f"{run_type}.toml names unknown Cells {sorted(unknown)}")
    ids_in_file = [str(c["config_id"]) for c in cells_doc]
    if tuple(ids_in_file) != C.CELL_IDS:
        raise S10ConfigError("cells.toml does not list exactly the 21 Cell ids of Table 1, in order")

    dev_root = Path(development_root) if development_root is not None else C.DEVELOPMENT_ROOT
    run_default = float(rt.get("default_timeout_s", DEFAULT_TIMEOUT_S))
    if run_type == "final":
        timeouts = _v2_timeouts(v2 or {})
    elif run_type == "diagnostic":
        timeouts = {k: max(run_default, v) for k, v in _dev_timeouts(dev_root).items()}
    else:
        timeouts = _dev_timeouts(dev_root)

    out: list[CellSpec] = []
    for cell_tbl in cells_doc:
        config_id = str(cell_tbl["config_id"])
        if selected != "all" and config_id not in selected:
            continue
        cell_seeds = seeds
        if run_type == "final" and rt.get("run", {}).get("extension_seeds_from_v2"):
            cell_seeds = seeds + _v2_extension_seeds(v2 or {}, config_id)
        methods_override = tuple(str(m) for m in rt["methods"]) if "methods" in rt else None
        cell = _resolve_cell(
            cell_tbl,
            base,
            s10_base,
            seeds=cell_seeds,
            timeout_s=timeouts.get(config_id, run_default),
            methods_override=methods_override,
        )
        _validate_cell(cell, run_type)
        out.append(cell)
    return tuple(out)
