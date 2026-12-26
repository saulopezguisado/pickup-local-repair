"""V3.A27: paper tables for Requirement 20.5 (revision v3).

Five tables come from the V3.12 raw CSVs in ``evaluation/results/`` and the config files in
``evaluation/configs/``:

* T1 ``paper_table_t1_sizes.csv``: instance sizes, seed counts, and paired instance counts per
  configuration and method, each checked against its config file.
* T2 ``paper_table_t2_grid.csv``: one row per configuration, with its study role and its
  reproducibility status as the protocol states it.
* T3 ``paper_table_t3_exact_grid.csv``: every exact-solver cell (Experiment 1 and E6), with the
  formation gap defined as Requirement 6.9 says.
* T4 ``paper_table_t4_recovery_disclosure.csv``: the defined recovery-rate count of each
  dynamic configuration, flagged under decision D17.
* T5 ``paper_table_t5_zero_formation.csv``: every (configuration, method) whose formed_count is
  0 on every seed, with the reason the protocol gives.

Each ``build_t*`` function returns a DataFrame and writes nothing, so the tests can run it on
any folder. ``write_paper_tables`` builds all five tables first, then writes each one with its
Manifest. Config files are found through the Manifests of the raw CSVs (each Manifest cites the
config it came from), so no config name is hard-coded here.
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from evaluation.manifest import PROTOCOL_PATH, manifest_path_for, write_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "evaluation" / "results"
CONFIGS_DIR = REPO_ROOT / "evaluation" / "configs"

T1_FILE = "paper_table_t1_sizes.csv"
T2_FILE = "paper_table_t2_grid.csv"
T3_FILE = "paper_table_t3_exact_grid.csv"
T4_FILE = "paper_table_t4_recovery_disclosure.csv"
T5_FILE = "paper_table_t5_zero_formation.csv"

FAILURES_FILE = "failures.csv"
DROPPED_SIZES_FILE = "e6_dropped_sizes.csv"
EXACT_METHOD = "B5"
E6_EXPERIMENT = "E6"
ZERO_PILOT_SIZE = (50, 5)
GAP_TOLERANCE = 1e-9
NOT_STATED = "not stated"
EXIT_DIRTY_TREE = 9

# Decision D17: the fewest defined replications a recovery cell may have without a disclosed
# shortfall, keyed by the cell's configured seed count (25 of 30, 84 of 100).
D17_GATE_MINIMUM = {30: 25, 100: 84}

# Requirement 20.4 names the parent arm of each scenario. Protocol D25 names the parents as a
# set (E2, E3, E4, E5); this per-letter mapping comes from the requirement text.
SCENARIO_PARENTS = {"B": "E2", "C": "E4", "D": "E4", "E": "E3", "F": "E3", "G": "E5", "H": "E5"}

# Protocol text the tables quote. Each quote is checked against PROTOCOL_v3.md on every
# build, so a reason cannot be printed after the protocol stops saying it.
PROTOCOL_QUOTES: dict[str, tuple[str, str]] = {
    "D17": ("D17", "A shortfall is disclosed with its defined count, and no cell is dropped."),
    "D18": ("D18", "Zero-formation cells are reported with gap undefined and are never dropped."),
    "D20": ("D20", "the v3 pilot's 50 x 5 cell (E6_50x5, B5 and Proposed) also forms zero games"),
    "D22": ("D22", "Advisor's T(i,j) question on the time-compatibility threshold"),
    "D25": ("D25", "reproducibility checks against E2, E3, E4 and E5 at seeds 1000 to 1029"),
    "D25_not_separate": ("D25", "They are not separate evidence."),
    "D28": ("D28", "reported beside the sf_city_land results at the same seeds"),
    "D36": ("D36", "The sweep and E7 are reported as null results."),
    "F2": ("F2", "recovery_rate is undefined at p = 0, so those seeds are dropped (Req 15.10)."),
    "F10": ("F10", "These are reproducibility checks against their parent rows (D25)."),
    "F14": ("F14", "3DM reduction check (B5 only)"),
    "F19": ("F19", "Descriptive, no test."),
    "SECTION3_SCALE": (
        "PROTOCOL_v3.md section 3, experiment 4",
        "| 4. Scalability and reproducibility | Separate job.",
    ),
}

T1_COLUMNS = [
    "experiment", "config_id", "method", "arm_kind", "n_players", "n_games",
    "n_seeds_config", "n_seeds_config_source", "n_seeds_raw", "method_rows",
    "n_paired_instances", "seed_count_matches_config", "method_rows_match_config",
    "reason", "source_file", "source_config",
]
T2_COLUMNS = [
    "experiment", "config_id", "scenario", "arm_kind", "n_seeds_config", "study_role",
    "reproducibility_status", "protocol_reference", "source_file", "source_config",
]
T3_COLUMNS = [
    "experiment", "cell", "method", "n_players", "n_games", "n_seeds", "cell_gap_status",
    "n_gap_defined", "n_gap_undefined", "gap_mean", "gap_median", "gap_min", "gap_max",
    "gap_sd", "n_gap_zero", "raw_formation_gap_nonblank", "gap_basis", "n_optimal",
    "n_solver_status_blank", "n_exact_label_exact", "source_file", "source_config",
]
T4_COLUMNS = [
    "experiment", "config_id", "method", "cancel_prob", "n_replications",
    "n_recovery_defined", "n_seeds_config", "gate_minimum_defined", "shortfall_d17",
    "defined_short_by", "reason", "source_file", "source_config",
]
T5_COLUMNS = [
    "experiment", "config_id", "method", "n_players", "n_games", "n_seeds_rows",
    "formed_count_max", "protocol_reason", "protocol_treatment", "source_file", "source_config",
]

EXACT_COLUMNS = (
    "config_id", "method", "seed", "formed_count", "formation_gap",
    "formation_gap_undefined", "solver_status", "exact_label",
)
RECOVERY_COLUMNS = ("config_id", "method", "seed", "recovery_rate", "recovery_rate_undefined")
BASIS_B5 = (
    "Req 6.9 formula on the raw formed_count; the raw formation_gap is blank for the "
    "exact reference B5"
)
BASIS_OTHER = (
    "raw formation_gap, checked on every seed against the Req 6.9 formula on the raw "
    "formed_count"
)


class PaperTableError(ValueError):
    """A table cannot be built: a file is missing a value, or it disagrees with its config."""


class ConfigValueError(PaperTableError):
    """A config file leaves a required value unset, in the file and in its base file."""

    def __init__(self, config_file: Path, dotted_key: str) -> None:
        self.key = dotted_key
        super().__init__(
            f"{config_file.name}: required value {dotted_key!r} is not set in the config "
            f"file or in its base file; the paper tables need {dotted_key}"
        )


@dataclass(frozen=True)
class Arm:
    """One configuration (one config_id) that a config file defines."""

    experiment: str
    config_id: str
    kind: str
    config_file: Path
    n_players: Optional[int]
    n_games: Optional[int]
    n_seeds: Optional[int]
    seed0: Optional[int]
    n_seeds_source: str
    methods: tuple[str, ...]
    simulate: bool
    cancel_prob: Optional[float]
    scenario: str
    study_title: str


@dataclass(frozen=True)
class ArmData:
    """An arm with the rows that fill it. ``status`` is ``present`` or ``dropped``."""

    arm: Arm
    status: str
    source_csv: Optional[Path]
    rows: Optional[pd.DataFrame]
    dropped_n_exact: Optional[int] = None
    dropped_n_seeds: Optional[int] = None


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with Path(path).open("rb") as fh:
            return tomllib.load(fh)
    except FileNotFoundError as exc:
        raise PaperTableError(f"config file not found: {path}") from exc


def _deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """Layer ``over`` onto ``base`` the way the runner does (``over`` wins, tables merge)."""
    out: dict[str, Any] = dict(base)
    for key, value in over.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _need(tbl: Any, key: str, dotted: str, config_file: Path) -> Any:
    """Return ``tbl[key]``, or raise ConfigValueError naming ``dotted`` when it is unset."""
    if not isinstance(tbl, Mapping) or tbl.get(key) in (None, ""):
        raise ConfigValueError(config_file, dotted)
    return tbl[key]


def _int_list(values: Any, dotted: str, config_file: Path) -> list[int]:
    if not isinstance(values, list) or not values:
        raise PaperTableError(f"{config_file.name}: {dotted} must be a non-empty list")
    return [int(v) for v in values]


def _study_title(config_file: Path) -> str:
    """The title from the config header (``# name.toml — title``), plus the check marker."""
    text = Path(config_file).read_text(encoding="utf-8")
    title_line = re.compile(r"^#\s*[\w.\-]+\.toml\s*\u2014\s*(.+?)\s*$")
    title = NOT_STATED + " in config header"
    for line in text.splitlines()[:6]:
        match = title_line.match(line)
        if match:
            title = match.group(1)
            break
    if "not a study item" in text:
        title += "; check config, not a study item (config header)"
    return title


def _protocol_norm(protocol_path: Path) -> str:
    return " ".join(Path(protocol_path).read_text(encoding="utf-8").split())


def _cite(key: str, protocol_norm: str) -> str:
    """Return a quote from the protocol as ``label: "text"``, or fail if the text is gone."""
    label, text = PROTOCOL_QUOTES[key]
    if " ".join(text.split()) not in protocol_norm:
        raise PaperTableError(
            f"PROTOCOL_v3.md no longer contains the text cited as {label}: {text!r}"
        )
    return f'{label}: "{text}"'


def _flag(series: pd.Series, column: str) -> np.ndarray:
    """Read a boolean ``*_undefined`` column; a blank or unknown value is an error."""
    values = series.astype(str).str.strip().str.lower()
    true = values.isin(["true", "1", "1.0"]).to_numpy()
    known = true | values.isin(["false", "0", "0.0"]).to_numpy()
    if not known.all():
        raise PaperTableError(f"column {column!r} holds a blank or non-boolean value")
    return true


def _require_columns(df: pd.DataFrame, columns: Sequence[str], source: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise PaperTableError(f"{source}: missing column(s) {missing}")


def _as_integers(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Store count columns as nullable integers, so a blank does not turn 500 into 500.0."""
    present = [c for c in columns if c in df.columns]
    return df.astype({c: "Int64" for c in present})


def _load_failures(results_dir: Path) -> pd.DataFrame:
    path = Path(results_dir) / FAILURES_FILE
    if not path.is_file():
        return pd.DataFrame(columns=["config_id", "method", "seed", "description"])
    return pd.read_csv(path)


def _load_dropped(results_dir: Path) -> pd.DataFrame:
    path = Path(results_dir) / DROPPED_SIZES_FILE
    if not path.is_file():
        return pd.DataFrame(columns=["config_id", "n_exact", "n_seeds"])
    df = pd.read_csv(path)
    _require_columns(df, ("config_id", "n_exact", "n_seeds"), DROPPED_SIZES_FILE)
    return df


def _manifest_of(csv_path: Path) -> dict[str, Any]:
    mpath = manifest_path_for(csv_path)
    if not mpath.is_file():
        raise PaperTableError(
            f"{csv_path.name} has no Manifest, so its config file cannot be traced (Req 16.2)"
        )
    return json.loads(mpath.read_text(encoding="utf-8"))


def _is_data_csv(csv_path: Path) -> bool:
    """A raw CSV, or the 3DM check CSV (its Manifest records a ``check`` table)."""
    if csv_path.name.endswith("_raw.csv"):
        return True
    if not manifest_path_for(csv_path).is_file():
        return False
    config = _manifest_of(csv_path).get("config")
    return isinstance(config, Mapping) and "check" in config


def discover_produced_configs(
    results_dir: Path = RESULTS_DIR, configs_dir: Path = CONFIGS_DIR
) -> dict[Path, list[Path]]:
    """Map each config file to the data CSVs whose Manifests cite it.

    The data CSVs are the raw CSVs and the 3DM check CSV. A config file that no data CSV cites
    produced nothing and is left out (for example ``baseline.toml``, which is a base file).
    """
    results_dir, configs_dir = Path(results_dir), Path(configs_dir).resolve()
    produced: dict[Path, list[Path]] = {}
    for csv_path in sorted(results_dir.glob("*.csv")):
        if not _is_data_csv(csv_path):
            continue
        cited = [
            Path(entry["path"]).resolve()
            for entry in _manifest_of(csv_path).get("sources", [])
            if isinstance(entry, Mapping) and "path" in entry
        ]
        configs = [p for p in cited if p.suffix == ".toml" and p.parent == configs_dir]
        if not configs:
            raise PaperTableError(
                f"{csv_path.name}: its Manifest cites no config file in {configs_dir}"
            )
        for config in configs:
            produced.setdefault(config, []).append(csv_path)
    return produced


_SINGLE_GROUP_KEYS = (
    "id", "run", "check", "sizes", "grid", "static", "dynamic", "sweep", "small_instance",
    "scenario", "config", "sim",
)


def _groups(doc: Mapping[str, Any]) -> list[tuple[Optional[str], Mapping[str, Any]]]:
    """One group per experiment file. A file of named blocks (scenarios.toml) has one each."""
    if any(key in doc for key in _SINGLE_GROUP_KEYS):
        return [(None, doc)]
    return [
        (name, block) for name, block in doc.items()
        if isinstance(block, Mapping) and "run" in block
    ]


def _read_base(configs_dir: Path, base_name: str, config_file: Path) -> dict[str, Any]:
    base_file = Path(configs_dir) / f"{base_name}.toml"
    if not base_file.is_file():
        raise PaperTableError(f"{config_file.name}: base file {base_file.name} not found")
    return _read_toml(base_file)


def _seed_source(block: Mapping[str, Any], base: Mapping[str, Any], base_name: str,
                 config_file: Path) -> str:
    """Name the file that sets ``[run].n_seeds``, or fail naming the key."""
    if "n_seeds" in block.get("run", {}):
        return "config file"
    if "n_seeds" in base.get("run", {}):
        return f"{base_name}.toml"
    raise ConfigValueError(config_file, "[run].n_seeds")


def _extension_sizes(config_file: Path, block: Mapping[str, Any], runner_id: str, cid: str,
                     players: list[int]) -> tuple[int, int]:
    """Players and games of a doubling-extension cell, accepted only when the config allows it."""
    ext = block.get("extension", {})
    start = int(_need(ext, "start_players", "[extension].start_players", config_file))
    game_count = int(_need(ext, "game_count", "[extension].game_count", config_file))
    match = re.fullmatch(rf"{re.escape(runner_id)}_(\d+)x(\d+)", cid)
    if match is None:
        raise PaperTableError(f"{config_file.name}: raw config_id {cid!r} matches no cell")
    n_players, n_games = int(match.group(1)), int(match.group(2))
    ratio = n_players // start if n_players % start == 0 else 0
    doubling = ratio >= 1 and (ratio & (ratio - 1)) == 0
    if not doubling or n_games != game_count or n_players <= max(players):
        raise PaperTableError(
            f"{config_file.name}: raw config_id {cid!r} is not a doubling extension cell "
            f"({start} players doubled, {game_count} games)"
        )
    return n_players, n_games


def _float_or_none(value: Any) -> Optional[float]:
    return None if value is None else float(value)


def _group_arms(config_file: Path, configs_dir: Path, doc: Mapping[str, Any],
                group_name: Optional[str], block: Mapping[str, Any], title: str,
                raw_ids: Sequence[str]) -> list[Arm]:
    """Every arm one experiment group defines, with its sizes, seeds, and methods."""
    base_name = str(block.get("base", doc.get("base", "baseline")))
    base = _read_base(configs_dir, base_name, config_file)
    experiment = (
        group_name if group_name is not None
        else str(block.get("id", doc.get("id", config_file.stem)))
    )
    runner_id = f"scenario_{group_name}" if group_name is not None else experiment
    letter = group_name or ""
    if "check" in block:
        methods = [str(m) for m in _need(_merged(base, block, "run"), "methods",
                                          "[run].methods", config_file)]
        return [Arm(experiment, experiment, "reduction", config_file, None, None, None,
                    None, "not applicable", tuple(methods), False, None, letter, title)]

    run_tbl = _merged(base, block, "run")
    scen_tbl = _merged(base, block, "scenario")
    sim_tbl = _merged(base, block, "sim")
    n_seeds_source = _seed_source(block, base, base_name, config_file)
    n_seeds = int(_need(run_tbl, "n_seeds", "[run].n_seeds", config_file))
    seed0 = int(_need(run_tbl, "seed0", "[run].seed0", config_file))
    methods = [str(m) for m in _need(run_tbl, "methods", "[run].methods", config_file)]
    simulate = bool(block.get("simulate", False))

    def make(config_id: str, kind: str, n_players: int, n_games: int, arm_methods: Sequence[str],
             simulate_flag: bool, cancel: Optional[float]) -> Arm:
        return Arm(
            experiment=experiment, config_id=config_id, kind=kind, config_file=config_file,
            n_players=n_players, n_games=n_games, n_seeds=n_seeds, seed0=seed0,
            n_seeds_source=n_seeds_source, methods=tuple(str(m) for m in arm_methods),
            simulate=simulate_flag, cancel_prob=cancel, scenario=letter, study_title=title,
        )

    if "grid" in block and ("players" in block["grid"] or "games" in block["grid"]):
        grid = block["grid"]
        players = _int_list(_need(grid, "players", "[grid].players", config_file),
                            "[grid].players", config_file)
        games = _int_list(_need(grid, "games", "[grid].games", config_file),
                          "[grid].games", config_file)
        arms = [make(f"{runner_id}_{p}x{g}", "scalability", p, g, methods, False, None)
                for p in players for g in games]
        known = {arm.config_id for arm in arms}
        for cid in sorted(set(raw_ids) - known):
            p, g = _extension_sizes(config_file, block, runner_id, cid, players)
            arms.append(make(cid, "extension", p, g, methods, False, None))
        return arms

    return _sized_arms(config_file, block, runner_id, scen_tbl, sim_tbl, methods, simulate,
                       make)


def _merged(base: Mapping[str, Any], block: Mapping[str, Any], section: str) -> dict[str, Any]:
    """A section as the runner sees it: the base table with the block's values on top."""
    return _deep_merge(base.get(section, {}), block.get(section, {}))


def _sized_arms(config_file: Path, block: Mapping[str, Any], runner_id: str,
                scen_tbl: Mapping[str, Any], sim_tbl: Mapping[str, Any],
                methods: list[str], simulate: bool, make) -> list[Arm]:
    """Arms of the config shapes that set one instance size per arm (sizes, ablation, sweep)."""
    if "sizes" in block:
        arms = []
        for entry in block["sizes"]:
            n = int(_need(entry, "n_players", "[[sizes]].n_players", config_file))
            g = int(_need(entry, "n_games", "[[sizes]].n_games", config_file))
            arms.append(make(f"{runner_id}_{n}x{g}", "sizes", n, g, methods, False, None))
        return arms

    if "static" in block or "dynamic" in block:
        arms = []
        for blk_name, dynamic in (("static", False), ("dynamic", True)):
            if blk_name not in block:
                continue
            blk = block[blk_name]
            blk_methods = _need(blk, "methods", f"[{blk_name}].methods", config_file)
            blk_sim = _deep_merge(sim_tbl, blk.get("sim", {})) if dynamic else {}
            n = int(_need(scen_tbl, "n_players", "[scenario].n_players", config_file))
            g = int(_need(scen_tbl, "n_games", "[scenario].n_games", config_file))
            arms.append(make(f"{runner_id}_{blk_name}", "ablation", n, g, blk_methods,
                             dynamic, _float_or_none(blk_sim.get("cancel_prob"))))
        return arms

    if "sweep" in block:
        sweep = block["sweep"]
        field = str(_need(sweep, "field", "[sweep].field", config_file))
        values = _need(sweep, "values", "[sweep].values", config_file)
        section, _, name = field.partition(".")
        if section not in ("scenario", "config", "sim") or not name:
            raise PaperTableError(f"{config_file.name}: sweep field {field!r} is not supported")
        arms = []
        for value in values:
            over: dict[str, dict[str, Any]] = {"scenario": dict(scen_tbl), "sim": dict(sim_tbl)}
            if section in over:
                over[section][name] = value
            n = int(_need(over["scenario"], "n_players", "[scenario].n_players", config_file))
            g = int(_need(over["scenario"], "n_games", "[scenario].n_games", config_file))
            cancel = _float_or_none(over["sim"].get("cancel_prob"))
            arms.append(make(f"{runner_id}_{name}={value}", "sweep", n, g, methods,
                             simulate, cancel))
        return arms

    n = int(_need(scen_tbl, "n_players", "[scenario].n_players", config_file))
    g = int(_need(scen_tbl, "n_games", "[scenario].n_games", config_file))
    arms = [make(runner_id, "plain", n, g, methods, simulate,
                 _float_or_none(sim_tbl.get("cancel_prob")))]
    if "small_instance" in block:
        small = block["small_instance"]
        small_scen = _deep_merge(scen_tbl, small.get("scenario", {}))
        sn = int(_need(small_scen, "n_players", "[small_instance.scenario].n_players",
                       config_file))
        sg = int(_need(small_scen, "n_games", "[small_instance.scenario].n_games", config_file))
        small_methods = small.get("methods", methods)
        arms.append(make(f"{runner_id}_small", "small", sn, sg, small_methods, False, None))
    return arms


def resolve_arms(
    config_file: Path,
    configs_dir: Path = CONFIGS_DIR,
    raw_config_ids: Sequence[str] = (),
) -> list[Arm]:
    """Every arm a config file defines, resolved as the runner resolves it.

    ``raw_config_ids`` are the config_id values found in the raw CSV. They are needed only for
    the scalability doubling extension, whose cells the config does not list one by one.
    A missing required value raises ConfigValueError, which names the key.
    """
    config_file = Path(config_file)
    doc = _read_toml(config_file)
    title = _study_title(config_file)
    arms: list[Arm] = []
    for group_name, block in _groups(doc):
        arms.extend(_group_arms(config_file, Path(configs_dir), doc, group_name, block, title,
                                list(raw_config_ids)))
    return arms


def _config_ids(df: pd.DataFrame) -> Optional[set[str]]:
    """The config_id values of a raw CSV, or None for the 3DM check CSV (it has none)."""
    if "config_id" not in df.columns:
        return None
    return set(df["config_id"].astype(str))


def load_arms(
    results_dir: Path = RESULTS_DIR, configs_dir: Path = CONFIGS_DIR
) -> list[ArmData]:
    """Pair every arm of every produced config with its rows, or with its dropped-size record.

    An arm with no rows is an error unless the E6 keep rule dropped it (its record is in
    e6_dropped_sizes.csv). A raw config_id that no config arm explains is an error too.
    """
    results_dir, configs_dir = Path(results_dir), Path(configs_dir)
    produced = discover_produced_configs(results_dir, configs_dir)
    dropped = _load_dropped(results_dir)
    out: list[ArmData] = []
    used_dropped: set[str] = set()
    for config in sorted(produced, key=lambda p: p.name):
        csvs = produced[config]
        frames = {csv: pd.read_csv(csv) for csv in csvs}
        ids = {csv: _config_ids(frames[csv]) for csv in csvs}
        raw_ids = sorted(set().union(*(s for s in ids.values() if s is not None)))
        arms = resolve_arms(config, configs_dir, raw_ids)
        explained: set[str] = set()
        for arm in arms:
            if arm.kind == "reduction":
                if len(csvs) != 1:
                    raise PaperTableError(f"{config.name}: expected one check CSV, got {len(csvs)}")
                out.append(ArmData(arm, "present", csvs[0], frames[csvs[0]]))
                continue
            owners = [csv for csv in csvs if ids[csv] is not None and arm.config_id in ids[csv]]
            if len(owners) > 1:
                raise PaperTableError(f"{arm.config_id} appears in more than one raw CSV")
            if owners:
                frame = frames[owners[0]]
                rows = frame[frame["config_id"].astype(str) == arm.config_id].reset_index(drop=True)
                out.append(ArmData(arm, "present", owners[0], rows))
                explained.add(arm.config_id)
                continue
            record = dropped[dropped["config_id"].astype(str) == arm.config_id]
            if arm.kind == "sizes" and not record.empty:
                row = record.iloc[0]
                out.append(ArmData(arm, "dropped", results_dir / DROPPED_SIZES_FILE, None,
                                   int(row["n_exact"]), int(row["n_seeds"])))
                used_dropped.add(arm.config_id)
                continue
            raise PaperTableError(
                f"{config.name}: configuration {arm.config_id!r} has no rows in its raw CSV "
                "and is not a dropped E6 size"
            )
        unexplained = sorted(set(raw_ids) - explained)
        if unexplained:
            raise PaperTableError(
                f"{config.name}: raw CSV has config_id(s) {unexplained} the config does not define"
            )
    orphan = sorted(set(dropped["config_id"].astype(str)) - used_dropped)
    if orphan:
        raise PaperTableError(f"{DROPPED_SIZES_FILE} lists size(s) no config defines: {orphan}")
    return out


def _missing_reason(expected: Sequence[int], present: set[int], failures: pd.DataFrame,
                    config_id: str, method: Optional[str] = None) -> str:
    """Why a configuration or method has fewer seed rows than its config asks for.

    The reason is read from failures.csv. A seed with no failure record is listed as having
    no recorded cause, so the table never gives a reason the files do not contain.
    """
    missing = [s for s in expected if s not in present]
    if not missing:
        return ""
    scope = f"method {method}" if method else "configuration"
    fails = failures[failures["config_id"].astype(str) == config_id]
    if method is not None:
        fails = fails[fails["method"].astype(str) == method]
    failed_seeds = sorted({int(s) for s in fails["seed"]} & set(missing))
    unexplained = [s for s in missing if s not in failed_seeds]
    parts = [f"{scope}: {len(missing)} of {len(expected)} expected seed(s) have no row"]
    if failed_seeds:
        described = sorted({str(d)[:160] for d in fails.loc[fails["seed"].isin(failed_seeds),
                                                          "description"]})
        parts.append(
            f"failures.csv records seed(s) {failed_seeds}: {'; '.join(described)}"
        )
    if unexplained:
        parts.append(
            f"failures.csv has no row for {len(unexplained)} seed(s) (first {unexplained[:5]}); "
            "the result files record no cause"
        )
    return "; ".join(parts)


def _check_arm_rows(arm: Arm, rows: pd.DataFrame) -> None:
    """Refuse rows whose sizes or seeds disagree with the config (the table never guesses)."""
    if arm.n_players is not None:
        players = sorted(set(pd.to_numeric(rows["n_players"], errors="raise").astype(int)))
        games = sorted(set(pd.to_numeric(rows["n_games"], errors="raise").astype(int)))
        if players != [arm.n_players] or games != [arm.n_games]:
            raise PaperTableError(
                f"{arm.config_id} ({arm.config_file.name}): raw rows have n_players {players} "
                f"and n_games {games}, but the config gives {arm.n_players} and {arm.n_games}"
            )
    if rows.duplicated(["method", "seed"]).any():
        raise PaperTableError(f"{arm.config_id}: a (method, seed) pair appears more than once")
    if arm.seed0 is not None and arm.n_seeds is not None:
        seeds = pd.to_numeric(rows["seed"], errors="raise").astype(int)
        allowed = set(range(arm.seed0, arm.seed0 + arm.n_seeds))
        stray = sorted(set(seeds) - allowed)
        if stray:
            raise PaperTableError(
                f"{arm.config_id}: seed(s) {stray[:5]} lie outside the configured range "
                f"{arm.seed0} to {arm.seed0 + arm.n_seeds - 1}"
            )


def _t1_present_rows(item: ArmData, failures: pd.DataFrame) -> list[dict[str, Any]]:
    arm, rows = item.arm, item.rows
    if rows is None or item.source_csv is None:
        raise PaperTableError(f"{arm.config_id}: no raw rows were loaded for this arm")
    _check_arm_rows(arm, rows)
    seeds_raw = {int(s) for s in rows["seed"]}
    seed_range = list(range(arm.seed0, arm.seed0 + arm.n_seeds))
    seed_count_ok = len(seeds_raw) == arm.n_seeds
    config_reason = "" if seed_count_ok else _missing_reason(
        seed_range, seeds_raw, failures, arm.config_id)
    method_seeds = {m: {int(s) for s in rows.loc[rows["method"] == m, "seed"]}
                    for m in arm.methods}
    stray = sorted(set(rows["method"].astype(str)) - set(arm.methods))
    if stray:
        raise PaperTableError(f"{arm.config_id}: raw methods {stray} are not configured")
    with_rows = [s for s in method_seeds.values() if s]
    paired = len(set.intersection(*with_rows)) if with_rows else 0
    out = []
    for method in arm.methods:
        seeds_m = method_seeds[method]
        method_ok = len(seeds_m) == arm.n_seeds
        method_reason = "" if method_ok else _missing_reason(
            seed_range, seeds_m, failures, arm.config_id, method)
        reason = method_reason or config_reason
        out.append({
            "experiment": arm.experiment, "config_id": arm.config_id, "method": method,
            "arm_kind": arm.kind, "n_players": arm.n_players, "n_games": arm.n_games,
            "n_seeds_config": arm.n_seeds, "n_seeds_config_source": arm.n_seeds_source,
            "n_seeds_raw": len(seeds_raw), "method_rows": len(seeds_m),
            "n_paired_instances": paired, "seed_count_matches_config": seed_count_ok,
            "method_rows_match_config": method_ok, "reason": reason,
            "source_file": item.source_csv.name, "source_config": arm.config_file.name,
        })
    return out


def _t1_dropped_row(item: ArmData) -> dict[str, Any]:
    arm = item.arm
    return {
        "experiment": arm.experiment, "config_id": arm.config_id, "method": "(all methods)",
        "arm_kind": arm.kind, "n_players": arm.n_players, "n_games": arm.n_games,
        "n_seeds_config": arm.n_seeds, "n_seeds_config_source": arm.n_seeds_source,
        "n_seeds_raw": 0, "method_rows": 0, "n_paired_instances": 0,
        "seed_count_matches_config": False, "method_rows_match_config": False,
        "reason": (
            f"dropped by the exact-seed keep rule (Req 13.6): {item.dropped_n_exact} exact of "
            f"{item.dropped_n_seeds} seeds; listed in {DROPPED_SIZES_FILE}"
        ),
        "source_file": DROPPED_SIZES_FILE, "source_config": arm.config_file.name,
    }


def _t1_reduction_row(item: ArmData) -> dict[str, Any]:
    arm = item.arm
    if item.rows is None or item.source_csv is None:
        raise PaperTableError(f"{arm.config_id}: no raw rows were loaded for this arm")
    return {
        "experiment": arm.experiment, "config_id": arm.config_id, "method": arm.methods[0],
        "arm_kind": arm.kind, "n_players": None, "n_games": None,
        "n_seeds_config": None, "n_seeds_config_source": arm.n_seeds_source,
        "n_seeds_raw": None, "method_rows": len(item.rows), "n_paired_instances": None,
        "seed_count_matches_config": None, "method_rows_match_config": None,
        "reason": (
            "not applicable: the [check] table defines an instance grid (q_values, "
            "n_random_per_q, rng_seed), not seeded replications; method_rows counts 3DM "
            "instances"
        ),
        "source_file": item.source_csv.name, "source_config": arm.config_file.name,
    }


def build_t1_sizes(
    results_dir: Path = RESULTS_DIR,
    configs_dir: Path = CONFIGS_DIR,
    *,
    arms: Optional[Sequence[ArmData]] = None,
) -> pd.DataFrame:
    """T1: instance sizes, seed counts, and paired instances per configuration and method.

    One row per configuration and configured method. ``seed_count_matches_config`` compares the
    distinct raw seeds with ``[run].n_seeds``. A mismatch carries its reason from failures.csv.
    """
    results_dir = Path(results_dir)
    items = load_arms(results_dir, configs_dir) if arms is None else list(arms)
    failures = _load_failures(results_dir)
    rows: list[dict[str, Any]] = []
    for item in items:
        if item.status == "dropped":
            rows.append(_t1_dropped_row(item))
        elif item.arm.kind == "reduction":
            rows.append(_t1_reduction_row(item))
        else:
            rows.extend(_t1_present_rows(item, failures))
    table = pd.DataFrame(rows, columns=T1_COLUMNS)
    return _as_integers(table, ("n_players", "n_games", "n_seeds_config", "n_seeds_raw",
                                "method_rows", "n_paired_instances"))


def _reproducibility(arm: Arm, protocol: str) -> tuple[str, str]:
    """The reproducibility status and its protocol reference for one configuration.

    Scenarios B to H are reproducibility checks (D25). The protocol lists scenario A among the
    checks in F10 but names no parent for it, so A's parent is recorded as not stated. Every
    other status comes from a protocol row, or is NOT_STATED when no row gives one.
    """
    if arm.scenario:
        if arm.scenario == "A":
            return (
                "reproducibility check (protocol F10); no parent arm is named",
                f"{_cite('F10', protocol)}; parent: {NOT_STATED}",
            )
        parent = SCENARIO_PARENTS.get(arm.scenario, NOT_STATED)
        return (
            f"reproducibility check against {parent} (parent per Req 20.4)",
            f"{_cite('D25', protocol)}; {_cite('D25_not_separate', protocol)}",
        )
    name = arm.experiment
    if name.startswith("realgeo"):
        return ("check reported beside the sf_city_land arm at the same seeds",
                _cite("D28", protocol))
    if name == "gamma":
        return ("null result reported", _cite("D36", protocol))
    if name == "alpha":
        return ("descriptive, no test", _cite("F19", protocol))
    if name == "scalability":
        return ("separate job", _cite("SECTION3_SCALE", protocol))
    if name == "tau":
        return (NOT_STATED, _cite("D22", protocol))
    if arm.kind == "reduction":
        return (NOT_STATED, _cite("F14", protocol))
    if name.startswith("E"):
        return ("study arm (not a reproducibility check)",
                "PROTOCOL_v3.md section 3 (experiment list); D25 applies to scenarios only")
    return (NOT_STATED, "")


def build_t2_grid(
    results_dir: Path = RESULTS_DIR,
    configs_dir: Path = CONFIGS_DIR,
    protocol_path: Path = PROTOCOL_PATH,
    *,
    arms: Optional[Sequence[ArmData]] = None,
) -> pd.DataFrame:
    """T2: one row per experiment, configuration, and scenario, with its reproducibility status."""
    protocol = _protocol_norm(protocol_path)
    items = load_arms(results_dir, configs_dir) if arms is None else list(arms)
    rows = []
    for item in items:
        arm = item.arm
        status, reference = _reproducibility(arm, protocol)
        rows.append({
            "experiment": arm.experiment, "config_id": arm.config_id,
            "scenario": arm.scenario, "arm_kind": arm.kind,
            "n_seeds_config": arm.n_seeds, "study_role": arm.study_title,
            "reproducibility_status": status, "protocol_reference": reference,
            "source_file": (item.source_csv.name if item.source_csv else DROPPED_SIZES_FILE),
            "source_config": arm.config_file.name,
        })
    return pd.DataFrame(rows, columns=T2_COLUMNS)


def _gap_summary(gaps: np.ndarray) -> dict[str, float]:
    """Mean, median, min, max, and sample SD of the defined gaps. Empty input gives NaN."""
    if gaps.size == 0:
        nan = float("nan")
        return {"gap_mean": nan, "gap_median": nan, "gap_min": nan, "gap_max": nan,
                "gap_sd": nan}
    return {
        "gap_mean": float(np.mean(gaps)),
        "gap_median": float(np.median(gaps)),
        "gap_min": float(np.min(gaps)),
        "gap_max": float(np.max(gaps)),
        "gap_sd": float(np.std(gaps, ddof=1)) if gaps.size > 1 else float("nan"),
    }


def _exact_cell_rows(item: ArmData) -> list[dict[str, Any]]:
    """Every method of one exact cell, with its Req 6.9 gap distribution.

    The gap of a seed is (Y_exact - Y_method) / Y_exact, where Y is formed_count and Y_exact is
    the B5 count on the same seed. It is undefined where Y_exact is 0 or B5 has no row. For
    every method other than B5, the raw formation_gap and its undefined flag must agree with
    this formula on every seed, or the build stops.
    """
    arm, rows = item.arm, item.rows
    if rows is None:
        raise PaperTableError(f"{arm.config_id}: no raw rows were loaded for this arm")
    _require_columns(rows, EXACT_COLUMNS, arm.config_file.name)
    b5 = rows[rows["method"] == EXACT_METHOD]
    if b5["seed"].duplicated().any():
        raise PaperTableError(f"{arm.config_id}: B5 has two rows for one seed")
    y_exact = pd.Series(
        pd.to_numeric(b5["formed_count"], errors="coerce").to_numpy(dtype=float),
        index=b5["seed"].astype(int).to_numpy(),
    )
    cell_defined = int((y_exact.dropna() > 0).sum())
    cell_has_exact_game = cell_defined > 0
    cell_status = (
        "undefined: no exact game forms in any seed (Req 6.9)" if not cell_has_exact_game
        else f"gap defined on {cell_defined} of {len(y_exact)} seeds (Req 6.9)"
    )
    out = []
    for method in arm.methods:
        sub = rows[rows["method"] == method]
        base = {"experiment": arm.experiment, "cell": arm.config_id, "method": method,
                "n_players": arm.n_players, "n_games": arm.n_games,
                "source_file": item.source_csv.name if item.source_csv else "",
                "source_config": arm.config_file.name, "cell_gap_status": cell_status}
        if sub.empty:
            out.append({**base, "n_seeds": 0})
            continue
        if sub["seed"].duplicated().any():
            raise PaperTableError(f"{arm.config_id}/{method}: two rows for one seed")
        seeds = sub["seed"].astype(int).to_numpy()
        y_m = pd.to_numeric(sub["formed_count"], errors="coerce").to_numpy(dtype=float)
        if np.isnan(y_m).any():
            raise PaperTableError(f"{arm.config_id}/{method}: formed_count is blank on a seed")
        y_ex = y_exact.reindex(seeds).to_numpy(dtype=float)
        defined = np.isfinite(y_ex) & (y_ex > 0)
        gap = np.full(seeds.shape, np.nan)
        gap[defined] = (y_ex[defined] - y_m[defined]) / y_ex[defined]
        raw_gap = pd.to_numeric(sub["formation_gap"], errors="coerce").to_numpy(dtype=float)
        if method != EXACT_METHOD:
            flags = _flag(sub["formation_gap_undefined"], "formation_gap_undefined")
            if not np.array_equal(flags, ~defined):
                raise PaperTableError(
                    f"{arm.config_id}/{method}: formation_gap_undefined disagrees with Req 6.9"
                )
            if not np.allclose(raw_gap[defined], gap[defined], rtol=0.0,
                               atol=GAP_TOLERANCE) or np.isfinite(raw_gap[~defined]).any():
                raise PaperTableError(
                    f"{arm.config_id}/{method}: raw formation_gap disagrees with the Req 6.9 "
                    "formula"
                )
        gaps = gap[defined]
        status = sub["solver_status"]
        out.append({
            **base,
            "n_seeds": int(seeds.size),
            "n_gap_defined": int(gaps.size),
            "n_gap_undefined": int(seeds.size - gaps.size),
            **_gap_summary(gaps),
            "n_gap_zero": int(np.sum(gaps == 0.0)),
            "raw_formation_gap_nonblank": int(np.isfinite(raw_gap).sum()),
            "gap_basis": BASIS_B5 if method == EXACT_METHOD else BASIS_OTHER,
            "n_optimal": int((status.astype(str) == "OPTIMAL").sum()),
            "n_solver_status_blank": int(status.isna().sum()),
            "n_exact_label_exact": int((sub["exact_label"].astype(str) == "exact").sum()),
        })
    return out


def _dropped_exact_row(item: ArmData) -> dict[str, Any]:
    arm = item.arm
    return {
        "experiment": arm.experiment, "cell": arm.config_id, "method": EXACT_METHOD,
        "n_players": arm.n_players, "n_games": arm.n_games, "n_seeds": item.dropped_n_seeds,
        "cell_gap_status": (
            "dropped by the exact-seed keep rule (Req 13.6); no raw rows; "
            f"listed in {DROPPED_SIZES_FILE}"
        ),
        "n_exact_label_exact": item.dropped_n_exact, "gap_basis": "not computed: no raw rows",
        "source_file": DROPPED_SIZES_FILE, "source_config": arm.config_file.name,
    }


def build_t3_exact_grid(
    results_dir: Path = RESULTS_DIR,
    configs_dir: Path = CONFIGS_DIR,
    *,
    arms: Optional[Sequence[ArmData]] = None,
) -> pd.DataFrame:
    """T3: every exact-solver cell (each arm whose config runs B5), including empty ones.

    A dropped E6 size stays in the table with its status. No cell is removed.
    """
    items = load_arms(results_dir, configs_dir) if arms is None else list(arms)
    rows: list[dict[str, Any]] = []
    for item in items:
        arm = item.arm
        if arm.kind == "reduction" or EXACT_METHOD not in arm.methods:
            continue
        if item.status == "dropped":
            rows.append(_dropped_exact_row(item))
        else:
            rows.extend(_exact_cell_rows(item))
    table = pd.DataFrame(rows, columns=T3_COLUMNS)
    return _as_integers(table, ("n_players", "n_games", "n_seeds", "n_gap_defined",
                                "n_gap_undefined", "n_gap_zero", "raw_formation_gap_nonblank",
                                "n_optimal", "n_solver_status_blank", "n_exact_label_exact"))


def _gate_minimum(n_seeds: Optional[int]) -> int:
    if n_seeds not in D17_GATE_MINIMUM:
        raise PaperTableError(
            f"no D17 gate is set for a {n_seeds}-seed cell (D17 covers 30 and 100 seeds)"
        )
    return D17_GATE_MINIMUM[n_seeds]


def _recovery_split(items: Sequence[ArmData]) -> tuple[list[ArmData], list[str]]:
    """The dynamic (recovery) arms, and the static arms that carry the columns but run no cancels."""
    recovery, static = [], []
    for item in items:
        if item.status != "present" or item.arm.kind == "reduction" or item.rows is None:
            continue
        if "recovery_rate_undefined" not in item.rows.columns:
            continue
        (recovery if item.arm.simulate else static).append(item)
    return recovery, sorted(item.arm.config_id for item in static)


def _t4_rows(item: ArmData, protocol: str) -> list[dict[str, Any]]:
    arm, rows = item.arm, item.rows
    if rows is None:
        raise PaperTableError(f"{arm.config_id}: no raw rows were loaded for this arm")
    _require_columns(rows, RECOVERY_COLUMNS, arm.config_file.name)
    gate = _gate_minimum(arm.n_seeds)
    out = []
    for method in arm.methods:
        sub = rows[rows["method"] == method]
        flag = _flag(sub["recovery_rate_undefined"], "recovery_rate_undefined")
        value = pd.to_numeric(sub["recovery_rate"], errors="coerce").to_numpy(dtype=float)
        defined = ~flag
        if not np.array_equal(defined, np.isfinite(value)):
            raise PaperTableError(
                f"{arm.config_id}/{method}: recovery_rate and recovery_rate_undefined disagree"
            )
        n_defined = int(defined.sum())
        short = n_defined < gate
        reason = ""
        if short:
            parts = [_cite("D17", protocol)]
            if arm.cancel_prob == 0.0:
                parts.append(_cite("F2", protocol))
            reason = "; ".join(parts)
        out.append({
            "experiment": arm.experiment, "config_id": arm.config_id, "method": method,
            "cancel_prob": arm.cancel_prob, "n_replications": int(sub.shape[0]),
            "n_recovery_defined": n_defined, "n_seeds_config": arm.n_seeds,
            "gate_minimum_defined": gate, "shortfall_d17": short,
            "defined_short_by": (gate - n_defined) if short else None,
            "reason": reason, "source_file": item.source_csv.name if item.source_csv else "",
            "source_config": arm.config_file.name,
        })
    return out


def build_t4_recovery_disclosure(
    results_dir: Path = RESULTS_DIR,
    configs_dir: Path = CONFIGS_DIR,
    protocol_path: Path = PROTOCOL_PATH,
    *,
    arms: Optional[Sequence[ArmData]] = None,
) -> pd.DataFrame:
    """T4: defined recovery-rate counts per dynamic (method) cell, flagged under D17.

    A cell is flagged when fewer than 25 of 30 (or 84 of 100) replications have a defined
    recovery rate. Flagged cells stay in the table, and the threshold does not change.
    """
    protocol = _protocol_norm(protocol_path)
    items = load_arms(results_dir, configs_dir) if arms is None else list(arms)
    recovery, _ = _recovery_split(items)
    rows: list[dict[str, Any]] = []
    for item in recovery:
        rows.extend(_t4_rows(item, protocol))
    table = pd.DataFrame(rows, columns=T4_COLUMNS)
    return _as_integers(table, ("n_replications", "n_recovery_defined", "n_seeds_config",
                                "gate_minimum_defined", "defined_short_by"))


def _zero_reason(arm: Arm, protocol: str) -> str:
    """The reason the protocol gives for a zero-formation cell, or NOT_STATED.

    Only the E6 50 x 5 cell has a reason in the protocol (D20). Every other zero-formation cell
    is listed with NOT_STATED, so no reason is made up for it.
    """
    if arm.experiment == E6_EXPERIMENT and (arm.n_players, arm.n_games) == ZERO_PILOT_SIZE:
        return _cite("D20", protocol)
    return NOT_STATED


def build_t5_zero_formation(
    results_dir: Path = RESULTS_DIR,
    configs_dir: Path = CONFIGS_DIR,
    protocol_path: Path = PROTOCOL_PATH,
    *,
    arms: Optional[Sequence[ArmData]] = None,
) -> pd.DataFrame:
    """T5: each (configuration, method) with formed_count 0 on every seed."""
    protocol = _protocol_norm(protocol_path)
    items = load_arms(results_dir, configs_dir) if arms is None else list(arms)
    treatment = _cite("D18", protocol)
    rows: list[dict[str, Any]] = []
    for item in items:
        arm = item.arm
        if item.status != "present" or item.rows is None or arm.kind == "reduction":
            continue
        _require_columns(item.rows, ("method", "formed_count"), arm.config_file.name)
        for method in arm.methods:
            sub = item.rows[item.rows["method"] == method]
            if sub.empty:
                continue
            formed = pd.to_numeric(sub["formed_count"], errors="coerce").to_numpy(dtype=float)
            if np.isnan(formed).any():
                raise PaperTableError(f"{arm.config_id}/{method}: formed_count is blank")
            if not (formed == 0).all():
                continue
            rows.append({
                "experiment": arm.experiment, "config_id": arm.config_id, "method": method,
                "n_players": arm.n_players, "n_games": arm.n_games,
                "n_seeds_rows": int(sub.shape[0]), "formed_count_max": int(formed.max()),
                "protocol_reason": _zero_reason(arm, protocol),
                "protocol_treatment": treatment,
                "source_file": item.source_csv.name if item.source_csv else "",
                "source_config": arm.config_file.name,
            })
    return pd.DataFrame(rows, columns=T5_COLUMNS)


TABLE_RULES = {
    T1_FILE: (
        "method_rows is the raw row count per method (one seed is one instance). "
        "seed_count_matches_config compares distinct raw seeds with [run].n_seeds; a mismatch "
        "carries its reason from failures.csv. Sizes come from the config and must equal the raw rows."
    ),
    T2_FILE: (
        "One row per configuration. study_role is the config header title. "
        "reproducibility_status follows the protocol row cited in protocol_reference."
    ),
    T3_FILE: (
        "Every exact cell. gap = (Y_exact - Y_method) / Y_exact per seed (Req 6.9); blank when "
        "no exact game forms on that seed. n_optimal counts solver_status OPTIMAL."
    ),
    T4_FILE: (
        "Dynamic cells only. defined = recovery_rate_undefined is False. Flag when defined < 25 "
        "of 30 or < 84 of 100 (D17). Thresholds are not changed."
    ),
    T5_FILE: (
        "Each (configuration, method) with formed_count 0 on every seed. protocol_reason is "
        "quoted from PROTOCOL_v3.md, or NOT_STATED."
    ),
}


def write_paper_tables(
    results_dir: Path = RESULTS_DIR,
    configs_dir: Path = CONFIGS_DIR,
    protocol_path: Path = PROTOCOL_PATH,
) -> list[Path]:
    """Build the five tables, then write each with its Manifest. Returns the written paths.

    Every table is built before the first file is written, so a failed check leaves no
    partial set of tables in the Results_Directory.
    """
    results_dir, configs_dir = Path(results_dir), Path(configs_dir)
    items = load_arms(results_dir, configs_dir)
    tables = {
        T1_FILE: build_t1_sizes(results_dir, configs_dir, arms=items),
        T2_FILE: build_t2_grid(results_dir, configs_dir, protocol_path, arms=items),
        T3_FILE: build_t3_exact_grid(results_dir, configs_dir, arms=items),
        T4_FILE: build_t4_recovery_disclosure(results_dir, configs_dir, protocol_path,
                                              arms=items),
        T5_FILE: build_t5_zero_formation(results_dir, configs_dir, protocol_path, arms=items),
    }
    raw_files = sorted({item.source_csv for item in items
                        if item.status == "present" and item.source_csv is not None},
                       key=lambda p: p.name)
    config_files = sorted({item.arm.config_file for item in items}, key=lambda p: p.name)
    used_configs = {p.name for p in config_files}
    not_producing = sorted(p.name for p in configs_dir.glob("*.toml") if p.name not in used_configs)
    _, static_excluded = _recovery_split(items)

    written: list[Path] = []
    for name, df in tables.items():
        path = results_dir / name
        df.to_csv(path, index=False)
        extra: dict[str, Any] = {
            "table": name,
            "row_count": int(len(df)),
            "rules": TABLE_RULES[name],
            "raw_files": [p.name for p in raw_files],
            "config_files": [p.name for p in config_files],
            "config_files_without_raw_csv": not_producing,
            "protocol_file": Path(protocol_path).name,
        }
        if name == T4_FILE:
            extra["static_configs_excluded"] = static_excluded
        write_manifest(path, sources=[*raw_files, *config_files, Path(protocol_path)],
                       extra=extra)
        written.append(path)
    return written


def main() -> int:
    """Write the five paper tables, unless the working tree is dirty (Req 20.12)."""
    from evaluation.run_all import _dirty_tree_refusal  # the guard run_all uses (V3.A12)

    refusal = _dirty_tree_refusal(RESULTS_DIR, REPO_ROOT)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return EXIT_DIRTY_TREE
    for path in write_paper_tables():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
