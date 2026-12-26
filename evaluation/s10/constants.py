"""S10 constants (requirements Glossary, Table 1 and design "Exit codes").

No engine import happens here, so importing this module has no side effect.
"""

from __future__ import annotations

from pathlib import Path

FROZEN_COMMIT = "e85f700c9d4ae1d72020543e0ec23f576b94b6cf"
START_COMMIT = "b1c2ba9b5ba41660813b8c069a43ea1a1fd6ccca"

REPO_ROOT = Path(__file__).resolve().parents[2]

# --- Output roots and development paths (R1.3) -----------------------------------
DEVELOPMENT_ROOT_REL = "evaluation/s10_development"
RESULTS_ROOT_REL = "evaluation/results_v5"
CONFIGS_REL = "evaluation/s10/configs"
DEVELOPMENT_ROOT = REPO_ROOT / DEVELOPMENT_ROOT_REL
RESULTS_ROOT = REPO_ROOT / RESULTS_ROOT_REL

S10_ROOTS_REL: tuple[str, ...] = (
    "evaluation/s10/",
    "evaluation/results_v5/",
    "evaluation/s10_development/",
    "tests/s10/",
)

SPEC_DIR_REL = ".kiro/specs/s10-robustness-v5"
DEVELOPMENT_LOG_REL = f"{DEVELOPMENT_ROOT_REL}/development_log.jsonl"
STATUS_FILE_REL = f"{DEVELOPMENT_ROOT_REL}/S10_STATUS.md"
DECISION_LOG_REL = f"{DEVELOPMENT_ROOT_REL}/decision_log.md"
STOPPED_FILE_REL = f"{DEVELOPMENT_ROOT_REL}/STOPPED.md"
FROZEN_DIGESTS_REL = "evaluation/s10/frozen_parent_digests.json"
V1_LOCK_REL = f"{DEVELOPMENT_ROOT_REL}/amendment_v1_lock.json"
AMENDMENT_V1_REL = f"{SPEC_DIR_REL}/amendment_s10_v1.json"
AMENDMENT_V2_REL = f"{SPEC_DIR_REL}/amendment_s10_v2.json"
FREEZE_RECORD_REL = f"{RESULTS_ROOT_REL}/s10_freeze_record.json"

# --- Frozen parent paths (Glossary: Frozen_Code_Paths, Frozen_Record_Paths) --------
CODE_ROOTS_REL: tuple[str, ...] = ("engine/", "evaluation/")
CODE_EXCLUDED_REL: tuple[str, ...] = (
    "evaluation/results_v4/",
    "evaluation/s9_development/",
    *S10_ROOTS_REL,
)
RECORD_ROOTS_REL: tuple[str, ...] = (
    "evaluation/results/",
    "evaluation/results_v2_archive/",
    "evaluation/results_v3_pilot/",
    "evaluation/results_v4/",
    "evaluation/s9_development/",
    "tests/",
    ".kiro/specs/s1-foundation/",
    ".kiro/specs/s2-research-engine/",
    ".kiro/specs/s9-static-formation-recovery-v4/",
)
RECORD_EXCLUDED_REL: tuple[str, ...] = ("tests/s10/",)

# --- Seeds (operating rule 7, R2) ----------------------------------------------------
SMOKE_SEEDS: tuple[int, ...] = tuple(range(1300, 1303))
DIAGNOSTIC_SEEDS: tuple[int, ...] = tuple(range(1300, 1310))
PILOT_SEEDS: tuple[int, ...] = tuple(range(1300, 1330))
FINAL_SEEDS: tuple[int, ...] = tuple(range(1700, 1900))
EXTENSION_SEED_RANGE: tuple[int, int] = (1900, 2299)  # inclusive, V2 records only
REPRO_SEEDS: tuple[int, ...] = tuple(range(1500, 1510))
FIXTURE_SEED_RANGE: tuple[int, int] = (0, 999)  # inclusive, tests and code checks only
PROTECTED_SEED_RANGES: tuple[tuple[int, int], ...] = ((1000, 1299), (1400, 1699))

SEEDS_BY_RUN_TYPE: dict[str, tuple[int, ...]] = {
    "smoke": SMOKE_SEEDS,
    "diagnostic": DIAGNOSTIC_SEEDS,
    "pilot": PILOT_SEEDS,
    "repro": REPRO_SEEDS,
    "final": FINAL_SEEDS,
}

# --- Methods (registry ids, R1.4) ----------------------------------------------------
METHOD_B1 = "B1"
METHOD_B2 = "B2"
METHOD_B3 = "B3"
METHOD_B4 = "B4"
METHOD_LR = "S9-Recovery-Main"
METHOD_SG = "Proposed"
METHOD_LQ = "S9-Recovery-LQ-Greedy"
METHOD_ROLLING = "S9-Recovery-Rolling"
METHOD_GLOBAL_CP = "S9-Recovery-CPSAT"

CORE_METHOD_SET: tuple[str, ...] = (
    METHOD_B1,
    METHOD_B2,
    METHOD_B3,
    METHOD_B4,
    METHOD_LR,
    METHOD_SG,
    METHOD_LQ,
)
S10_METHOD_SET: tuple[str, ...] = (*CORE_METHOD_SET, METHOD_ROLLING)
GAMMA_METHOD_SET: tuple[str, ...] = (METHOD_LR, METHOD_SG)

# --- Cells (Table 1) -----------------------------------------------------------------
BASELINE_CELL = "S10_BASE"
GAMMA_CELLS: tuple[str, ...] = ("S10_GAM050", "S10_GAM100", "S10_GAM200")
CELL_IDS: tuple[str, ...] = (
    "S10_BASE",
    "S10_TAU075",
    "S10_TAU100",
    "S10_GAM050",
    "S10_GAM100",
    "S10_GAM200",
    "S10_P010",
    "S10_P020",
    "S10_P040",
    "S10_P050",
    "S10_N250G5",
    "S10_N250G10",
    "S10_N1000G10",
    "S10_N1000G20",
    "S10_N2000G40",
    "S10_PL_UNIFORM",
    "S10_PL_FIELD",
    "S10_AR_PEAK",
    "S10_AR_BURST",
    "S10_CX_NEARKO",
    "S10_CX_RHO050",
)
assert len(CELL_IDS) == 21 and len(set(CELL_IDS)) == 21

# --- Random-stream tags (design: placement and arrival streams) ---------------------
PLACEMENT_STREAM_TAG = 0x53313050
ARRIVAL_STREAM_TAG = 0x53314152

# --- Exit codes (design "Exit codes", S9 values reused) -----------------------------
EXIT_OK = 0
EXIT_VERSION = 2
EXIT_TEST_GATE = 3
EXIT_GUARD = 4
EXIT_VIOLATION = 5
EXIT_ANALYSIS = 6
EXIT_MANIFEST = 7
EXIT_FAILURES = 8
EXIT_GIT = 9
EXIT_D38 = 10
