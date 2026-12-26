"""Generated ledger rows and claim texts for the S10 claims-ledger tests (design P8; R13, R18.9, R18.10, R19.5).

``make_run_folder`` writes a minimal run folder (``run.json``, ``analysis/t.csv`` and its Manifest) of any
run type and status. ``TEXTS`` lists claim texts with the verdict the ledger must give. ``fake_final_run``
runs the real final analysis on a generated raw table and returns the run folder, so the ledger and the
report tests read the same files the study would write.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from evaluation.s10 import constants as C
from evaluation.s10.analysis import analyze
from evaluation.s10.analysis.claims import Claim
from evaluation.stats import StatsConfig
from tests.s10.helpers.raw_tables import failures_for, make_raw_table, small_plan, write_fake_run

FAST_CFG = StatsConfig(decimals=6, zero_method="wilcox", n_resamples=99, ci_method="BCa", rng_seed=20250602)
SCRIPT_IN_V2 = "evaluation/s10/analysis/analyze.py"
SCRIPT_NOT_IN_V2 = "evaluation/s10/analysis/one_off.py"
V2_SCRIPTS = (SCRIPT_IN_V2, "evaluation/s10/analysis/tables.py")

#: (text, accepted) pairs. ``accepted`` is the verdict of the text rules alone.
TEXTS: tuple[tuple[str, bool], ...] = (
    ("S10_BASE mean_per_seed_recovery = 0.52", True),
    ("LR recovers 0.52 of lost games in S10_P050", True),
    ("LR is better than B1 in S10_P050: mean paired difference 0.12", True),
    ("LR is robust in S10_TAU075 with a recovery of 0.4", True),
    ("LR is better than B1", False),
    ("The method is scalable", False),
    ("Rolling is faster at every size", False),
    ("S10_AR_PEAK shows a robust method", False),  # names a Cell but no measured value
    ("LR and SG are equivalent in S10_GAM100 (p = 0.4)", False),
    ("There is no effect of gamma in S10_GAM050 (p = 0.2)", False),
    ("LR is not significantly different from SG in S10_GAM200", False),
    ("More seeds repair the shortfall in S10_N2000G40 (150 of 200)", False),
    ("Additional replications would close the gap in S10_P050", False),
    ("This replaces the v4 claim for S10_BASE", False),
    ("S10_BASE strengthens the v4 result", False),
)


def make_run_folder(
    root: Path,
    *,
    run_type: str = "final",
    run_id: str = "s10f-ledger-test",
    status: str = "complete",
    manifest: bool = True,
    manifest_run_id: Optional[str] = None,
) -> Path:
    """A minimal run folder with one source CSV; returns the run folder."""
    run_dir = Path(root) / "runs" / run_id
    (run_dir / "analysis").mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps({"run_id": run_id, "run_type": run_type, "status": status, "config_ids": [C.BASELINE_CELL]}),
        encoding="utf-8",
    )
    (run_dir / "analysis" / "t.csv").write_text("config_id,x\nS10_BASE,1\n", encoding="utf-8")
    if manifest:
        (run_dir / "analysis" / "t.manifest.json").write_text(
            json.dumps({"run_id": manifest_run_id if manifest_run_id is not None else run_id, "evidence_label": "exploratory"}),
            encoding="utf-8",
        )
    return run_dir


def base_claim(run_dir: Path, run_type: str = "final", **overrides) -> Claim:
    values = dict(
        claim_id="c1",
        value=0.52,
        source_csv=Path(run_dir) / "analysis" / "t.csv",
        row_filter="config_id == 'S10_BASE'; column x",
        run_type=run_type,
        config_id="S10_BASE",
        method=C.METHOD_LR,
        seed_range="1700-1899",
        formula="column x of t.csv",
        claim_type="measured",
        script=SCRIPT_IN_V2 if run_type == "final" else "",
        text="S10_BASE mean_per_seed_recovery = 0.52",
    )
    values.update(overrides)
    return Claim(**values)


def fake_final_run(tmp_path: Path, *, rng_seed: int = 5, seeds_missing: float = 0.05) -> tuple[Path, Path]:
    """Write a generated final run, run the real analysis on it and return ``(run_dir, results_root)``."""
    plan = small_plan()
    raw, missing = make_raw_table(plan, rng_seed=rng_seed, p_missing=seeds_missing)
    run_dir = write_fake_run(tmp_path, raw, failures_for(missing))
    analyze.run_final(
        run_dir,
        v2=None,
        enforce_hashes=False,
        plan=plan,
        stats_cfg=FAST_CFG,
        development_root=tmp_path / "dev",
        results_root=tmp_path,
        cancel_probs={},
    )
    return run_dir, tmp_path
