"""Driver for the E3G gate run (200 new seeds, 1100 to 1299, at p = 0.20 and 0.30).

This is the exact call used for the run reported in Section 7.6 of the paper. It
writes evaluation/results/e3g/ and would overwrite the saved results, so it refuses
to run unless --rerun is given. To check the reported numbers, do not re-run it:
run evaluation/e3g_analysis.py on the saved files instead.

Run from the repository root, with the project venv:
    PYTHONPATH=. .venv/bin/python3 evaluation/e3g_gate_driver.py --rerun

Recorded in HANDOFF 00000.6 and 00000.11.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from evaluation.runner import FailureLog, run_experiment  # noqa: E402

CONFIG = "evaluation/configs/e3g_gate_run.toml"
RESULTS = REPO / "evaluation" / "results" / "e3g"


def main() -> int:
    if "--rerun" not in sys.argv:
        print("Refusing to run: this re-runs E3G and overwrites", RESULTS)
        print("Pass --rerun to proceed. To check the reported numbers, run evaluation/e3g_analysis.py.")
        return 1
    failures = FailureLog()
    run_experiment(CONFIG, RESULTS, failures=failures, per_run_timeout_s=300.0)
    failures.write(RESULTS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
