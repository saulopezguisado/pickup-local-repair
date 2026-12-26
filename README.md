# Dynamic Local Recovery for Spatiotemporal Group Formation under Minimum-Roster Constraints

Code, configurations, synthetic data, raw results and analysis scripts for the paper of the same title
(`docs/paper_v6/PitchUp_Research_Paper_v6.pdf`).

Author: Saul Lopez Guisado, Senior Project, Lawrence Technological University.

## What this is

A pickup game needs a minimum number of players, and late cancellations can sink it. The paper proposes **local
repair (LR)**, which changes only the games that a cancellation or arrival affects, and compares it with four
baselines, three recovery competitors and an exact CP-SAT benchmark on synthetic San Francisco instances.

## Install

Python **3.13.13** exactly (the tests check the interpreter and package versions). Tested on macOS. The commands use
macOS/Linux shell syntax; Linux has not been tested.

```
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce the tables and figures

No experiment is re-run. Each command recomputes values from the raw result files and compares them with the paper.
Run from the project root.

```
python reproduce.py all          # every table and checked number (about a minute)
python reproduce.py table 5      # one table
python reproduce.py figure 1     # one figure
```

| Item | What it shows | Command |
|---|---|---|
| Table 1 | Related work (no computed numbers) | none |
| Tables 2, 3 | Static results | `python reproduce.py table 2` (and `3`) |
| Tables 4 to 7 | Recovery results and disruption | `python reproduce.py table 4` (to `7`) |
| Tables 8, 9 | Runtime and recovery measures | `python reproduce.py table 8` (and `9`) |
| Table 10 | Robustness summary | `python reproduce.py table 10` |
| Tables 11, 12 | Exact-solver grid | `python reproduce.py table 11` (and `12`) |
| Table A1 | Deviations from the plan (text) | none |
| Tables A2 to A9 | Appendix A | `python reproduce.py table A2` (to `A9`) |
| Tables C1 to C6 | Robustness runs by setting | `python reproduce.py table C1` (to `C6`) |
| Figure 1 | Recovery against disruption | `python reproduce.py figure 1` |
| Figure 2 | Runtime by size | `python reproduce.py figure 2` |

Figures are written to `rerun_output/`. The paper's own copies are in `docs/paper_v6/figures/`.

Other numbers in the paper:

| Numbers | Command |
|---|---|
| Donor moves and LR check counts (Sections 4.5, 7.3) | `python docs/paper_v6/tools/lr_donor_move_count.py` |
| Share of arrivals outside city land (Section 4.9) | `python docs/paper_v6/tools/arrival_land_share.py` |
| Threshold sensitivity (Section 5.3) | `python docs/paper_v6/tools/threshold_sensitivity.py` |
| Donor-move worked example (Section 4.5) | `python docs/paper_v6/tools/donor_move_example.py` |

## Re-run the experiments

`rerun_experiments.py` runs the same replication functions, settings and seeds as the study, one after another, and
compares each result with the saved one. Output goes to `rerun_output/`.

```
python rerun_experiments.py static                 # final static run (Section 6)
python rerun_experiments.py exact                  # final exact-solver grid (Section 8)
python rerun_experiments.py recovery               # final recovery run (Section 7)
python rerun_experiments.py S10_BASE               # one robustness setting (Sections 5.6 and 7.7)
python rerun_experiments.py robustness             # all 21 settings, many hours
python rerun_experiments.py recovery --seeds 3     # a quick check on the first 3 seeds
python rerun_experiments.py --list                 # setting names
```

Compared are formed games (static and exact), and lost games, restored games and already-assigned players moved
(recovery and robustness). Runtimes depend on the machine and are not compared. Global-CP, Rolling and the exact
solver run under wall-clock limits, so their results can differ on a slower machine. The one Global-CP replication
that timed out in the study (p = 0.20, seed 1668) has no saved row and is skipped.

The study itself used the runners in `evaluation/s9/` and `evaluation/s10/`, which also check file fingerprints and,
for the robustness runs, the commit history of the original working repository. That history and the old result
archives are not published, so use `rerun_experiments.py`. The fingerprint records are in
`evaluation/results_v4/freeze_record.json` and `evaluation/results_v5/s10_freeze_record.json`.

## Tests

```
python -m pytest -q       # about 10 minutes
```

`pytest.ini` leaves out 12 tests that check the study's own file fingerprints, its internal requirement notes or old
result archives, which are not published.

## Seeds

| Seeds | Use |
|---|---|
| 1300 to 1329 | Development: method choices and tuning |
| 1400 to 1499 | Final static and exact runs |
| 1500 to 1699 | Final recovery run |
| 1700 to 1899 | Robustness runs |
| 1900 to 2299 | Extra seeds for five robustness settings |

## Data

All players, games, arrivals and cancellations are **synthetic** and generated from a seed. The geographic inputs in
`evaluation/data/derived/` are public data: the San Francisco city boundary and Census block groups (United States
Census Bureau), and the coastline and 97 soccer pitches (© OpenStreetMap contributors, ODbL 1.0).

`synthetic_data/` holds the instances and event streams of the three final runs as CSV files
(`python evaluation/results_v4/export_synthetic_data.py --out synthetic_data` regenerates them). In the event
streams, arriving players are placed uniformly in the rectangular study area, without the land restriction used for
initial players.

**Medium availability preset.** Each initial player has one window: a day drawn uniformly from the seven, a start
time uniform between 06:00 and 20:00 Pacific, and a length uniform between 120 and 240 minutes.

## Layout

| Path | Contents |
|---|---|
| `engine/` | Model, eligibility, the baselines, B3-repair, SG, local repair, the competitors and the exact CP-SAT benchmark |
| `evaluation/` | Instance generator, simulator, runners, statistics, configurations and all results. In it, `results_v4/` holds the three final runs and `results_v5/` the robustness runs. These are version numbers of the result sets, not of the paper, and files named `paper_v4_*` are table builders that the checks reuse |
| `tests/` | Test suite |
| `synthetic_data/` | Synthetic instances of the final runs |
| `.kiro/specs/` | Rule amendments fixed and fingerprinted before the final runs |
| `docs/paper_v6/` | The paper and the scripts that check it |

## Rights

© 2026 Saul Lopez Guisado. All rights reserved. You may download and run the code to check the results in the paper.
OpenStreetMap data keeps its own licence (ODbL 1.0).
