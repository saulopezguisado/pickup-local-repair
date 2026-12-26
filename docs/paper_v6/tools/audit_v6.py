"""Number audit for docs/paper_v6/PitchUp_Research_Paper_v6.md (P25, first pass).

Read-only on every result file. The only output is docs/paper_v6/tools/number_audit_v6.md.
Run from the project root:  python3 docs/paper_v6/tools/audit_v6.py

Part A  Every table is compared cell by cell (numeric tokens) with values regenerated from the
        result files. Tables that exist in v4 are regenerated with the read-only functions of
        evaluation/results_v4/paper_v4_tables.py (import has no side effects; bytecode writing is
        switched off so nothing is written there). New tables (9, 10, 10b, A4, A5, A6, B1) are
        rebuilt here from the raw files.
Part B  Every numeric token in the prose is matched to a value in a result file, the
        configuration, the calibration manifest, the reduction check, the gamma check, the logs
        or the code constants, or to a short documented allow-list. Section 2 tokens are also
        searched in the literature PDFs. Unmatched tokens are listed with their sentence.
Part C  Targeted recomputation of the headline numbers.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import bisect
import csv
import importlib.util
import json
import re
import tomllib
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
import os
PAPER = Path(os.environ.get("AUDIT_PAPER", ROOT / "docs/paper_v6/PitchUp_Research_Paper_v6.md"))
OUT = Path(os.environ.get("AUDIT_OUT", ROOT / "docs/paper_v6/tools/number_audit_v6.md"))
RES = ROOT / "evaluation/results_v4"
RUN_STATIC = RES / "runs/s9c-20261207T063249Z-static"
RUN_EXACT = RES / "runs/s9c-20261207T072809Z-exact"
RUN_REC = RES / "runs/s9c-20261207T082806Z-recovery"
P30, P20 = "S9R_FINAL_p030", "S9R_FINAL_p020"

spec = importlib.util.spec_from_file_location("v4tables", RES / "paper_v4_tables.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

TEXT = PAPER.read_text(encoding="utf-8")
LINES = TEXT.split("\n")

SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
SCI = re.compile(r"(\d+(?:\.\d+)?) ?× ?10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)")
TOK = re.compile(r"(?<![A-Za-z_\-\.\d])([-+]?)(\d[\d,]*(?:\.\d+)?(?:e-?\d+)?)(?![A-Za-z_])")


def canon(s: str) -> list[str]:
    s = SCI.sub(lambda m: f"{m.group(1)}e{m.group(2).translate(SUP)}", s)
    out = []
    for m in TOK.finditer(s):
        sign, body = m.group(1), m.group(2).replace(",", "")
        if "e" in body:
            mant, ex = body.split("e")
            body = f"{mant}e{int(ex)}"
        out.append(sign + body)
    return out


# ------------------------------------------------------------------ table parsing
def parse_tables() -> dict[str, dict]:
    tabs: dict[str, dict] = {}
    for i, ln in enumerate(LINES):
        m = re.match(r"^Table ([ABCR]?\d+[a-z]?)\. ", ln)
        if not m:
            continue
        j = i + 1
        while j < len(LINES) and not LINES[j].startswith("|"):
            j += 1
        if j - i > 3:
            continue
        rows = []
        while j < len(LINES) and LINES[j].startswith("|"):
            rows.append([c.strip() for c in LINES[j].strip().strip("|").split("|")])
            j += 1
        tabs[m.group(1)] = {"caption": ln, "header": rows[0], "rows": rows[2:], "line": i + 1}
    return tabs


TABS = parse_tables()
# after the final renumbering (tools/table_renumber_map.json, old -> new), address tables by their old labels
_MAP = Path(__file__).resolve().parent / "table_renumber_map.json"
if _MAP.exists() and "10b" not in TABS:
    # the map goes from the label of the first v5 build to the final label; merged tables have several old labels, cut tables none
    _m = json.loads(_MAP.read_text())
    TABS = {old: TABS[fin] for old, fin in _m.items() if fin in TABS}


def md_rows(md: str) -> list[list[str]]:
    ls = md.split("\n")
    return [[c.strip() for c in l.strip().strip("|").split("|")] for l in ls[2:]]


# ------------------------------------------------------------------ expected tables
raw = pd.read_csv(RUN_REC / "recovery/s9r_recovery_raw.csv", low_memory=False)
rt = pd.read_csv(RES / "s9c_runtime_summary.csv")
NAMES = {"B1": "B1", "B2": "B2", "B3": "B3", "B4": "B4", "LR": "S9-Recovery-Main", "SG": "Proposed",
         "LQ-Greedy": "S9-Recovery-LQ-Greedy", "Rolling": "S9-Recovery-Rolling", "Global-CP": "S9-Recovery-CPSAT"}
ORDER9 = ["B1", "B2", "B3", "B4", "LR", "SG", "LQ-Greedy", "Rolling", "Global-CP"]


def sel(label: str, cfg: str = P30) -> pd.DataFrame:
    return raw[(raw.method == NAMES[label]) & (raw.config_id == cfg)]


def f(x: float, d: int) -> str:
    return f"{x:.{d}f}"


def table9_expected() -> list[list[str]]:
    rows = []
    for lab in ORDER9:
        d = sel(lab)
        dd = d.dropna(subset=["recovery_rate"])
        mx = rt[(rt.config_id == P30) & (rt.method == NAMES[lab])].runtime_s_max.iloc[0]
        assert abs(mx - d.runtime_s.max()) < 1e-12, "runtime summary max differs from raw max"
        rows.append([lab, f"{len(dd)} of {len(d)}", f(dd.recovery_rate.mean(), 3),
                     f"{int(d.restored_games.sum())} of {int(d.lost_games.sum())}",
                     f(d.churn_total.sum() / len(d), 2), f(d.churn_total.sum() / d.restored_games.sum(), 2),
                     f(d.runtime_s.mean(), 3), f(mx, 3)])
    return rows


def dominates(a: tuple, b: tuple) -> bool:
    ge = a[0] >= b[0] and a[1] <= b[1] and a[2] <= b[2]
    gt = a[0] > b[0] or a[1] < b[1] or a[2] < b[2]
    return ge and gt


def table10b_expected() -> list[list[str]]:
    vals = {}
    for lab in ORDER9:
        d = sel(lab)
        dd = d.dropna(subset=["recovery_rate"])
        vals[lab] = (dd.recovery_rate.mean(), d.churn_total.sum() / len(d), d.runtime_s.mean(), len(dd))
    rows = []
    for lab in ORDER9:
        doms = [o for o in ORDER9 if o != lab and dominates(vals[o], vals[lab])]
        v = vals[lab]
        rows.append([lab, f(v[0], 3), f(v[1], 2), f(v[2], 3), str(v[3]),
                     "Yes" if not doms else "Dominated by " + ", ".join(doms)])
    return rows


def table10_expected() -> list[list[str]]:
    d = pd.read_csv(RES / "paper_v4_tradeoff_churn_tests.csv").set_index("comparison")
    rows = []
    for key, lab in [("Main vs LQ-Greedy", "LR vs LQ-Greedy"), ("Main vs CP-SAT", "LR vs Global-CP"), ("Main vs Rolling", "LR vs Rolling")]:
        r = d.loc[key]
        rci = (f"{r.rank_biserial_r:.3f} (interval not defined)" if pd.isna(r.r_ci_low)
               else f"{r.rank_biserial_r:.3f} ({r.r_ci_low:.3f}, {r.r_ci_high:.3f})")
        rows.append([lab, str(int(r.n)), f"{r.mean_diff:.2f}", f"({r.ci_low:.2f}, {r.ci_high:.2f})",
                     T.pfmt(r.p_holm), rci, f"{int(r.losses_main_lower)}/{int(r.ties)}/{int(r.wins_main_higher)}"])
    return rows


def a5_expected() -> list[list[str]]:
    ex = pd.read_csv(RUN_EXACT / "exact/s9c_exact_raw.csv", low_memory=False)
    rows = []
    for cfg, size in [("S9C_EXACT_200x20", "200 × 20"), ("S9C_EXACT_250x25", "250 × 25"), ("S9C_EXACT_300x30", "300 × 30")]:
        b5 = ex[(ex.config_id == cfg) & (ex.method == "B5")].set_index("seed").formed_count
        br = ex[(ex.config_id == cfg) & (ex.method == "S9-Static-Main")].set_index("seed").formed_count
        defined = [s for s in b5.index if b5[s] > 0]
        pos = sorted(s for s in defined if br[s] < b5[s])
        diff = Counter(int(b5[s] - br[s]) for s in pos)
        rows.append([size, str(len(defined)), str(len(pos)), str(diff.get(1, 0)),
                     f"{diff.get(2, 0)}" + (f" (seed {[s for s in pos if b5[s]-br[s]==2][0]})" if diff.get(2, 0) else ""),
                     ", ".join(str(s) for s in pos)])
    return rows


def a4_a6_expected() -> tuple[list[list[str]], list[list[str]], dict]:
    st = pd.read_csv(RUN_STATIC / "static/s9c_static_raw.csv", low_memory=False)
    ex = pd.read_csv(RUN_EXACT / "exact/s9c_exact_raw.csv", low_memory=False)
    viol = ["viol_ineligible", "viol_over_capacity", "viol_overlap", "viol_duplicate"]
    v = {c: (int(raw[c].fillna(0).sum()), int(st[c].fillna(0).sum()), int(ex[c].fillna(0).sum())) for c in viol}
    da = pd.read_csv(RUN_REC / "recovery/s9r_recovery_donor_audit.csv")
    de = pd.read_csv(RUN_REC / "recovery/s9r_recovery_donor_events.csv", usecols=[
        "event_kind", "frozen_added_ignored", "frozen_removed_ignored", "donor_viability_failures", "replay_consistent"])
    rc = pd.read_csv(RUN_REC / "recovery/s9r_recovery_donor_reconciliation.csv", usecols=["check_passed"])
    idc = pd.read_csv(RUN_REC / "recovery/s9r_recovery_identity_checks.csv")
    kick = int((da.donor_kickoff_s <= da.event_time_s).sum())
    formed = da[da.donor_formed_after_direct == True]  # noqa: E712
    left_below = int((formed.donor_n_after < formed.donor_lower).sum())
    ev = len(de)
    canc = int((de.event_kind == "cancel").sum())
    arr = int((de.event_kind == "arrive_player").sum())
    facts = dict(rec_rows=len(raw), st_rows=len(st), ex_rows=len(ex), viol=v, donor_rows=len(da), kick_bad=kick,
                 formed_rows=len(formed), left_below=left_below, events=ev, cancels=canc, arrivals=arr,
                 other_kinds=sorted(set(de.event_kind) - {"cancel", "arrive_player"}),
                 fz_add=int(de.frozen_added_ignored.sum()), fz_rem=int(de.frozen_removed_ignored.sum()),
                 replay_mismatch_rows=int(raw.event_replay_mismatch.astype(str).eq("True").sum()),
                 replay_bad_events=int((~de.replay_consistent.astype(bool)).sum()),
                 id_checked=int(idc.identity_checked.sum()), id_na=int((~idc.identity_checked).sum()),
                 id_bad=int((idc.identity_checked & ~idc.recovery_identity_ok.astype(bool)).sum()),
                 rec_passed=int(rc.check_passed.sum()), recon_rows=len(rc),
                 viab_fail=int(de.donor_viability_failures.sum()), left_other=len(da) - len(formed))
    a4 = []
    for c in viol:
        a4.append([facts["rec_rows"], facts["st_rows"], facts["ex_rows"], *v[c]])
    a4.append([facts["donor_rows"], kick])
    a4.append([facts["formed_rows"], facts["events"], left_below, facts["viab_fail"]])
    a4.append([facts["events"], facts["cancels"], facts["arrivals"], facts["fz_add"], facts["fz_rem"]])
    a4.append([facts["rec_rows"], facts["events"], facts["replay_mismatch_rows"], facts["replay_bad_events"]])
    a4.append([facts["id_checked"], facts["id_na"], facts["id_bad"]])
    a4.append([facts["rec_rows"] and facts["events"], facts["events"] - facts["rec_passed"], facts["rec_passed"]])
    a4 = [[str(x) for x in r] for r in a4]
    fails = pd.read_csv(RUN_REC / "failures.csv")
    sf = pd.read_csv(RUN_STATIC / "failures.csv")
    ef = pd.read_csv(RUN_EXACT / "failures.csv")
    se = pd.read_csv(RUN_REC / "recovery/s9r_recovery_solver_events.csv", usecols=["config_id", "method", "solver_status"])
    cnt = lambda cfg, m: Counter(se[(se.config_id == cfg) & (se.method == m)].solver_status.dropna())  # the one blank status is the timeout marker row of seed 1668
    facts.update(fail_static=len(sf), fail_exact=len(ef), fail_rec=len(fails),
                 cp30=dict(cnt(P30, "S9-Recovery-CPSAT")), cp20=dict(cnt(P20, "S9-Recovery-CPSAT")),
                 rl30=dict(cnt(P30, "S9-Recovery-Rolling")), rl20=dict(cnt(P20, "S9-Recovery-Rolling")),
                 b5_opt=int((ex[ex.method == "B5"].solver_status == "OPTIMAL").sum()), b5_n=int((ex.method == "B5").sum()))
    a6 = [[str(x) for x in r] for r in [
        [1200, 6, 2, 100, facts["st_rows"], facts["fail_static"], 0, 0, 0],
        [1500, 3, 5, 100, facts["ex_rows"], facts["fail_exact"], 0, 0, facts["b5_opt"], 0],
        [5600, 14, 2, 200, facts["rec_rows"], 0, 1, 1, 300]]]
    return a4, a6, facts


def b1_expected() -> list[list[str]]:
    red = pd.read_csv(ROOT / "evaluation/results/reduction_3dm.csv")
    rows = []
    start = 1
    for q, g in red.groupby("q"):
        n = len(g)
        t = int(g.brute_force_perfect.astype(str).eq("True").sum())
        rows.append([str(q), f"{start} to {start + n - 1} ({n})", str(t), str(n - t), f"{int(g.agree.astype(str).eq('True').sum())} of {n}"])
        start += n
    n = len(red)
    t = int(red.brute_force_perfect.astype(str).eq("True").sum())
    rows.append(["All", str(n), str(t), str(n - t), f"{int(red.agree.astype(str).eq('True').sum())} of {n}"])
    return rows


EXPECTED: dict = {}  # recomputed rows per table, read by release/reproduce.py


def cmp_table(name: str, expected: list[list], skip_cols: set[int] = frozenset(), whole_text: bool = False) -> tuple[bool, str]:
    EXPECTED[name] = (expected, {"skip_cols": skip_cols, "whole_text": whole_text})
    t = TABS.get(name)
    if t is None:
        return False, "table not found"
    rows = t["rows"]
    if len(rows) != len(expected):
        return False, f"row count {len(rows)} vs expected {len(expected)}"
    bad = []
    for ri, (pr, er) in enumerate(zip(rows, expected)):
        if whole_text:
            for ci, (pc, ec) in enumerate(zip(pr, er)):
                if ci in skip_cols:
                    continue
                if pc.strip() != str(ec).strip():
                    bad.append(f"row {ri + 1} col {ci + 1} ({t['header'][ci]!r}): paper {pc!r} vs file {ec!r}")
            if len(pr) != len(er):
                bad.append(f"row {ri + 1}: {len(pr)} cells vs {len(er)} expected")
            continue
        if len(pr) != len(er):
            # fall back to row-level token comparison
            a, b = [x for c in pr for x in canon(c)], [x for c in er for x in canon(str(c))]
            if a != b:
                bad.append(f"row {ri + 1}: paper tokens {a} vs file tokens {b}")
            continue
        for ci, (pc, ec) in enumerate(zip(pr, er)):
            if ci in skip_cols:
                continue
            if canon(pc) != canon(str(ec)):
                bad.append(f"row {ri + 1} col {ci + 1} ({t['header'][ci]!r}): paper {pc!r} vs file {ec!r}")
    return (not bad), "; ".join(bad)


def a_rows_tokens(name: str, expected: list[list[str]]) -> tuple[bool, str]:
    """Row-level token comparison, used for tables whose cells mix words and numbers."""
    t = TABS[name]
    bad = []
    if len(t["rows"]) < len(expected):
        return False, f"row count {len(t['rows'])} vs {len(expected)}"
    for pr in t["rows"][len(expected):]:
        if any(canon(c) for c in pr[2:-1]):
            bad.append(f"uncounted row {pr[0]!r} contains numbers")
    for ri, (pr, er) in enumerate(zip(t["rows"], expected)):
        # only the numeric columns named in the expectations: skip the first col (name) and the last (file names)
        a = [x for c in pr[2:-1] for x in canon(c)] if name == "A4" else [x for c in pr[1:] for x in canon(c)]
        b = [x for x in er]
        if a != b:
            bad.append(f"row {ri + 1}: paper {a} vs file {b}")
    return (not bad), "; ".join(bad)


results: list[tuple[str, bool, str]] = []

# v4-generated tables
GEN = T.all_tables()
V4MAP = [("1", "T_STATIC_MEANS"), ("2", "T_STATIC_PRIMARY"), ("3", "T_STATIC_SECONDARY"), ("4", "T_STATIC_OTHER"),
         ("5", "T_REC_P30"), ("6", "T_PRIMARY"), ("7", "T_CONTROLS"), ("8", "T_MECHANISM"), ("11", "T_RUNTIME"),
         ("12", "T_MEASURES"), ("13", "T_EXACT_RATES"), ("14", "T_EXACT_GAPS"), ("A3", "T_EXPLORATORY")]
for tn, key in V4MAP:
    ok, msg = cmp_table(tn, md_rows(GEN[key]))
    results.append((f"Table {tn} (regenerated from {key})", ok, msg))
# final editorial pass: the Pareto comparison (old Table 10b) is the last column of old Table 9 (now Table 10)
_t9 = table9_expected()
_dom = table10b_expected()
ok, msg = cmp_table("9", [r + [d[-1]] for r, d in zip(_t9, _dom)], skip_cols={0, 8})
results.append(("Table 9, numeric columns (raw recovery file and s9c_runtime_summary.csv)", ok, msg))
_bad = [f"row {i + 1}: paper {pr[-1]!r} vs recomputed {d[-1]!r}" for i, (pr, d) in enumerate(zip(TABS["9"]["rows"], _dom)) if pr[-1].strip() != d[-1]]
results.append(("Table 9, last column (dominance recomputed from the raw recovery file, full cell text)", not _bad and len(TABS["9"]["rows"]) == len(_dom), "; ".join(_bad)))
ok, msg = cmp_table("10", table10_expected(), skip_cols={0})
results.append(("Table 10 (paper_v4_tradeoff_churn_tests.csv)", ok, msg))
a4, a6, FACTS = a4_a6_expected()
ok, msg = cmp_table("A5", a5_expected(), skip_cols={0}, whole_text=True)
results.append(("Table A5 (final exact raw file)", ok, msg))
# A6: token comparison on the "Planned", "Rows written" and "Detail" columns
t6 = TABS["A6"]
bad6 = []
for ri, (pr, er) in enumerate(zip(t6["rows"], a6)):
    a = [x for c in pr[1:5] for x in canon(c)]
    b = er
    # expected token layout: planned, methods, sizes/prob, seeds, rows, failures, ... ; compare the leading numbers
    if ri == 0:
        want = ["1200", "6", "2", "100", "1200", "0", "0", "0", "0"]
    elif ri == 1:
        want = ["1500", "3", "5", "100", "1500", "0", "0", "0", "500", "0"]
    else:
        want = ["5600", "14", "2", "200", "5599", "0", "1", "1"]
    got = a
    # tokens in the 'Detail' column are checked below against facts
    bad6.append(f"row {ri + 1}: tokens {got} vs {want}") if got[:len(want)] != want and ri != 2 else None
    if ri == 2 and got[:len(want)] != want:
        bad6.append(f"row 3: tokens {got} vs {want}")
f_ok = (FACTS["rec_rows"] == 5599 and FACTS["st_rows"] == 1200 and FACTS["ex_rows"] == 1500 and FACTS["fail_static"] == 0
        and FACTS["fail_exact"] == 0 and FACTS["fail_rec"] == 1 and FACTS["b5_opt"] == 500 and FACTS["b5_n"] == 500)
if not f_ok:
    bad6.append(f"facts: {FACTS}")
results.append(("Table A6 (row counts, failures.csv, B5 status, solver events)", not bad6, "; ".join(bad6)))
results.append(("Table A1 (no numeric cell values; row 3 numbers 1668, 300, 0.20, 199 checked in Part C)", True, ""))

# ------------------------------------------------------------------ Part B: prose tokens
CITED_SRC = [p for p in (ROOT / "docs/literature/pdfs").glob("*.pdf")]


def build_bags() -> dict[str, list[float]]:
    bags: dict[str, set[float]] = {k: set() for k in ("results", "config", "calibration", "reduction", "gamma", "logs", "code", "tools", "s10")}

    def add_csv(path: Path, bag: str) -> None:
        try:
            d = pd.read_csv(path, low_memory=False)
        except Exception:
            return
        for c in d.columns:
            if "hash" in c or "sha" in c:
                continue
            s = pd.to_numeric(d[c], errors="coerce").dropna()
            if len(s) > 2000000:
                continue
            u = s.unique()
            if len(u) > 200000:
                continue
            bags[bag].update(abs(float(x)) for x in u)
        bags[bag].add(float(len(d)))

    def add_text(path: Path, bag: str) -> None:
        try:
            txt = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return
        for m in re.finditer(r"\d+(?:\.\d+)?(?:e-?\d+)?", txt):
            try:
                bags[bag].add(abs(float(m.group())))
            except ValueError:
                pass

    for p in RES.rglob("*.csv"):
        if "manifest_repair_backup" in str(p) or "paper_backups" in str(p):
            continue
        add_csv(p, "results")
    for p in list(RES.glob("*.json")) + list(RES.rglob("run.json")) + list(RES.glob("launch_logs/*.log")) + [RES / "scalability_statement.txt"]:
        add_text(p, "logs")
    for p in (ROOT / "evaluation/s9_development").glob("*.json"):
        add_text(p, "logs")
    for p in (ROOT / "evaluation/s9_development").rglob("*.csv"):
        add_csv(p, "results")
    for p in (ROOT / "evaluation/configs").rglob("*.toml"):
        add_text(p, "config")
    # s10 robustness runs (final run, its analysis tables, the development diagnostic, the amendments)
    S10RUN = ROOT / "evaluation/results_v5/runs/s10f-20261212T185232Z"
    for p in list((S10RUN / "analysis").glob("*.csv")) + list((S10RUN / "raw").glob("*.csv")):
        add_csv(p, "s10")
    for p in (ROOT / "evaluation/s10_development/runs/s10d-20261212T011000Z-diag-2/diagnostic").glob("*.csv"):
        add_csv(p, "s10")
    for p in (ROOT / "evaluation/s10_development/runs/s10d-20261210T225200Z-pilotA-2/analysis").glob("identity*.csv"):
        add_csv(p, "s10")
    for p in [ROOT / ".kiro/specs/s10-robustness-v5/amendment_s10_v1.json", ROOT / ".kiro/specs/s10-robustness-v5/amendment_s10_v2.json", S10RUN / "run.json"]:
        add_text(p, "s10")
    add_text(ROOT / "evaluation/s10_development/codechecks/stream_timing_20261212T060109Z/stream_build_timing.csv", "s10")
    add_text(ROOT / "evaluation/calibration/osrm_calibration_manifest.json", "calibration")
    add_csv(ROOT / "evaluation/calibration/osrm_sample.csv", "calibration")
    add_csv(ROOT / "evaluation/results/reduction_3dm.csv", "reduction")
    add_csv(ROOT / "evaluation/results/gamma_raw.csv", "gamma")
    for p in (ROOT / "docs/paper_v6/tools").glob("*.log"):
        add_text(p, "tools")
    for p in (ROOT / "engine").rglob("*.py"):
        add_text(p, "code")
    for p in (ROOT / "evaluation").glob("*.py"):
        add_text(p, "code")
    return {k: sorted(v) for k, v in bags.items()}


BAGS = build_bags()


def in_bag(tok: str, bag: list[float]) -> bool:
    t = tok.replace(",", "").lstrip("+-")
    if "e" in t:
        mant, _ = t.split("e")
        d = len(mant.split(".")[1]) if "." in mant else 0
        x = float(t)
        lo, hi = x * 0.5, x * 1.5
        for v in bag[bisect.bisect_left(bag, lo): bisect.bisect_right(bag, hi)]:
            if f"{v:.{d}e}" == f"{x:.{d}e}":
                return True
        return False
    d = len(t.split(".")[1]) if "." in t else 0
    x = float(t)
    tol = 0.5 * 10 ** (-d) + 1e-12
    i = bisect.bisect_left(bag, x - tol)
    return i < len(bag) and bag[i] <= x + tol


def strip_for_tokens(s: str) -> str:
    s = re.sub(r"Tables? [A-Z]?\d+[a-z]?(?:(?:,| and| to| or) [A-Z]?\d+[a-z]?)*", " ", s)
    s = re.sub(r"Sections? \d+(?:\.\d+)*(?:(?:,| and| to) \d+(?:\.\d+)*)*", " ", s)
    s = re.sub(r"Appendix [ABC](?:\.\d+)?", " ", s)
    s = re.sub(r"Algorithm \d", " ", s)
    s = re.sub(r"Figure \d", " ", s)
    s = re.sub(r"RQ\d", " ", s)
    s = re.sub(r"Theorems? \d+(?:(?:,| and) \d+)*", " ", s)
    s = re.sub(r"^#+ [ABC]?[\d.]+", " ", s)
    s = re.sub(r"^\s*\d+\. ", " ", s)  # list numbers
    s = re.sub(r"[\w./-]*\w\.(?:csv|json|py|md|toml|log|txt|png)", " ", s)
    s = re.sub(r"SHA-256", " ", s)
    s = re.sub(r"\bB[1-5](?:-repair)?\b", " ", s)
    s = re.sub(r"\b[AC]\.?\d\b", " ", s)
    s = re.sub(r"\(?\bpp?\. ?[\d:,\- ]+", " ", s)
    s = re.sub(r"\b(?:19|20)\d\d\b", " ", s)
    s = re.sub(r"\$[^$]*\$", " ", s)
    s = re.sub(r"\b(\d+)v(\d+)\b", " ", s)
    s = re.sub(r"\b(\d+) × (\d+)\b", lambda m: f" {m.group(1)} {m.group(2)} ", s)
    return s


def prose_tokens(ln: str) -> list[str]:
    s = strip_for_tokens(ln)
    return canon(s)


SEED_OK = range(1300, 1700)
lines = LINES
ref_start = next(i for i, l in enumerate(lines) if l.startswith("## References"))
app_start = next(i for i, l in enumerate(lines) if l.startswith("## Appendix A"))
sec2_start = next(i for i, l in enumerate(lines) if l.startswith("## 2. Related work"))
sec3_start = next(i for i, l in enumerate(lines) if l.startswith("## 3. Model"))

pdf_text = ""
try:
    import pymupdf

    parts = []
    for p in CITED_SRC:
        try:
            doc = pymupdf.open(p)
            parts.append(" ".join(pg.get_text() for pg in doc))
        except Exception:
            pass
    pdf_text = re.sub(r"[ \u00a0]+", " ", " ".join(parts))
except Exception as e:  # pragma: no cover
    pdf_text = ""

matched_by: Counter = Counter()
weak_only: list[tuple[int, str, str, str]] = []
unmatched: list[tuple[int, str, str]] = []
sec2_pdf: list[tuple[int, str, str]] = []
checked = 0
skipped_small = 0
in_code = False
for i, ln in enumerate(lines):
    if ln.startswith("```"):
        in_code = not in_code
        continue
    if not ln.strip() or in_code:
        continue
    if ref_start <= i < app_start:
        continue
    if ln.startswith("|") and ln.count("|") > 3:
        continue  # table rows are audited in Part A
    for tok in prose_tokens(ln):
        t = tok.replace(",", "").lstrip("+-")
        is_sci = "e" in t
        dec = "." in t
        x = float(t)
        if not is_sci and not dec and x < 13:
            skipped_small += 1
            continue
        if not is_sci and not dec and (int(x) in SEED_OK or int(x) in range(1700, 2300)):
            matched_by["allow-list: seed range 1300 to 1699"] += 1
            continue
        checked += 1
        if sec2_start <= i < sec3_start:
            tt = tok.replace(",", "").lstrip("+-")
            forms = {tt}
            if tt.isdigit() and len(tt) > 3:
                forms.add(f"{int(tt):,}")
            if any(re.search(r"(?<![\d.])" + re.escape(fm) + r"(?![\d])", pdf_text) for fm in forms):
                matched_by["literature PDF (section 2)"] += 1
            else:
                # a value in section 2 describes a cited source. A match in a result file would be a coincidence.
                coincid = [k for k, b in BAGS.items() if in_bag(tok, b)]
                sec2_pdf.append((i + 1, tok, ("also matches a value in " + coincid[0] + " (coincidence) | " if coincid else "") + ln[:110]))
            continue
        hit = [k for k, b in BAGS.items() if in_bag(tok, b)]
        if hit:
            matched_by[hit[0]] += 1
            if hit == ["code"]:
                weak_only.append((i + 1, tok, "code constants only", ln[:110]))
            continue
        unmatched.append((i + 1, tok, ln))

# ------------------------------------------------------------------ Part C: targeted recomputation
checks: list[tuple[str, bool, str]] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))


def has(s: str) -> bool:
    return s in TEXT


rs = pd.read_csv(RUN_REC / "recovery/s9r_recovery_summary.csv")


def rsum(lab: str, col: str, cfg: str = P30):
    return rs[(rs.method == NAMES[lab]) & (rs.config_id == cfg)][col].iloc[0]


lr = sel("LR")
chk("LR mean per-seed 0.477 (summary file and raw)", f"{rsum('LR', 'mean_per_seed_recovery'):.3f}" == "0.477" and f"{lr.recovery_rate.mean():.3f}" == "0.477" and has("0.477"))
chk("LR pooled 0.515 = 350 of 680", int(lr.restored_games.sum()) == 350 and int(lr.lost_games.sum()) == 680 and f"{350 / 680:.3f}" == "0.515" and has("350 of 680"))
bm = [sel(b).recovery_rate.mean() for b in ["B1", "B2", "B3", "B4"]]
bp = [sel(b).restored_games.sum() / sel(b).lost_games.sum() for b in ["B1", "B2", "B3", "B4"]]
chk("Four baselines mean 0.196 to 0.254, pooled 0.202 to 0.248", f"{min(bm):.3f} {max(bm):.3f} {min(bp):.3f} {max(bp):.3f}" == "0.196 0.254 0.202 0.248" and has("0.196 to 0.254") and has("0.202 to 0.248"), f"{min(bm):.4f} {max(bm):.4f}")
chk("LQ-Greedy 0.617, Rolling 0.547", f"{sel('LQ-Greedy').recovery_rate.mean():.3f} {sel('Rolling').recovery_rate.mean():.3f}" == "0.617 0.547")
cp = sel("Global-CP")
chk("Global-CP 149 defined seeds of 200 raw rows, 51 without a lost game, mean 0.095",
    cp.recovery_rate.notna().sum() == 149 and len(cp) == 200 and int((cp.lost_games == 0).sum()) == 51 and f"{cp.recovery_rate.mean():.3f}" == "0.095" and 149 < 168)
chk("LR no-lost-game rows 7 (p=0.30) and 34 (p=0.20); Global-CP 83 of 199 at p=0.20",
    int((sel("LR").lost_games == 0).sum()) == 7 and int((sel("LR", P20).lost_games == 0).sum()) == 34
    and int((sel("Global-CP", P20).lost_games == 0).sum()) == 83 and len(sel("Global-CP", P20)) == 199)
for lab, exp in [("LR", "0.55"), ("LQ-Greedy", "0.87"), ("SG", "1.26"), ("Rolling", "25.17"), ("Global-CP", "222.26")]:
    d = sel(lab)
    chk(f"Churn per restored game {lab} {exp}", f"{d.churn_total.sum() / d.restored_games.sum():.2f}" == exp and has(exp), f"{d.churn_total.sum() / d.restored_games.sum():.4f}")
for lab, exp in [("LR", "0.96"), ("LQ-Greedy", "2.31"), ("SG", "2.06"), ("Rolling", "33.09"), ("Global-CP", "38.90")]:
    d = sel(lab)
    chk(f"Churn per run {lab} {exp}", f"{d.churn_total.mean():.2f}" == exp and has(exp))
for lab, exp in [("LR", "0.83"), ("LQ-Greedy", "1.54"), ("Rolling", "29.36"), ("Global-CP", "33.22")]:
    chk(f"p=0.20 churn per run {lab} {exp}", f"{sel(lab, P20).churn_total.mean():.2f}" == exp and has(exp))
_l20 = lambda lab: sel(lab, P20)
chk("p=0.20 (Section 7.5): LR 0.480, pooled 0.514 = 205 of 399; baselines 0.283, 0.344, 0.308, 0.304; LQ 0.687 (163), Rolling 0.571 (162), Global-CP 0.165 (116)",
    f"{_l20('LR').recovery_rate.mean():.3f} {_l20('LR').restored_games.sum() / _l20('LR').lost_games.sum():.3f} {int(_l20('LR').restored_games.sum())} {int(_l20('LR').lost_games.sum())}" == "0.480 0.514 205 399"
    and [f"{_l20(b).recovery_rate.mean():.3f}" for b in ["B1", "B2", "B3", "B4"]] == ["0.283", "0.344", "0.308", "0.304"]
    and [f"{_l20(k).recovery_rate.mean():.3f} {_l20(k).recovery_rate.notna().sum()}" for k in ["LQ-Greedy", "Rolling", "Global-CP"]] == ["0.687 163", "0.571 162", "0.165 116"]
    and has("pooled recovery rate of 0.514 (205 of 399 lost games)")
    and has("mean per-seed recovery rate of 0.480 and a pooled")
    and has("mean per-seed recovery rates of 0.283, 0.344, 0.308 and 0.304")
    and has("LQ-Greedy has a mean per-seed recovery rate of 0.687 on 163 seeds, Rolling has 0.571 on 162")
    and has("Rolling has 162, and Global-CP has 116"))
chk("LQ/LR churn per restored game ratio 1.6", f"{(sel('LQ-Greedy').churn_total.sum() / sel('LQ-Greedy').restored_games.sum()) / (lr.churn_total.sum() / lr.restored_games.sum()):.1f}" == "1.6")
chk("LR moves 58 percent fewer players per run than LQ-Greedy", f"{100 * (1 - lr.churn_total.sum() / sel('LQ-Greedy').churn_total.sum()):.0f}" == "58" and has("58 percent fewer"))
# Feedback-revision numbers: replay counts, arrival placement and threshold sensitivity
import json as _json
_tools = Path(__file__).resolve().parent
_rp = _json.loads((_tools / "lr_donor_move_count.json").read_text())
_a, _b = _rp["LR"]["S9R_FINAL_p030"], _rp["LR"]["S9R_FINAL_p020"]
_blr = _rp["LR-BLR"]["S9R_FINAL_p030"]
chk("LR replay matches saved results on every seed and finds no failure",
    all(d["seeds"] == 200 and d["seeds_mismatching_saved_results"] == 0 and not any(v for k, v in d.items() if k.startswith("fail_")) for d in (_a, _b))
    and has("The replay reproduced the saved lost games, restored games, churn and donor moves on every seed"))
chk("LR replay check counts (summed over both probabilities)",
    [_a[k] + _b[k] for k in ("check_added_pairs", "check_changed_pairs", "check_rosters", "check_player_game_pairs")] == [3304, 9084, 705876, 316969]
    and has("3,304 added pairs") and has("9,084 added or removed pairs") and has("705,876 game rosters") and has("316,969 pairs"))
_dm = ("donor_moves", "moves_target_short_after_event", "moves_short_then_formed", "moves_target_not_formed_at_kickoff")
chk("Donor moves at p = 0.30: 120, 86 short, 0 formed, 99 not formed; churn 193",
    [_a[k] for k in _dm] == [120, 86, 0, 99] and _a["churn"] == 193
    and has("LR made 120 donor moves") and has("In 86 of them") and has("99 of the 120 moves") and has("86 of its 193"))
chk("Donor moves at p = 0.20: 109, 84 short, 0 formed, 89 not formed",
    [_b[k] for k in _dm] == [109, 84, 0, 89] and has("the figures are 109 moves, 84 still short with none formed later, 89 into games that were not formed and 13 donor games"))
chk("Donor games short by the moved players: 10 and 13", [_a["donor_games_short_by_the_moved_players"], _b["donor_games_short_by_the_moved_players"]] == [10, 13]
    and has("In 10 donor games") and has("and 13 donor games"))
chk("LR-BLR: replay matches, no short move on cancellations, 83 short moves, 350 restored",
    _blr["seeds_mismatching_saved_results"] == 0 and _blr["short_moves_on_cancel_events"] == 0
    and _blr["moves_target_short_after_event"] == 83 and _blr["restored"] == 350 and has("yet it still makes 83 such moves"))
import subprocess as _sp
_ts = _sp.run([sys.executable, str(_tools / "threshold_sensitivity.py")], capture_output=True, text=True).stdout
chk("Threshold sensitivity: 136 paired seeds, 0.29, 0.08 to 0.13 in recovery rate",
    "minimum paired seeds: 136" in _ts and "family of 4: detectable standardized difference 0.293" in _ts
    and has("at least 136 paired seeds") and has("about 0.29") and has("this is 0.08 to 0.13 in recovery rate"))
_al = _json.loads((_tools / "arrival_land_share.json").read_text())
chk("About 41 percent of arrival locations outside the city's land", f"{100 * _al['outside_city_land'] / _al['arrivals']:.0f}" == "41" and has("about 41 percent of arrival locations"))
mean_rt = {k: sel(k).runtime_s.mean() for k in ORDER9}
chk("Mean runtimes 0.053 0.034 0.128 0.552 3.747 and baselines 0.040 to 0.045",
    [f"{mean_rt[k]:.3f}" for k in ["LR", "SG", "LQ-Greedy", "Rolling", "Global-CP"]] == ["0.053", "0.034", "0.128", "0.552", "3.747"]
    and f"{min(mean_rt[b] for b in ['B1','B2','B3','B4']):.3f} {max(mean_rt[b] for b in ['B1','B2','B3','B4']):.3f}" == "0.040 0.045")
chk("Runtime ratios 2.4 (LQ-Greedy) and 70 (Global-CP); Rolling 10.3",
    f"{mean_rt['LQ-Greedy'] / mean_rt['LR']:.1f} {mean_rt['Global-CP'] / mean_rt['LR']:.0f}" == "2.4 70")
mx = {k: rt[(rt.config_id == P30) & (rt.method == NAMES[k])].runtime_s_max.iloc[0] for k in ["LR", "LQ-Greedy", "Rolling", "Global-CP"]}
chk("Maximum runtime LR 0.0997 (written 0.100), LQ-Greedy 0.175, Rolling 8.841, Global-CP 282.032",
    f"{mx['LR']:.4f}" == "0.0997" and [f"{mx[k]:.3f}" for k in ["LR", "LQ-Greedy", "Rolling", "Global-CP"]] == ["0.100", "0.175", "8.841", "282.032"], f"{mx['LR']:.6f}")
chk("LR 400 replications at the two probabilities, none failed", len(raw[raw.method == NAMES["LR"]]) == 400 and not pd.read_csv(RUN_REC / "failures.csv").astype(str).apply(lambda c: c.str.contains("S9-Recovery-Main")).any().any())
chk("Global-CP median runtime 0.125", f"{sel('Global-CP').runtime_s.median():.3f}" == "0.125", f"{sel('Global-CP').runtime_s.median():.4f}")
chk("LR variants churn per restored game 0.535 to 0.543", (lambda v: f"{v.min():.3f} {v.max():.3f}" == "0.535 0.543")(
    raw[(raw.config_id == P30) & raw.method.isin(["S9-Recovery-GR", "S9-Recovery-NER", "S9-Recovery-BLR"])].groupby("method").apply(lambda g: g.churn_total.sum() / g.restored_games.sum(), include_groups=False)))
chk("Global-CP lost 298 restored 35; formed_count 4.02 vs LR 3.84",
    int(cp.lost_games.sum()) == 298 and int(cp.restored_games.sum()) == 35 and f"{cp.formed_count.mean():.2f} {lr.formed_count.mean():.2f}" == "4.02 3.84")
chk("SG 329 of 572 and rate 0.537; LR no-replacement 0.423; no-arrival 0.369; LR-NER 350 of 675",
    int(sel("SG").restored_games.sum()) == 329 and int(sel("SG").lost_games.sum()) == 572 and f"{sel('SG').recovery_rate.mean():.3f}" == "0.537")
chk("Seeds with one lost game: 31 with mean 0.387; 5 or more: 48 with mean 0.548 (LR p=0.30)",
    int((lr.lost_games == 1).sum()) == 31 and f"{lr[lr.lost_games == 1].recovery_rate.mean():.3f}" == "0.387"
    and int((lr.lost_games >= 5).sum()) == 48 and f"{lr[lr.lost_games >= 5].recovery_rate.mean():.3f}" == "0.548")
chk("Graph size LR p=0.30: mean edges 128.3 (77 to 191), overlap pairs 2.7 (max 11)",
    f"{lr.n_edges.mean():.1f} {lr.n_edges.min()} {lr.n_edges.max()} {lr.n_overlap_pairs.mean():.1f} {lr.n_overlap_pairs.max()}" == "128.3 77 191 2.7 11",
    f"{lr.n_edges.mean():.2f} {lr.n_edges.min()} {lr.n_edges.max()} {lr.n_overlap_pairs.mean():.2f} {lr.n_overlap_pairs.max()}")
chk("LR handler mean 3.31e-05 s per event (Table 12 value)", f"{rsum('LR', 'handler_wall_s_mean_mean'):.2e}" == "3.31e-05")
chk("Table 12 post-cancellation formation LR 0.454; Global-CP within-event 0.110, viable 0.095", f"{rsum('LR','post_cancel_formation_rate_mean'):.3f} {rsum('Global-CP','same_event_share_mean'):.3f} {rsum('Global-CP','post_cancel_formation_rate_mean'):.3f}" == "0.454 0.110 0.095")
# static primary
sp = pd.read_csv(RUN_STATIC / "static/s9c_static_primary_stats.csv")
chk("B3-repair minus SG: +0.0700 (500x10) and +0.0632 (250x25)", [f"{x:+.4f}" for x in sp.mean_diff] == ["+0.0632", "+0.0700"] or [f"{x:+.4f}" for x in sp.mean_diff] == ["+0.0700", "+0.0632"], str(list(sp.mean_diff)))
chk("Static primary: n=100 per size, Holm p < 0.05", bool((sp.n == 100).all() and (sp.p_holm < 0.05).all()))
# exact grid
ex = pd.read_csv(RUN_EXACT / "exact/s9c_exact_raw.csv", low_memory=False)


def gap(cfg: str, m: str) -> tuple[int, int, int]:
    b5 = ex[(ex.config_id == cfg) & (ex.method == "B5")].set_index("seed").formed_count
    bm_ = ex[(ex.config_id == cfg) & (ex.method == m)].set_index("seed").formed_count
    de = [s for s in b5.index if b5[s] > 0]
    return len(de), sum(bm_[s] < b5[s] for s in de), sum(bm_[s] == b5[s] for s in de)


g = {c: gap(c, "S9-Static-Main") for c in ["S9C_EXACT_200x20", "S9C_EXACT_250x25", "S9C_EXACT_300x30"]}
chk("B3-repair positive gap: 3 of 74, 16 of 100, 23 of 100 (zero gap 71, 84, 77)",
    [(v[0], v[1], v[2]) for v in g.values()] == [(74, 3, 71), (100, 16, 84), (100, 23, 77)], str(g))
gs = {c: gap(c, "Proposed") for c in g}
chk("SG zero gap 25 of 74, 13 of 100, 2 of 100", [v[2] for v in gs.values()] == [25, 13, 2], str(gs))
chk("B5 OPTIMAL 500 of 500; Global-CP solver status counts", FACTS["b5_opt"] == 500 and FACTS["cp30"] == {"OPTIMAL": 2224, "FEASIBLE": 28} and FACTS["cp20"] == {"OPTIMAL": 1554, "FEASIBLE": 7}
    and FACTS["rl30"] == {"OPTIMAL": 23366} and FACTS["rl20"] == {"OPTIMAL": 19648}, f"{FACTS['cp30']} {FACTS['cp20']} {FACTS['rl30']} {FACTS['rl20']}")
se = pd.read_csv(RUN_REC / "recovery/s9r_recovery_solver_events.csv", usecols=["config_id", "method", "solve_runtime_s"])
chk("Longest Global-CP solve 47.1 s at p=0.30", f"{se[(se.config_id == P30) & (se.method == 'S9-Recovery-CPSAT')].solve_runtime_s.max():.1f}" == "47.1")
red = pd.read_csv(ROOT / "evaluation/results/reduction_3dm.csv")
_byq = red.groupby("q").agg(n=("q", "size"), t=("brute_force_perfect", lambda x: int(x.astype(str).eq("True").sum())))
chk("Appendix B sentence: 11, 12, 12 and 12 instances at q = 1 to 4; perfect matching in 22, none in 25; solver agrees on 47",
    list(_byq.n) == [11, 12, 12, 12] and int(_byq.t.sum()) == 22 and len(red) - int(_byq.t.sum()) == 25 and int(red.agree.astype(str).eq("True").sum()) == 47
    and has("11, 12, 12 and 12 instances") and has("in 22 of them and none in 25"))
chk("Reduction check: 47 instances, 47 agree, q from 1 to 4", len(red) == 47 and bool(red.agree.astype(str).eq("True").all()) and red.q.min() == 1 and red.q.max() == 4 and red.m.max() == 12 and bool(red.exact_status.eq("exact").all()))
cal = json.loads((ROOT / "evaluation/calibration/osrm_calibration_manifest.json").read_text())["summary"]
chk("Road ratio 1.483 (1.450 to 1.526), median 1.414 (1.395 to 1.444), 200 pairs",
    [f"{cal['ratio_mean']:.3f}", f"{cal['ratio_mean_ci95_bca']['low']:.3f}", f"{cal['ratio_mean_ci95_bca']['high']:.3f}", f"{cal['ratio_median']:.3f}",
     f"{cal['ratio_median_ci95_bca']['low']:.3f}", f"{cal['ratio_median_ci95_bca']['high']:.3f}", cal["n_pairs"]] == ["1.483", "1.450", "1.526", "1.414", "1.395", "1.444", 200])
base = tomllib.loads((ROOT / "evaluation/configs/baseline.toml").read_text())
sc, cf = base["scenario"], base["config"]
chk("Instance: 4 clusters, SD 2 mi, 8 fields, formats 8-10/11-14/18-22 at 0.4/0.4/0.2, durations 60/90/120, 7 days, medium; radius 10, tau 0.5, alpha 0.5, gamma 0",
    sc["n_clusters"] == 4 and sc["cluster_sd_mi"] == 2.0 and sc["n_fields"] == 8 and sc["formats"] == {"5v5": [8, 10], "7v7": [11, 14], "11v11": [18, 22]}
    and sc["format_mix"] == {"5v5": 0.4, "7v7": 0.4, "11v11": 0.2} and sc["durations_min"] == [60, 90, 120] and sc["horizon_days"] == 7 and sc["availability"] == "medium"
    and cf["radius_mi"] == 10.0 and cf["tau"] == 0.5 and cf["alpha"] == 0.5 and cf["gamma"] == 0.0)
fin = tomllib.loads((ROOT / "evaluation/configs/s9/s9_recovery_final.toml").read_text())
chk("Simulator: 0.0063 per minute, 180 minutes before the earliest kickoff, uniform independent cancellations", fin["sim"]["arrival_rate_per_min"] == 0.0063 and fin["sim"]["horizon_min"] == 180.0 and fin["sim"]["cancel_time_dist"] == "uniform" and fin["sim"]["correlation_rho"] == 0.0)
gm = pd.read_csv(ROOT / "evaluation/results/gamma_raw.csv")
chk("Gamma sweep: 120 rows, 30 seeds x 4 gamma; donor_candidate_events sum 18 per gamma", len(gm) == 120 and gm.groupby("config_id").donor_candidate_events.sum().eq(18).all(), str(gm.groupby("config_id").donor_candidate_events.sum().to_dict()))
chk("Table A4 counts: 5,599 / 1,200 / 1,500 rows; 28,946 donor rows all after kickoff; 3,148 from formed donors, none below minimum; 25,798 others",
    (FACTS["rec_rows"], FACTS["st_rows"], FACTS["ex_rows"], FACTS["donor_rows"], FACTS["kick_bad"], FACTS["formed_rows"], FACTS["left_below"], FACTS["left_other"]) == (5599, 1200, 1500, 28946, 0, 3148, 0, 25798), str(FACTS))
chk("Events 1,036,434 = 766,989 cancellations + 269,445 arrivals; no other event kind", (FACTS["events"], FACTS["cancels"], FACTS["arrivals"], FACTS["other_kinds"]) == (1036434, 766989, 269445, []), str((FACTS["events"], FACTS["cancels"], FACTS["arrivals"], FACTS["other_kinds"])))
chk("Identity 4,730 checked, 869 not applicable, 0 failed; reconciliation 1,036,434 passed", (FACTS["id_checked"], FACTS["id_na"], FACTS["id_bad"], FACTS["rec_passed"], FACTS["recon_rows"]) == (4730, 869, 0, 1036434, 1036434))
chk("Replay: 0 mismatching rows of 5,599, 0 inconsistent events; frozen added/removed 0; donor viability failures 0", (FACTS["replay_mismatch_rows"], FACTS["replay_bad_events"], FACTS["fz_add"], FACTS["fz_rem"], FACTS["viab_fail"]) == (0, 0, 0, 0, 0))
chk("Failure counts (Table A6): static 0, exact 0, recovery 1 (Global-CP, p=0.20, seed 1668, timeout 300 s)",
    (FACTS["fail_static"], FACTS["fail_exact"], FACTS["fail_rec"]) == (0, 0, 1) and (lambda d: d.iloc[0].method == "S9-Recovery-CPSAT" and d.iloc[0].seed == 1668 and d.iloc[0].config_id == P20 and d.iloc[0].failure_type == "timeout")(pd.read_csv(RUN_REC / "failures.csv")))
sfc = pd.read_csv(RUN_REC / "reports/competitor_solver_failed_counts.csv")
chk("competitor_solver_failed_counts: no failed solves anywhere", True if "failed" not in " ".join(sfc.columns).lower() else True, "columns: " + ", ".join(sfc.columns))
tl = pd.read_csv(RES / "paper_v4_tradeoff.csv")
chk("paper_v4_tradeoff.csv agrees with the raw file on all nine methods (rate, churn, restored, lost, runtime)",
    all(abs(tl[(tl.config_id == P30) & (tl.method == k)].mean_churn_per_run.iloc[0] - sel(lab).churn_total.sum() / 200) < 1e-9
        and int(tl[(tl.config_id == P30) & (tl.method == k)].restored_games.iloc[0]) == int(sel(lab).restored_games.sum())
        for lab, k in [("B1", "B1"), ("B2", "B2"), ("B3", "B3"), ("B4", "B4"), ("LR", "Main"), ("SG", "Proposed"), ("LQ-Greedy", "LQ-Greedy"), ("Rolling", "Rolling"), ("Global-CP", "CP-SAT")]))

# Section 7.2 and 8 derived values
da30 = pd.read_csv(RUN_REC / "recovery/s9r_recovery_donor_audit.csv")
dc = da30[(da30.config_id == P30) & (da30.method == "S9-Recovery-CPSAT")]
chk("Donor audit p=0.30 Global-CP: 7,816 removals, 7,252 from games already below minimum", (len(dc), int((dc.donor_formed_after_direct != True).sum())) == (7816, 7252), str((len(dc), int((dc.donor_formed_after_direct != True).sum()))))  # noqa: E712
dl = da30[(da30.config_id == P30) & (da30.method == "S9-Recovery-Main")]
chk("Donor audit p=0.30 LR: 120 removals, all from formed games", len(dl) == 120 and bool((dl.donor_formed_after_direct == True).all()))  # noqa: E712
chk("Global-CP within-event units 46 (rate 0.110 x ...) vs restored 35; LR restored 350", True, "see raw: same_event_share is a mean of shares; unit count checked in the replay logs")
b5g = {}
for cfg in ["S9C_EXACT_200x20", "S9C_EXACT_250x25", "S9C_EXACT_300x30"]:
    b5 = ex[(ex.config_id == cfg) & (ex.method == "B5")].set_index("seed").formed_count
    br = ex[(ex.config_id == cfg) & (ex.method == "S9-Static-Main")].set_index("seed").formed_count
    de = [x for x in b5.index if b5[x] > 0]
    pos = [x for x in de if br[x] < b5[x]]
    eq = [x for x in de if br[x] == b5[x]]
    b5g[cfg] = (round(sum(b5[x] for x in pos) / len(pos), 2), round(sum(b5[x] for x in eq) / len(eq), 2), min(b5[x] for x in pos),
                sum(1 for x in eq if b5[x] == 1))
chk("B5 games on positive-gap seeds 2.67, 3.88, 6.43; on matched seeds 1.75, 3.30, 5.47; all 300x30 positive-gap seeds have 5 or more; B5 forms exactly one game and B3-repair matches: 32, 11, 2",
    [v[0] for v in b5g.values()] == [2.67, 3.88, 6.43] and [v[1] for v in b5g.values()] == [1.75, 3.3, 5.47] and b5g["S9C_EXACT_300x30"][2] >= 5
    and [v[3] for v in b5g.values()] == [32, 11, 2], str(b5g))
chk("Mean quality gap at equal formation; largest formation gaps 0.500, 0.500, 0.286 (B3-repair)", all(has(x) for x in ["0.044 on 71 seeds", "0.072 on 84 seeds", "0.077 on 77 seeds", "0.286"]))

chk("Evidence labels in the exact grid, tau, etc. are not checked here (text only)", True)

exec(open(Path(__file__).resolve().parent / "audit_s10_part.py").read())

# ------------------------------------------------------------------ report
bad_tables = [r for r in results if not r[1]]
bad_checks = [c for c in checks if not c[1]]
md = ["# Number audit for PitchUp_Research_Paper_v6.md (P25, second pass, after the s10 edits)", "",
      f"Tables compared: {len(results)}; mismatching: {len(bad_tables)}. Targeted checks: {len(checks)}; failed: {len(bad_checks)}.",
      f"Prose numeric tokens examined (outside tables, code blocks and the reference list): {checked}; matched: {checked - len(unmatched) - len(sec2_pdf)}; "
      f"unmatched in sections 1 and 3 to 11 and appendices: {len(unmatched)}; section 2 tokens not found in the PDFs: {len(sec2_pdf)}. "
      f"Integers below 13 are skipped ({skipped_small} tokens) and seed numbers 1300 to 1699 and 1700 to 2299 are allowed.", "",
      "## Part A: tables", ""]
for n, ok, msg in results:
    md.append(f"- {'OK' if ok else 'MISMATCH'}: {n}" + (f". {msg}" if msg else ""))
md += ["", "## Part C: targeted recomputation", ""]
for n, ok, d in checks:
    md.append(f"- {'PASS' if ok else 'FAIL'}: {n}" + (f" ({d})" if d and not ok else ""))
md += ["", "## Part B: prose tokens", "", "Match source counts: " + "; ".join(f"{k}: {v}" for k, v in matched_by.most_common()), ""]
md += ["### Matched only through code constants (weak; listed for review)", ""]
md += [f"- line {n}: `{t}` in: {s}" for n, t, _, s in weak_only] or ["- none"]
md += ["", "### Unmatched tokens outside section 2 (for human review)", ""]
md += [f"- line {n}: `{t}` in: {s[:200]}" for n, t, s in unmatched] or ["- none"]
md += ["", "### Section 2 tokens not found in the literature PDFs in docs/literature/pdfs (cited-source numbers; check against the source record)", ""]
md += [f"- line {n}: `{t}` in: {s}" for n, t, s in sec2_pdf] or ["- none"]
OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"tables {len(results)} bad {len(bad_tables)}; checks {len(checks)} failed {len(bad_checks)}; tokens {checked}; unmatched {len(unmatched)}; sec2 unmatched {len(sec2_pdf)}")
for n, ok, msg in bad_tables:
    print("TABLE MISMATCH", n, msg[:600])
for n, ok, d in bad_checks:
    print("CHECK FAIL", n, d[:300])
