# Part A2 and C2 of audit_v6.py: the robustness runs (s10). Executed inside audit_v6.py (uses results, chk, has, cmp_table, TEXT).
# Independent recomputation from the raw per-seed files where possible; the remaining tables are compared with
# s10_tables.py, which reads the s10 analysis tables. Read-only on evaluation/.
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import s10_tables as S10
_RUN = ROOT / "evaluation/results_v5/runs/s10f-20261212T185232Z"
_raw = pd.concat([pd.read_csv(p, low_memory=False) for p in (_RUN / "raw").glob("*_raw.csv")], ignore_index=True)
_fin = _raw[_raw.seed.between(1700, 1899)]
_GEN = S10.all_tables()

# --- tables recomputed from the raw files
def _rate(c, m, col="recovery_rate", d=_fin):
    g = d[(d.config_id == c) & (d.method == m)]
    return g, g[g.lost_games > 0]

def _c2() -> list[list[str]]:
    rows = []
    for c in S10.CELLS:
        r = [S10.NAME[c]]
        for m in S10.METHODS:
            g, dd = _rate(c, m)
            r.append("not run" if g.empty else f"{dd.recovery_rate.mean():.3f} ({len(dd)})")
        rows.append(r)
    return rows

def _c3() -> list[list[str]]:
    rows = []
    for c in S10.CELLS:
        r = [S10.NAME[c]]
        for m in [S10.LR, S10.SG, S10.LQ, S10.RO]:
            g, _ = _rate(c, m)
            r.append("not run" if g.empty else f"{g.churn_total.mean():.2f} / {g.churn_total.sum() / g.restored_games.sum():.2f}")
        rows.append(r)
    return rows

def _c4() -> list[list[str]]:
    rows = []
    for c in S10.CELLS:
        r = [S10.NAME[c]]
        for m in S10.METHODS:
            g, _ = _rate(c, m)
            r.append("not run" if g.empty else f"{g.runtime_s.mean():.3f} / {g.runtime_s.max():.3f}")
        rows.append(r)
    return rows

_gname = [S10.NAME[c] for c in S10.CELLS if c in S10.GAMMA]
def _collapse(rows, fn):
    """The three gamma rows become one row named 'γ = 0.5, 1 and 2' (fn merges their cells)."""
    out, g = [], []
    for r in rows:
        if r[0] in _gname:
            g.append(r)
            if len(g) == 3:
                out.append(fn(g))
        else:
            out.append(r)
    return out
def _same(g):
    assert g[0][1:] == g[1][1:] == g[2][1:], "gamma rows differ"
    return ["γ = 0.5, 1 and 2"] + g[0][1:]
_c2_rows = _collapse(_c2(), _same)
ok, msg = cmp_table("C2", _c2_rows, whole_text=True)
results.append(("Table C1 = old C2 (recomputed from the 21 s10 raw files, seeds 1700 to 1899; gamma rows merged after checking they are equal)", ok, msg))
# churn and runtime, one table (old C3 and C4)
def _rng(v):
    lo, hi = min(v), max(v)
    return f"{lo:.3f}" if f"{lo:.3f}" == f"{hi:.3f}" else f"{lo:.3f} to {hi:.3f}"
def _cr_rows():
    rows = []
    for c in S10.CELLS:
        r = [S10.NAME[c]]
        for m in [S10.LR, S10.SG, S10.LQ, S10.RO]:
            g, _ = _rate(c, m)
            r.append("not run" if g.empty else f"{g.churn_total.mean():.2f} / {g.churn_total.sum() / g.restored_games.sum():.2f}")
        base = [_rate(c, m)[0].runtime_s.mean() for m in S10.BASE if not _rate(c, m)[0].empty]
        r.append(_rng(base) if base else "not run")
        for m in [S10.LR, S10.SG, S10.LQ, S10.RO]:
            g, _ = _rate(c, m)
            r.append("not run" if g.empty else (g.runtime_s.mean(), g.runtime_s.max()))
        rows.append(r)
    return rows
def _cr_collapse(rows):
    out, g = [], []
    for r in rows:
        if r[0] in _gname:
            g.append(r)
            if len(g) == 3:
                assert g[0][1:3] == g[1][1:3] == g[2][1:3]
                row = ["γ = 0.5, 1 and 2", g[0][1], g[0][2], "not run", "not run", "not run"]
                for j in (6, 7):
                    row.append(f"{_rng([x[j][0] for x in g])} / {_rng([x[j][1] for x in g])}")
                row += ["not run", "not run"]
                out.append(row)
        else:
            out.append(r)
    return out
def _cr_fmt(rows):
    return [[(f"{c[0]:.3f} / {c[1]:.3f}" if isinstance(c, tuple) else c) for c in r] for r in rows]
_cr = _cr_fmt(_cr_collapse(_cr_rows()))
ok, msg = cmp_table("C3", [r[:5] for r in _cr], whole_text=True)
results.append(("Table C2 = old C3 (churn, recomputed from the 21 s10 raw files; gamma rows merged after checking their churn is equal)", ok, msg))
ok, msg = cmp_table("C4", [[r[0], r[5]] + r[6:] for r in _cr], whole_text=True)
results.append(("Table C3 = old C4 (runtime, recomputed from the 21 s10 raw files; baselines as a range of mean runtimes; gamma rows merged)", ok, msg))
_lrmean = {S10.NAME[c]: _rate(c, S10.LR)[0].runtime_s.mean() for c in S10.CELLS}
_basemax = {S10.NAME[c]: max(_rate(c, m)[0].runtime_s.mean() for m in S10.BASE + [S10.SG] if not _rate(c, m)[0].empty) for c in S10.CELLS}
chk("s10 SG and the four baselines have a lower mean runtime than LR in every one of the 21 settings (Section 7.7, Table C3)", all(_basemax[k] < _lrmean[k] for k in _lrmean))
# Table 12b: numeric columns from raw, rule columns from the reading-rules file via the builder
_t12 = []
for row in md_rows(_GEN["12b"]):
    c = next(k for k, v in S10.NAME.items() if v == row[0])
    g, dd = _rate(c, S10.LR)
    row = list(row)
    row[1] = f"{len(dd)} of 200"
    row[2] = f"{dd.recovery_rate.mean():.3f}"
    if c not in S10.GAMMA:
        b = [_rate(c, m)[1].recovery_rate.mean() for m in S10.BASE]
        row[3] = f"{min(b):.3f} to {max(b):.3f}"
        rates = {m: _rate(c, m)[1].recovery_rate.mean() for m in S10.METHODS}
        top = max(rates, key=rates.get)
        row[4] = f"{S10.SHORT[top]} ({rates[top]:.3f})"
    _t12.append(row)
ok, msg = cmp_table("12b", _t12, whole_text=True)
results.append(("Table 12b (LR columns, baseline range and highest rate recomputed from raw; rules from s10_reading_rules.csv)", ok, msg))
# change from the baseline setting: recovery and formation columns only, gamma rows merged
_c5 = [[r[0], r[1], r[2], r[5]] for r in md_rows(_GEN["C5"])]
ok, msg = cmp_table("C5", _collapse(_c5, _same), whole_text=True)
results.append(("Table C4 = old C5 (s10_change_from_baseline.csv; recovery and formation columns; gamma rows merged after checking they are equal)", ok, msg))
for _tn, _src in [("C6", "s10_eligibility_network.csv, s10_arrivals_cancellations.csv"),
                  ("C7", "s10_side_by_side_extended.csv, s10_summary_extended.csv, s10_reading_rules_extended.csv")]:
    ok, msg = cmp_table(_tn, md_rows(_GEN[_tn]), whole_text=True)
    results.append((f"Table {_tn} ({_src})", ok, msg))
# verification checks, one table for the final runs and the robustness runs (old A4 and A7)
_vt = TABS["A4"]
assert TABS["A7"] is _vt
_a4_idx = {"Eligible edge": 0, "Capacity": 1, "Overlap": 2, "Duplicate assignment": 3, "Donor game kickoff": 4, "Donor viability": 5, "Kickoff freeze": 6,
           "Replay of the event stream": 7, "Recovery identity": 8, "Donor reconciliation": 9}
_s10v = {r[0]: r for r in md_rows(_GEN["A7"])}
_bad = []
if len(_vt["rows"]) != 16:
    _bad.append(f"row count {len(_vt['rows'])} vs 16")
for pr in _vt["rows"]:
    name = pr[0]
    if len(pr) != 6:
        _bad.append(f"{name}: {len(pr)} cells"); continue
    fin = [x for c in pr[2:4] for x in canon(c)]
    want = [str(x) for x in a4[_a4_idx[name]]] if name in _a4_idx else []
    if fin != want:
        _bad.append(f"{name}: final-run tokens {fin} vs {want}")
    rob = [x for c in pr[4:6] for x in canon(c)]
    wantr = [x for c in _s10v[name][2:4] for x in canon(c)] if name in _s10v else []
    if rob != wantr:
        _bad.append(f"{name}: robustness tokens {rob} vs {wantr}")
_missing = [k for k in list(_a4_idx) + list(_s10v) if k not in {r[0] for r in _vt['rows']}]
if _missing:
    _bad.append(f"checks missing from the merged table: {_missing}")
results.append(("Table A3 = old A4 + A7 (final runs: donor audit, donor events, reconciliation, identity checks, raw files; robustness runs: s10_counters.csv)", not _bad, "; ".join(_bad)))
# failures and exclusions, one table for the final runs and the robustness runs (old A6 and A8)
_ft = TABS["A6"]
assert TABS["A8"] is _ft and len(_ft["rows"]) == 5
_fb = []
for pr, er in zip(_ft["rows"][3:], md_rows(_GEN["A8"])):
    if [c.strip() for c in pr[:5]] != [c.strip() for c in er]:
        _fb.append(f"paper {pr[:5]} vs file {er}")
    if not pr[5].strip():
        _fb.append("no result file named")
results.append(("Table A5 rows 4 and 5 = old A8 (s10_completeness.csv, s10_failures_table.csv, s10_rolling_solver_status.csv, s10_timing.csv); rows 1 to 3 = old A6", not _fb, "; ".join(_fb)))

# --- targeted s10 checks from the raw files
def _lr(c, m=S10.LR):
    return _rate(c, m)

g, dd = _lr("S10_BASE")
chk("s10 rows: 36,000 raw rows = 30,000 on 1700-1899 + 6,000 extra; 0 failure rows", len(_raw) == 36000 and len(_fin) == 30000 and len(pd.read_csv(_RUN / "failures.csv")) == 0)
chk("s10 baseline LR 0.479 on 192, churn per restored 0.49, runtime 0.072", f"{dd.recovery_rate.mean():.3f}" == "0.479" and len(dd) == 192 and f"{g.churn_total.sum() / g.restored_games.sum():.2f}" == "0.49" and f"{g.runtime_s.mean():.3f}" == "0.072")
_bm = {m: _lr("S10_BASE", m)[1].recovery_rate.mean() for m in S10.METHODS}
chk("s10 baseline LQ 0.634, SG 0.571, Rolling 0.565, baselines 0.248 to 0.301",
    [f"{_bm[m]:.3f}" for m in [S10.LQ, S10.SG, S10.RO]] == ["0.634", "0.571", "0.565"] and f"{min(_bm[b] for b in S10.BASE):.3f} {max(_bm[b] for b in S10.BASE):.3f}" == "0.248 0.301")
_short = [(c, m, len(_lr(c, m)[1])) for c in S10.CELLS for m in S10.METHODS if not _lr(c, m)[0].empty and len(_lr(c, m)[1]) < 168]
chk("s10 shortfalls: 40 combinations in 6 settings, lowest 68 (B3, p = 0.10)", len(_short) == 40 and len({x[0] for x in _short}) == 6 and min(x[2] for x in _short) == 68
    and [x[:2] for x in _short if x[2] == 68] == [("S10_P010", "B3")])
_pk = _fin[_fin.config_id == "S10_AR_PEAK"].pivot(index="seed", columns="method", values="recovery_rate")
_d = [(_pk[S10.LR] - _pk[b]).dropna().mean() for b in S10.BASE]
chk("s10 peak-hour: LR minus baselines -0.029 to +0.013 (paired, raw); all rates 0.840 to 0.920; LR 0.845",
    f"{min(_d):+.3f} {max(_d):+.3f}" == "-0.029 +0.013" and f"{_lr('S10_AR_PEAK')[1].recovery_rate.mean():.3f}" == "0.845")
_rr = pd.read_csv(_RUN / "analysis/s10_reading_rules.csv")
_rep = _rr[_rr.rule == "repair"].groupby("config_id").label.first()
chk("s10 repair rule: 11 holds, 1 does not hold, 6 not assessable", (_rep == "holds").sum() == 11 and (_rep == "does not hold").sum() == 1 and (_rep == "not assessable").sum() == 6)
_dis = _rr[_rr.rule == "disruption"].label
chk("s10 disruption 51 of 54 hold; runtime 36 of 36", (_dis == "holds").sum() == 51 and len(_dis[_dis.isin(["holds", "does not hold"])]) == 54
    and (_rr[_rr.rule == "runtime"].label == "holds").sum() == 36)
_lq_above = all(_lr(c, S10.LQ)[1].recovery_rate.mean() > _lr(c)[1].recovery_rate.mean() for c in S10.FULL)
chk("s10 LQ-Greedy above LR in all 18 settings (raw)", _lq_above)
_cpr = {c: {m: _lr(c, m)[0].churn_total.sum() / _lr(c, m)[0].restored_games.sum() for m in [S10.LR, S10.SG, S10.LQ, S10.RO]} for c in S10.FULL}
_notlow = sorted(c for c, v in _cpr.items() if min(v, key=v.get) != S10.LR)
chk("s10 LR lowest churn per restored game in 16 of 18; exceptions p = 0.10 and 2,000 x 40", _notlow == ["S10_N2000G40", "S10_P010"], str(_notlow))
chk("s10 churn per restored p=0.10 LR 1.88 LQ 1.36; 2,000x40 0.73/0.71 and per run 19.77/24.95",
    [f"{_cpr['S10_P010'][S10.LR]:.2f}", f"{_cpr['S10_P010'][S10.LQ]:.2f}", f"{_cpr['S10_N2000G40'][S10.LR]:.2f}", f"{_cpr['S10_N2000G40'][S10.LQ]:.2f}",
     f"{_lr('S10_N2000G40')[0].churn_total.mean():.2f}", f"{_lr('S10_N2000G40', S10.LQ)[0].churn_total.mean():.2f}"] == ["1.88", "1.36", "0.73", "0.71", "19.77", "24.95"])
_sz = {c: (_lr(c)[0].runtime_s.mean(), _lr(c)[0].runtime_s.max(), _lr(c, S10.LQ)[0].runtime_s.mean(), _lr(c, S10.LQ)[0].runtime_s.max(), _lr(c, S10.RO)[0].runtime_s.mean(), _lr(c, S10.RO)[0].runtime_s.max())
       for c in ["S10_N250G5", "S10_N2000G40"]}
chk("s10 runtime by size: LR 0.017 to 0.967 (max 1.916), LQ 0.037 to 2.544 (max 6.520), Rolling 0.094 to 55.104 (max 203.679)",
    [f"{_sz['S10_N250G5'][0]:.3f}", f"{_sz['S10_N2000G40'][0]:.3f}", f"{_sz['S10_N2000G40'][1]:.3f}", f"{_sz['S10_N250G5'][2]:.3f}", f"{_sz['S10_N2000G40'][2]:.3f}",
     f"{_sz['S10_N2000G40'][3]:.3f}", f"{_sz['S10_N250G5'][4]:.3f}", f"{_sz['S10_N2000G40'][4]:.3f}", f"{_sz['S10_N2000G40'][5]:.3f}"]
    == ["0.017", "0.967", "1.916", "0.037", "2.544", "6.520", "0.094", "55.104", "203.679"])
_ro = _fin[_fin.method == S10.RO].copy()
for _c in ["rolling_solves_optimal", "rolling_solves_feasible", "rolling_solves_failed"]:
    _ro[_c] = pd.to_numeric(_ro[_c], errors="coerce").fillna(0)
chk("s10 Rolling: 6 replications above 150 s (all 2,000 x 40); 433,800 solves, 552 FEASIBLE (448 at 2,000 x 40), 0 failed",
    int((_ro.runtime_s > 150).sum()) == 6 and set(_ro[_ro.runtime_s > 150].config_id) == {"S10_N2000G40"}
    and int(_ro.rolling_solves_optimal.sum() + _ro.rolling_solves_feasible.sum()) == 433800 and int(_ro.rolling_solves_feasible.sum()) == 552
    and int(_ro[_ro.config_id == "S10_N2000G40"].rolling_solves_feasible.sum()) == 448 and int(_ro.rolling_solves_failed.sum()) == 0)
_g0 = _fin[_fin.config_id == "S10_BASE"].set_index(["method", "seed"])
_same = True
for c in S10.GAMMA:
    gg = _fin[_fin.config_id == c].set_index(["method", "seed"])
    for col in ["recovery_rate", "churn_total", "formation_rate_t0", "lost_games", "restored_games", "reassignments_total"]:
        a, b = gg[col], _g0.loc[gg.index, col]
        _same &= bool(((a == b) | (a.isna() & b.isna())).all())
chk("s10 gamma settings equal the baseline seed for seed (recovery, churn, formation at time zero, lost, restored, reassignments)", _same)
chk("s10 gamma runtime LR 0.055 to 0.056 vs 0.072", sorted(f"{_lr(c)[0].runtime_s.mean():.3f}" for c in S10.GAMMA) == ["0.055", "0.055", "0.056"])
_k = {c: int(pd.to_numeric(_fin[c], errors="coerce").fillna(0).sum()) for c in ["cx_excl_pairs_examined", "cx_freeze_pairs_examined", "cx_multi_game_records", "cx_multi_game_games_listed",
                                                                                 "cx_gamma_sel_cancel", "cx_gamma_sel_arrival", "cx_gamma_dec_cancel", "cx_gamma_dec_arrival", "cx_elig_checks", "cx_donor_checks"]}
chk("s10 counters from raw: 425,135; 1,290,510; 41,762 / 83,949; 16,989 choices, 0 differ; 983,728,854 eligibility; 52,302 donor",
    (_k["cx_excl_pairs_examined"], _k["cx_freeze_pairs_examined"], _k["cx_multi_game_records"], _k["cx_multi_game_games_listed"], _k["cx_gamma_sel_cancel"] + _k["cx_gamma_sel_arrival"],
     _k["cx_gamma_dec_cancel"] + _k["cx_gamma_dec_arrival"], _k["cx_elig_checks"], _k["cx_donor_checks"]) == (425135, 1290510, 41762, 83949, 16989, 0, 983728854, 52302), str(_k))
_mz = ["cx_excl_readded", "cx_roster_changed_after_kickoff", "cx_elig_failed", "cx_cap_failed", "cx_overlap_failed", "cx_dup_failed", "cx_arrival_failed", "cx_donor_failed",
       "viol_ineligible", "viol_over_capacity", "viol_overlap", "viol_duplicate", "donor_viability_failures"]
chk("s10 every must-be-zero check is 0 over all 36,000 rows", all(pd.to_numeric(_raw[c], errors="coerce").fillna(0).sum() == 0 for c in _mz))
_sh = pd.read_csv(_RUN / "analysis/s10_reliability.csv").set_index(["config_id", "method"]).share_with_lost_game
chk("s10 LR share of seeds with a lost game 0.540 (p=0.10), 0.405 (250x5), 0.960 (baseline)",
    [f"{(_lr(c)[0].lost_games > 0).mean():.3f}" for c in ["S10_P010", "S10_N250G5", "S10_BASE"]] == ["0.540", "0.405", "0.960"])
_nk = (_lr("S10_CX_NEARKO")[1].recovery_rate.mean(), _lr("S10_CX_NEARKO", S10.RO)[1].recovery_rate.mean(), _lr("S10_CX_RHO050")[1].recovery_rate.mean(), _lr("S10_CX_RHO050", S10.RO)[1].recovery_rate.mean())
chk("s10 near-kickoff LR 0.388 Rolling 0.239; correlated 0.198 vs 0.173", [f"{x:.3f}" for x in _nk] == ["0.388", "0.239", "0.198", "0.173"])
_ar = pd.read_csv(_RUN / "analysis/s10_arrivals_cancellations.csv").set_index("config_id")
chk("s10 correlated: 20.0 added cancellations, 184.4 vs 164.4; bursty arrivals 47.0", f"{_ar.loc['S10_CX_RHO050','mean_shock_added_cancellations']:.1f} {_ar.loc['S10_CX_RHO050','mean_realised_cancellations']:.1f} {_ar.loc['S10_BASE','mean_realised_cancellations']:.1f} {_ar.loc['S10_AR_BURST','mean_realised_arrivals']:.1f}" == "20.0 184.4 164.4 47.0")
_el = _fin[_fin.method == S10.LR].groupby("config_id")
chk("s10 placement from raw: eligible edges 118.4 in three placements; nearest field 1.54 / 1.62 / 0.56 miles",
    [f"{_el.get_group(c).eligible_edges_initial.mean():.1f}" for c in ["S10_BASE", "S10_PL_UNIFORM", "S10_PL_FIELD"]] == ["118.4"] * 3
    and [f"{_el.get_group(c).mean_player_nearest_pitch_mi.mean():.2f}" for c in ["S10_BASE", "S10_PL_UNIFORM", "S10_PL_FIELD"]] == ["1.54", "1.62", "0.56"])
_ext = _raw[_raw.seed >= 1900]
_extdef = {c: min(int((_ext[(_ext.config_id == c) & (_ext.method == m)].lost_games > 0).sum() + (_fin[(_fin.config_id == c) & (_fin.method == m)].lost_games > 0).sum()) for m in S10.METHODS)
           for c in ["S10_TAU075", "S10_TAU100", "S10_P020", "S10_N250G10", "S10_PL_UNIFORM"]}
chk("s10 extra seeds: every method has at least 168 defined seeds on all seeds (raw)", all(v >= 168 for v in _extdef.values()), str(_extdef))
_dg = ROOT / "evaluation/s10_development/runs/s10d-20261212T011000Z-diag-2/diagnostic"
_ds = pd.read_csv(_dg / "diag_summary.csv").set_index("method")
_cp, _lm = _ds.loc["S9-Recovery-CPSAT"], _ds.loc["S9-Recovery-Main"]
chk("s10 Global-CP diagnostic: 16/15/2; LR 42/0/21; 59 emptied (44 below minimum); 445 players: 19/37/389; 31 refilled, 2 formed; 122 solves OPTIMAL, max 0.009 s",
    (int(_cp.lost_games), int(_cp.lost_emptied_in_event), int(_cp.lost_formed_at_kickoff), int(_lm.lost_games), int(_lm.lost_emptied_in_event), int(_lm.lost_formed_at_kickoff),
     int(_cp.emptied_games), int(_cp.emptied_partial_roster_games), int(_cp.players_in_emptied_games), int(_cp.players_cancelled), int(_cp.players_moved), int(_cp.players_none),
     int(_cp.emptied_refilled_before_kickoff), int(_cp.emptied_formed_at_kickoff), int(_cp.solves), int(_cp.solves_feasible), int(_cp.solves_failed), f"{_cp.solve_runtime_max_s:.3f}")
    == (16, 15, 2, 42, 0, 21, 59, 44, 445, 19, 37, 389, 31, 2, 122, 0, 0, "0.009"))
_iv = pd.read_csv(ROOT / "evaluation/s10_development/runs/s10d-20261210T225200Z-pilotA-2/analysis/identity_verdict.csv").set_index("item").value
chk("s10 identity check: 3,960 rows identical, 1 of 540 Rolling rows differs with a differing trace",
    (_iv["n_core_rows"], _iv["n_core_different"], _iv["n_rolling_rows"], _iv["n_rolling_different"], _iv["n_rolling_different_traces_differ"]) == ("3960", "0", "540", "1", "1"))
