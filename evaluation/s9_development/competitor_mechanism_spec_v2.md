# S9 recovery-competitor mechanism specification (task 15), version 2 (draft)

Version 2 differs from `competitor_mechanism_spec.md` (SHA-256 `d78973e3d15e7b5998b338c48e8c47b9335b99d172b74348ad672df61f58ffd1`, left unmodified because the approved v1 addendum binds it) in one place only: the "Fixed games" row of section 5, which also governs section 6 (Rolling). It is bound only by the draft addendum `amendment_recovery_v2.json` and authorizes nothing until Saul approves that addendum.

Status of the v1 text below this note: frozen specification text for use by task 16 (addendum draft) and task 17 (implementation). It is not the recovery addendum, authorizes no run, and contains no result. Written 2026-12-05.

Sources: `evaluation/s9_development/competitor_source_register.csv` (entries S01-S09, X01, G01, G02). Normative inputs: `requirements.md` R11.16-R11.26, R14.11-R14.13, R15.10-R15.11, and `design.md` sections "Mechanism competitor common wrapper", "S9-Recovery-LQ-Greedy", "S9-Recovery-CPSAT", "S9-Recovery-Rolling", and the method-id table. Where this file restates the design, the design governs; any difference found by task 16 is a defect in this file.

## 1. Literature outcome

| Topic (R15.10) | Verified source used | Outcome |
|---|---|---|
| Online matching with lower quotas | none | Gap G01. S01 and S08 cover lower quotas offline. S03 and S07 cover online arrivals without lower quotas. S02 has lower bounds with incremental change. No source combining online arrivals and lower quotas was identified. |
| Dynamic team formation | S05 (Anagnostopoulos et al. 2012) | Verified. Online arrivals of tasks, a team formed per arrival by solving an offline subproblem. |
| Incremental group reoptimization | S02 (Cheng et al. 2019) | Verified. Incremental planning after changes, surplus-user transfer that stops at the donor's lower bound. |
| Online matching with arrivals and departures | S06 (abstract only), S03, S07 | Verified at the stated depths. |
| Dynamic sports matchmaking | none | Gap G02. S09 is a static sports assignment note and is adjacent only. |
| Ramjattan | none | Excluded (X01). |

Each competitor below is specified from the S9 design. The sources support positioning statements only. None supplies a mechanism, a parameter, or a result for any competitor, and no competitor is described as a published method of a cited author.

Allowed positioning sentences, each limited to the register's "exact claims used":

- LQ-Greedy: "a greedy repair that restores minimum rosters by moving or adding players, in the spirit of surplus transfer in incremental planning with participation lower bounds (S02)". It is our design, not their Algorithm 4. S02 transfers surplus users with a utility-difference heap. LQ-Greedy uses the B3-repair target and candidate order.
- CPSAT: "global reoptimization of the current assignment after each cancellation, using the unchanged static objective". It is a benchmark under R11.23.
- Rolling: "periodic reoptimization on a bounded horizon". S05 is cited only for online per-arrival reoptimization via an offline subproblem. Rolling horizon as a general technique has no verified source in the register, so no citation is attached to it.

## 2. Ramjattan class

Excluded. The register (X01) records the 2026-12-04 searches in R15.11 and the 2026-12-05 attempts. Nothing identifies a verified source. Therefore:

- no citation, no mechanism, no id, no config entry, no family pair;
- `S9-Recovery-Ramjattan` and `S9D-Recovery-Ramjattan` stay out of `S9_METHOD_IDS`, `S9_RECOVERY_HANDLER_TARGETS`, `S9_DEVELOPMENT_ONLY_IDS`, every config, and both families;
- the addendum must record the competitor set as exactly three classes and list the Ramjattan class as `excluded_unverified` with a pointer to X01;
- reopening requires a source supplied by Saul, verification under R15, and an approved or superseding addendum before any competitor development run (R11.20, R15.11).

## 3. Fields common to all three competitors (R11.17)

| Field | Value |
|---|---|
| Time-zero static assignment | The same selected static time-zero assignment as the main recovery id of the run. Final runs: `S9-Static-Main` (the target of `S9-Recovery-Main`). Development runs: the task-12 selected target recorded in `evaluation/s9_development/candidate_selection_freeze_20261204T014526Z.json`. See the note on the filename below. |
| Development time-zero method id | `S9-V4-LS`, registry target `s9_v4_local_search:match`, as recorded in the selection record's `method_id` field. The record's `provenance.component_switches` shows `donor_supported_fill=false`; the design states `source_mask=["free"]`. Task 16 must copy the record's SHA-256 into the addendum without re-reading results. |
| Direct effect on every event | `BaselineHandler("B3")`. Cancellation removes only the cancelling player's future pairs and marks that player ineligible. Arrival places the player into every open eligible non-overlapping game by the B3 rule. `arrive_game` is a no-op. |
| Event stream | The same pre-sampled stream for every method at a seed. The runner checks the stream hash before writing metrics. |
| Merge of effects | One EventRecord per event. `added = after - before` and `removed = before - after` on wrapper snapshots after frozen-pair restoration. The direct record's `accepted`, `reason` and bookkeeping are kept unless the mechanism itself fails. `engine/events.py` is not edited. |
| Kickoff and frozen rule | A game is frozen at an event when `kickoff_s(g) <= event.time_s`. The wrapper snapshots the pairs on such games before the direct effect and restores them exactly after the direct effect and after repair. Frozen games are never targets, sources, donors, or reoptimization choices. The Simulator's own rollback is a defensive backstop only. A competitor that changes a frozen pair is defective. |
| Feasibility | Every published assignment is eligible, capacity-feasible, duplicate-free, and overlap-feasible. Evaluator violation counts must all be zero. Any violation aborts the run (R13.7 policy). Replay (frozen-game-aware) must reproduce the final assignment, and a mismatch cannot publish. |
| Donor rule | Any removal of a player from a Formed_Game is a donor move. The donor game must remain at or above `L_j` (R11.10, R11.24). Direct-effect removal of the cancelling player is not a donor move because it is the event itself. "Formed_Game" is judged at move time, after the event's B3 direct effect (the move-time source classification): a game the direct effect already left below `L_j` is the `unformed` source, not a protected donor, so releasing its remaining players is visible in the donor detail (`donor_formed_after_direct=false`) but is not a viability failure. A game still at or above `L_j` after the direct effect must end the event at or above `L_j`. |
| Unavailable players | Players in `DynamicState.ineligible`, or with `arrival_s` after the event time, cannot be added or moved. |
| Method role | `mechanism_competitor`. Allowed `method_role` value added by the design. |
| Runtime and timeout | End-to-end `runtime_s` per replication, measured as for every method. Worker timeout is the inherited 300 s, from fresh single-replication workers. Timeouts and worker errors follow R13.7 and the D38 consecutive-failure stop at 20. A timeout increments the counter and `solver_failed` does not. A timed-out or failed replication has no raw row and counts against the planned-denominator gate. No imputation. |
| Probabilities | Both p=0.20 (exploratory only) and p=0.30. Mechanism family and runtime family use p=0.30 only. |
| Parameter selection seeds | Development_Seeds 1300-1329 only. Rolling selection uses 1300-1309 at p=0.30 only. Seeds 1400+ are never used for tuning. |

The selection record is `evaluation/s9_development/candidate_selection_freeze_20261204T014526Z.json`. Task 16 binds it by path and SHA-256, computed from the file.

## 4. LQ-Greedy

| Field | Specification |
|---|---|
| Final id / development id | `S9-Recovery-LQ-Greedy` / `S9D-Recovery-LQ-Greedy` |
| Static phase | Common time-zero assignment (section 3). Registry target equals `S9-Static-Main` (pending-freeze before freeze) for the final id, and the task-12 target for the development id. |
| Arrival | B3 direct effect places the arriving player. Then run the repair below. |
| Cancellation | B3 direct effect removes the cancelling player's pairs and marks the player ineligible. Then run the repair below. |
| Mechanism | After each event's direct effect, call the extended `repair_from_assignment(inst, graph, start_raw, allowed_sources, audit, frozen_game_ids, unavailable_player_ids)` on the full post-direct-effect assignment. `allowed_sources = {free, unformed, surplus}`. Frozen games stay in the repair state for roster, capacity, overlap and donor accounting. Then restore frozen pairs and verify. |
| Order rules | Unchanged B3-repair target order, `(edge_cost, player_id)` candidate order, source preference, tentative fill, reverse-order rollback. |
| Closure | Repeat until no target can be filled. A fill commits only if the target reaches `L_j`. A failed fill leaves only append-only audit evidence. |
| Objective | None beyond the greedy order. The result is scored by the unchanged Evaluator static objective. No beam, no quality exchange, no CP-SAT, no randomness. |
| Parameters | `{}`. No tunable parameter, no selection grid. |
| Feasibility, kickoff, donor | Section 3. Donors are protected formed games at `L` and `L+1` by the existing skeleton. Tentative moves roll back exactly. |
| Runtime and timeout | Section 3. No solver. |
| Role | `mechanism_competitor`. |
| Donor-audit fields | `applicable`. The surplus source removes players from formed games. |
| Required regression tests | `test_lq_greedy_deterministic`, `test_lq_greedy_feasible_on_fixtures`, `test_lq_greedy_frozen_pairs_preserved`, `test_lq_greedy_donor_never_below_L`, `test_lq_greedy_unavailable_players_not_moved`, `test_lq_greedy_failed_fill_rolls_back_state_keeps_audit`, `test_repair_from_assignment_defaults_backward_compatible` (the last one in `test_sources.py`, checking that empty `frozen_game_ids`/`unavailable_player_ids` reproduce the task-4 outputs byte for byte). |

## 5. CPSAT (global reoptimization after cancellation)

| Field | Specification |
|---|---|
| Final id / development id | `S9-Recovery-CPSAT` / `S9D-Recovery-CPSAT` |
| Static phase | Common time-zero assignment (section 3). |
| Arrival | B3 direct effect only. No solve. |
| Cancellation | B3 direct effect, then one global reoptimization of the post-direct-effect state. |
| Model | Built on `_B5Model(reduced_inst, reduced_graph)` from `b5_exact.py` without editing that file. It reuses its variables, base constraints, `primary_terms()`, `secondary_terms()`, `assignment(solver)`, `_apply_params`, and status-label helpers. The reduced working Instance and EligibilityGraph are built per solve, deterministically, without mutating the originals. |
| Fixed games | Formed fixed game: `x` fixed to the post-direct-effect values and `y=1`. Unformed fixed game with no raw pairs: `y=0`, all `x=0`. Unformed fixed game with raw pairs below `L`: excluded from the reduced model. The wrapper restores the pairs on the excluded game verbatim after the solve, except that a variable required to be 0 by the unavailable-player rule stays 0 and is not restored. Each player holding such a pair has `x = 0` on every game that overlaps the excluded game (the engine's Overlapping_Games definition, `graph.overlap_pairs`, taken from the full instance graph). The holder's `x` on every other non-fixed game is free, so the solver may keep, move or dissolve those pairs. **Superseding text (addendum v2):** the v1 text fixed every other `x` of a holder to its post-direct-effect value, including pairs on non-fixed games. |
| Unavailable players | Variables fixed to 0 on non-frozen games for players in `DynamicState.ineligible` or with `arrival_s > t`. |
| Donor protection | For every game formed after the direct effect and not fixed, `sum(x over game) >= L_j`. |
| Objective | Unchanged static lexicographic objective: maximize formed count, then quality. No churn term, no arrival term, no change to `cost_scale`. Uses the B5 `Config.encoding` lexicographic construction. |
| Parameters | None tuned. Solver limits are inherited from the frozen `Config` and the addendum must record the parent config hash and these values. From `engine/model.py` lines 273-277 the dataclass defaults are `cpsat_max_time_s=60.0`, `cpsat_max_deterministic_time=30.0`, `cpsat_num_workers=1`, `cpsat_interleave_search=False`, `cost_scale=10000`. The solver seed is `params.random_seed = int(config.seed)` (`b5_exact.py` line 192). Task 16 must confirm the effective values in the parent config the run actually loads. No S9 TOML under `evaluation/configs/s9/` overrides any of them at this time. |
| Status handling | Determined from the solver result at solve time. `OPTIMAL` applies the solution with `exact_label=exact`. `FEASIBLE` applies it with `exact_label=non_exact` and `stage_status=non_exact`. `INFEASIBLE`, `UNKNOWN`, `MODEL_INVALID`, or a construction error leaves the assignment unchanged, writes a `solver_failed` failure, and excludes the replication from raw aggregates. Timeout or worker error follows R13.7. Every solve writes a solver-trace row, returned in the picklable worker result. |
| Runtime and timeout | One solve may use up to 60 s wall time under the inherited limit. A replication has several cancellations and a 300 s worker timeout. Whether replications time out is an empirical question for development runs. This file asserts no outcome. A timeout is an ordinary failure under section 3. |
| Feasibility, kickoff, donor | Section 3. Donor viability holds by construction through the donor-protection constraint, and the post-solve audit still runs. |
| Role | `mechanism_competitor`. Benchmark only. It is not the proposed contribution, and a solver-based static contribution remains out of scope (R11.23). |
| Donor-audit fields | `applicable`. The solver can move players out of formed games. |
| Required regression tests | `test_cpsat_deterministic_fixed_seed`, `test_cpsat_feasible_on_fixtures`, `test_cpsat_frozen_pairs_unchanged`, `test_cpsat_donor_protection_constraint_holds`, `test_cpsat_unformed_fixed_game_excluded_model_conflict_free`, `test_cpsat_unavailable_player_not_readded`, `test_cpsat_status_optimal_feasible_failed_mapping`, `test_multi_solve_status_aggregation`, `test_cpsat_solver_trace_returned_from_worker`, `test_cpsat_arrival_makes_no_solve`, `test_cpsat_does_not_edit_b5_module` (source-hash check on `b5_exact.py`). |

## 6. Rolling (rolling-horizon reoptimization)

| Field | Specification |
|---|---|
| Final id / development id | `S9-Recovery-Rolling` / `S9D-Recovery-Rolling`. Development grid ids `S9D-Recovery-Rolling-H{30,60,120}-D{15,30,60}` (nine ids), development-only. |
| Static phase | Common time-zero assignment (section 3). Every grid id uses the task-12 target. |
| Arrival and cancellation | B3 direct effect on every event, then a reoptimization attempt after the direct effect of every event, arrivals included. |
| Trigger | Attempt a solve when `last_reopt_s is None` or `event.time_s - last_reopt_s >= Delta` (simulated seconds). `last_reopt_s` starts as `None` per replication, is updated after every attempted solve including a failed one, and is not updated when the Delta condition is false. |
| Model | Same as CPSAT, plus every pair on a game with `kickoff_s > event.time_s + H` is fixed to its post-direct-effect value. The three-case fixed-game rule and reduced-model construction are identical to CPSAT. Only games inside the horizon and not frozen can change. |
| Objective | Identical to CPSAT. No rolling-specific objective, no churn penalty. |
| Parameters | `H` in {30, 60, 120} simulated minutes, `Delta` in {15, 30, 60} simulated minutes. They are design-choice grids, not measured results. Converted to engine seconds with the unchanged time utility. |
| Development selection rule | Seeds 1300-1309, p=0.30, config `S9R_TUNE_p030`, each grid point with its own `run_id`. Metric: mean per-seed `recovery_rate` over defined rates. A grid point is ineligible if any replication failed or timed out on the subset or if it has no defined rate. Ties among eligible points break by lower mean end-to-end `runtime_s`, then smaller H, then smaller Delta. If every point is ineligible, no parameter is selected, the report records it, and work stops for Saul's decision. The selected pair is then evaluated, without further tuning, on all of 1300-1329 at p=0.20 and p=0.30 with the `S9D-` ids. |
| Selection artifact | `evaluation/s9_development/rolling_selection.json` with the literal fields in `design.md`, including `selected_constants_sha256`. |
| Status, runtime, timeout | As CPSAT, with the design's multi-solve raw status aggregation (design.md, "Multi-solve raw status aggregation"): all solves OPTIMAL gives `OPTIMAL`/`exact`; at least one FEASIBLE and none failed gives `FEASIBLE`/`non_exact`; any failed solve excludes the replication under `solver_failed`; no solve attempted gives blank/`not_applicable`. `solver_bound` is blank for every competitor row. LQ-Greedy rows leave solver fields blank/`not_applicable`. |
| Feasibility, kickoff, donor | Section 3. Donor protection applies to every post-direct-effect formed game that is not fixed. |
| Role | `mechanism_competitor`. |
| Donor-audit fields | `applicable`. |
| Required regression tests | The CPSAT tests applied to `make_rolling_handler`, and `test_rolling_trigger_first_event_and_delta_gate`, `test_rolling_last_reopt_updated_after_failed_solve`, `test_rolling_horizon_fixed_pairs_unchanged`, `test_rolling_grid_ids_resolve_fixed_h_delta`, `test_rolling_not_selected_error_for_final_id_before_selection` (`RollingNotSelectedError`), `test_rolling_selection_tie_break_order`, `test_rolling_all_ineligible_stops_without_selection`. |

## 7. Families and ordered pairs (for the addendum, task 16)

- `S9_RECOVERY_MECHANISM`, config `S9R_FINAL_p030`, metric `recovery_rate`, ordered pairs `[S9-Recovery-Main, S9-Recovery-LQ-Greedy]`, `[S9-Recovery-Main, S9-Recovery-CPSAT]`, `[S9-Recovery-Main, S9-Recovery-Rolling]`. Pair rule: positive mean paired difference, Holm-adjusted p < 0.05, both methods at or above 168/200 planned seeds. Family-wide claim needs every pair.
- `S9_RECOVERY_RUNTIME`, config `S9R_FINAL_p030`, metric end-to-end `runtime_s`, same ordered pairs. Pair rule: negative mean paired difference, Holm-adjusted p < 0.05, complete raw rows and non-missing `runtime_s` for all 200 planned seeds for both methods.
- Existing `S9_RECOVERY_PRIMARY` (B1-B4) and the p=0.20 exploratory outputs are unchanged.
- Runtime, churn, reassignments and displaced-player comparisons are descriptive unless in the runtime family (R11.21).

## 8. Positioning and scope notes for task 25

These are drafting constraints for the paper, not paper text. Edits to the paper need Saul's approval (R14.10).

1. Complexity framing (R14.11). Present the 3DM result as a complexity characterization of this formulation. State the relationship to lower-quota matching explicitly: when all games overlap, each player is assigned to at most one game, which is a lower-quota many-to-one setting like the one in S01. S01 is the source for lower-quota APX-completeness (mlq(2,3)), the stated polynomial special cases, and the greedy approximation. Do not claim minimum-roster NP-hardness as new. State what this formulation adds: multiple non-overlapping games per player, spatial and temporal eligibility, and event-driven arrival and cancellation recovery. S02 reports NP-hardness of GEPC and IEP by citation to the authors' earlier paper. Cite it only as their statement.
2. Closest read neighbours. S02 has lower bounds, multiple non-conflicting events, and incremental updates. S02 is not described as having a kickoff freeze or recovery rate. S05 and S07 are online arrival models without minimum rosters and without cancellation recovery. S06 is cited at abstract level only.
3. Wording (R15.3). Use "based on the literature reviewed, we did not identify" for G01 and G02, and say the review is not systematic. No universal absence claim.
4. Competitor framing. LQ-Greedy, CPSAT and Rolling are our designed baselines. The paper must not present them as published methods of any cited author. CPSAT is a benchmark and not a contribution. No "faster", "better" or "near-optimal" claim rests on a descriptive outcome. No result in this file.
5. Non-binding travel scope (R14.12). The assignments studied are those for which inter-game travel is not binding. The Haversine distance limitation stays. Actual travel-time feasibility is outside S9. No competitor adds a travel constraint.
6. Limitations to state (R14.13). S9 does not establish: results under concentrated residential clustering (deferred, own amendment and fresh seeds); real road travel times; player preferences and skill (OpenSkill-based balancing is a later extension); real cancellation patterns, since cancellations come from the simulator's configured process. These are limitations and future work, not S9 experiments.
7. Ramjattan. No citation and no sentence about a Ramjattan-inspired method.
8. Sources not re-read in task 15. S01, S03 and S04 were read in the earlier audit and are carried forward at the depth recorded in R15.4, R15.6 and R15.7. Task 25 should not cite any claim beyond those lists.

## 9. Checks run for this task

- Register completeness: every row with `usage_status` of `used` or `adjacent` has a verification URL, a reading depth, and exact claims. Rows with `excluded` or `gap` have a URL, a recorded search, and no claims. Row S08 and S09 use a DataCite record because Crossref has none for those DOIs.
- No Ramjattan mechanism text appears outside sections 2 and 3 (exclusion statements), and no `Ramjattan` id is defined.
- Review against R11.17 field list: canonical ids (development and final), shared time-zero assignment, arrival and cancellation behavior, objective, parameters or selection rule with metric and tie-break, feasibility, kickoff and donor rules, runtime and timeout handling, method role, donor-audit applicability, and regression tests are all present in sections 4-6 for each of LQ-Greedy, CPSAT and Rolling.
- No code, config or result was created or changed. No seed 1400 or above was touched. No amendment v2 or freeze record was created.
