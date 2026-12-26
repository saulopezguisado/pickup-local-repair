# Algorithm 1 — Static Match Formation

Pseudocode for the research contribution's static heuristic, Proposed_Static
(Req 10). The algorithm forms as many viable Games as possible (every
Formed_Game must satisfy the minimum roster `n_j ≥ L_j`) and then fills each
Formed_Game toward its capacity `U_j`, so it targets the lexicographic
Static_Objective (first maximize Formed_Games, then assignment quality) without
an exact solve.

The eight steps are implemented as **separately callable module-level
functions** in [`engine/methods/proposed_static.py`](methods/proposed_static.py).
Each step name below matches the implementing function name **exactly**, and the
`_core` driver calls each function exactly once, in this order, per `match`
(Req 10.1, 10.5).

## Inputs

- `Instance` — the Players `P`, Games `G`, and `Config` for one problem.
- ablation flag `f ∈ {none, no_distance, no_temporal, no_min_roster}` — at most
  one static flag may be set (more than one raises a validation error, Req 10.9).

## Notation

- `L_j`, `U_j` — minimum roster and capacity of Game `j`.
- `n_j` — current roster size of Game `j`.
- `c_ij` — Edge_Cost of assigning Player `i` to Game `j`.
- `α′` — the ablated ranking weight: `0` if `f = no_distance`, `1` if
  `f = no_temporal`, otherwise the `Config` `α`.
- `target_j` — the roster goal used while building: `L_j`, or `1` under
  `no_min_roster`.
- `slack_j = |eligible_j| − target_j` — Games with the least slack are the
  hardest to form.

## Pseudocode

```text
Algorithm 1  Static Match Formation
input:  Instance (P, G, Config), ablation flag f
output: Raw_Assignment, and unfilled positions (U_j − n_j) per Game

 1  B ← build_eligibility_graph(state, graph)
        # adopt the Eligibility_Graph (filters (d ≤ r) & (T ≥ τ) always on,
        # even under ablation); derive L_j, U_j, target_j, and overlap adjacency

 2  cost ← compute_edge_costs(state, graph)
        # for every Eligible_Edge compute Edge_Cost at α′:
        #   c = α′·(d / r) + (1 − α′)·(1 − T);  Explicit_Edges keep c = 0

 3  Q ← rank_candidates(state, graph)
        # sort candidate (player, game) edges by ascending (c, player_id, game_id),
        # so every tie breaks by Player id then Game id (determinism, Req 10.4)

 4  R ← construct_rosters(state, graph)
        # order Games by ascending (slack_j, game_id); for each Game take Players
        # from Q in rank order, skipping any Player holding the Game or an
        # overlapping Game, until n_j = target_j; keep partial rosters

 5  R ← verify_min_rosters(state, graph)
        # release every Game with n_j < L_j, freeing its Players
        # (skipped under no_min_roster: a Game with n_j ≥ 1 is already viable)

 6  R ← form_and_fill(state, graph)
        # (a) retry formation for released Games with Players now free, same rule
        #     as step 4, keeping a Game only if it reaches target_j
        # (b) walk Q in order, adding (i, j) iff j is formed, n_j < U_j, and i
        #     holds neither j nor a Game overlapping j — lowest Edge_Cost first

 7  R ← resolve_time_conflicts(state, graph)
        # guard: if a Player holds two Overlapping_Games (only possible if an
        # earlier step changed), keep the lower-cost Game (ties by game_id) and
        # drop the other; release a Game whole if it falls below L_j
        # — with correct steps 4–6 this is a checked no-op

 8  return finalize(state, graph)
        # emit the Raw_Assignment (every surviving (player, game), ordered by
        # (game_id, player_id)) and the unfilled positions U_j − n_j per Game
```

## Step name ↔ function name

The smoke test [`tests/stage4/test_algorithm1_doc.py`](../tests/stage4/test_algorithm1_doc.py)
verifies each of these eight names appears both in this file and as a callable
function in `engine.methods.proposed_static` (Req 10.5):

1. `build_eligibility_graph`
2. `compute_edge_costs`
3. `rank_candidates`
4. `construct_rosters`
5. `verify_min_rosters`
6. `form_and_fill`
7. `resolve_time_conflicts`
8. `finalize`
