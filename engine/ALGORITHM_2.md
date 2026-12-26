# Algorithm 2 — Dynamic Cancellation Recovery

Pseudocode for the research contribution's dynamic recovery procedure,
Proposed_Dynamic (Req 11). Proposed_Dynamic is applied **on top of**
Proposed_Static: at simulated time 0 the full Algorithm 1 static phase forms the
initial rosters, and from then on a stream of cancellation and arrival events is
handled one at a time. Each event touches only the Games that could be affected
— it never reshuffles every roster — which is the model property behind RQ2
(P12, P13).

The procedure lives in
[`engine/methods/proposed_dynamic.py`](methods/proposed_dynamic.py). The public
`match` callable reuses the Proposed_Static static phase unchanged (the
dynamic-ablation ids `Proposed-no_recovery` and `Proposed-no_churn_penalty`
differ from `Proposed` only in event handling, not in the time-0 match). The
event handler is `ProposedDynamicHandler.handle(state, event) -> EventRecord`,
built by `make_proposed_handler(config)`.

## Inputs

- `DynamicState` — the current Raw_Assignment `x`, the Instance and its
  Eligibility_Graph `E`, the ineligible-Player set, and (on the handler) the
  pending set `D` of Games awaiting recovery.
- one `Event` — a `cancel`, `arrive_player`, or `arrive_game` at Engine_Time `t`.
- ablation flags from `config.ablation`:
  - `no_recovery` — skip the replacement search on cancellations (Req 11.10);
  - `no_churn_penalty` — force the churn weight `γ = 0` (Req 11.9).

## Notation

- `L_j`, `U_j` — minimum roster and capacity of Game `j`.
- `n_j` — current roster size of Game `j`, counted from `x`.
- `s_j` — kickoff of Game `j` in Engine_Time.
- `c_pj` — Edge_Cost of assigning Player `p` to Game `j` (read from `E`).
- `x⁰` — the Raw_Assignment just before the event (the prior assignment).
- `γ` — churn weight (`Config.gamma`, or `0` under `no_churn_penalty`).
- `D` — the pending set: Games that fell below `L_j` and await recovery on a
  later arrival before their kickoff (Req 11.11).

## Pseudocode

```text
Algorithm 2  Dynamic Cancellation Recovery
state: x (current raw assignment), ineligible players, pending set D
input: one Event (cancel | arrive_player | arrive_game) at Engine_Time t
output: EventRecord (accepted, reason, added, removed, affected_game,
                      n_before, n_after, n_end, churn, reassignments,
                      recovered_at_s)

handle(state, event):
    if event.kind = cancel:        return handle_cancel(state, event)      # (11.1–11.4,
    else:                          return handle_arrival(state, event)     #  11.11, 11.12, 11.5)

handle_cancel(i, t):
 1  if i unknown  or  i holds no game with s_j > t:
        reject; record accepted = false with the reason; x unchanged         (11.12)
 2  x⁰ ← x
        j ← i's game with s_j > t (if several, earliest id reported; i removed
        from all its future games); remove (i, ·); mark i ineligible          (11.1)
 3  if n_j ≥ L_j:
        churn = reassignments = 0; recovered_at_s = none; return              (11.2)
 4  Cand ← candidate_set(state, j, cancelling = i)                            (11.3)
 5  if not no_recovery:
        recover_game(state, j, cancelling = i)                                (11.4, 11.10)
 6  if n_j ≥ L_j:  recovered_at_s ← t;  D ← D \ {j}                           (11.6)
    else:          keep remaining players in x;  D ← D ∪ {j}                  (11.11)
 7  churn, reassignments ← churn_counts(x⁰, x, exclude = i)                   (6.8)
    return the EventRecord

handle_arrival(entity, t):            # arrive_player(p, t) or arrive_game(g, t)
 1  x⁰ ← x
 2  scope ← { games with s_j > t sharing an Eligible_Edge with entity } ∪ D   (11.5, 11.11)
 3  for j in scope sorted by id, with n_j < L_j:
        recover_game(state, j, cancelling = none)   # arrivals always recover,  (11.5)
                                                    # even under no_recovery    (11.10)
 4  fill_scope(state, scope, t):
        for each formed in-scope game j (n_j ≥ L_j, n_j < U_j), add eligible
        non-overlapping players by ascending (c_pj, player_id) up to U_j      (11.5)
 5  for j in D with s_j > t and n_j ≥ L_j:  recovered_at_s ← t;  D ← D \ {j}  (11.6)
 6  churn, reassignments ← churn_counts(x⁰, x, exclude = none)               (6.8)
    return the EventRecord

candidate_set(state, j, cancelling):                                          (11.3)
    return { p ≠ cancelling : (p, j) ∈ E, p ∉ j, p arrived by t (v3 A28),
             p not ineligible, and either
             (a) p holds no game overlapping j, or
             (b) p holds exactly one game k overlapping j, with s_k > t
                 and n_k − 1 ≥ L_k (p moves from k) }
             # a player holding two or more overlapping games is excluded;
             # games p holds that do not overlap j are never touched
    each with score(p) = (1 − c_pj) − γ                         case (a)
                       = (1 − c_pj) − (1 − c_pk) − 2γ           case (b), donor k
    sorted by (−score, player_id)

recover_game(state, j, cancelling):                                           (11.4)
    while n_j < L_j:
        Cand ← candidate_set(state, j, cancelling)      # recomputed each move
        if Cand empty: break
        take the first candidate p (best (−score, player_id));
        if p has donor k: remove (p, k);  add (p, j)

churn_counts(before, after, exclude):                                         (6.8)
    churn          = #players ≠ exclude whose held-game set changed
    reassignments  = #churned players who gained/changed a game (added or moved)

at kickoff s_j:  the Simulator freezes j and records its Formed_Game status    (12.8)
```

## Invariants

- **Locality** (Req 11.4, 11.5). On a cancellation only Game `j` and the donor
  Games that lost a Player differ from `x⁰`; on an arrival only in-scope Games
  change. A rejected cancellation and a cancellation that leaves `n_j ≥ L_j`
  change nothing else and record `churn = reassignments = 0` (Req 11.2, 11.12).
- **Feasibility** (Req 11.7). Every move keeps the Eligible_Edge, capacity
  (`n_j ≤ U_j`), overlap (no Player holds two Overlapping_Games), and donor
  viability (`n_k ≥ L_k`) invariants, so the Evaluator reports zero
  Constraint_Violations for the result.
- **Primary level protected** (design "Proposed_Dynamic"). The score is the
  change of the *secondary* Dynamic_Objective level; the donor condition
  `n_k − 1 ≥ L_k` guarantees no move drops a Formed_Game.
- **Ablations** (Req 11.9, 11.10). `no_churn_penalty` sets `γ = 0` and changes
  nothing else; `no_recovery` skips `recover_game` **on cancellations** only —
  arrival events (criterion 5) still run the recovery and fill, so a pending
  Game in `D` can still be recovered on a later arrival (Req 11.10, 11.11).
- **Determinism** (Req 11.13). No randomness; every ordering (candidate score
  ties, the scope, fills, the pending set) breaks by ascending identifier, so
  two runs on the same Instance, Config, `x⁰`, and event sequence produce
  identical Raw_Assignments and identical per-event records.

## Step name ↔ function name

The handler routines above map to methods of `ProposedDynamicHandler` in
`engine.methods.proposed_dynamic`:

- `handle` → `handle`
- `handle_cancel` → `_handle_cancel`
- `handle_arrival` → `_handle_arrival`
- `candidate_set` → `_candidates`
- `recover_game` → `_recover_game`
- `fill_scope` → `_fill_scope`
- `churn_counts` → `_churn_counts`

The static phase reused at time 0 is Algorithm 1
([`ALGORITHM_1.md`](ALGORITHM_1.md)).
