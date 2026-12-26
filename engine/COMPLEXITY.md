# Computational Complexity of the Minimum-Viability Matching Problem

This document records what is, and what is **not**, known about the computational
complexity of the matching problem the PitchUp engine solves. Every statement
below is either backed by the coded reduction in `engine/reduction.py` (checked by
the Stage 3 property test, Req 17.2) or by a textbook characterization of min-cost
flow. Where a case is not classified, the document says so.

## 1. The problem

An Instance assigns Players to Games. Each Game `j` has a minimum roster
`L_j` (its **minimum-viability threshold**) and a maximum roster `U_j`. A Game is
**Formed** only when at least `L_j` eligible Players join it.

The primary model is the **overlap rule** (decision D1): a Player may hold any
number of Games, as long as no two of them overlap in time. Touching endpoints do
not overlap. The **one-game model**, in which each Player holds at most one Game,
is a special case. It is kept as a control and as the reference method
`B3_one_game_flow`.

The primary objective maximizes the number of Formed Games. The secondary
objective fills Formed Games toward `U_j` at lowest Edge Cost.

Two questions must be kept apart: the minimum roster, and the overlap rule. Each
gives a different complexity picture.

## 2. One-game special case: min-cost flow without the minimum roster

**Finding (verified).** If each Player holds at most one Game and there is no
minimum roster, the assignment is a min-cost-flow (transportation) problem. Such a
problem is solvable exactly in polynomial time. This is the one-game special case
only. The flow formulation is exact here and does not extend to the overlap rule.

In this case the assignment is a bipartite transportation problem: a source feeds
each Player (capacity 1), each Player feeds the Games it is eligible for, each Game
feeds a sink (capacity `U_j`), and arc costs are the Edge Costs. With no lower
bound on how many Players a Game must receive, any flow is feasible and the network
has the integrality property, so a min-cost max-flow solver returns an exact
optimum in polynomial time. This is what the reference method `B3_one_game_flow`
computes. The greedy baseline B3 that the experiments use is not an exact method,
and it makes no optimality claim.

Because each Player holds at most one Game, two overlapping Games can never share a
Player, so the overlap-conflict constraints add nothing in this case.

## 3. Hard case: the minimum-viability threshold

**Finding (verified).** With the minimum-roster constraint, the problem is no longer a pure min-cost-flow problem. The minimum roster is an all-or-nothing lower
quota on each Game (a Game contributes to the primary objective only once it
reaches `L_j`), which flow networks cannot express without integer lower bounds
that destroy the integrality property.

The overlap rule, with Players holding more than one Game, is not classified in this
document. Section 2 covers the one-game case only.

### NP-hardness via 3-Dimensional Matching

**Finding (verified by `engine/reduction.py`, Req 17.1–17.2).** The
minimum-viability matching problem **with arbitrary eligibility graphs** is
NP-hard. We show this by a many-one reduction from **3-Dimensional Matching
(3DM)**, a classic NP-complete problem.

Given a 3DM instance `(X, Y, Z, M)` with `|X| = |Y| = |Z| = q` and triples
`M ⊆ X × Y × Z`, the reduction (`reduce_3dm`) builds an Instance with:

- **`3q` Players**: one per element of `X ∪ Y ∪ Z`;
- **`|M|` Games**: one per triple, every Game with `L_j = U_j = 3`;
- **one shared time interval** for all Games, so every pair of Games overlaps
  (`|M|·(|M|−1)/2` overlapping pairs) and each Player can join at most one Game.
  The overlap rule and the one-game rule therefore give the same instances;
- **`3·|M|` explicit eligible edges**: each Game is connected to exactly the three
  element-Players of its triple.

A Game forms iff all three of its element-Players join it (because `L = U = 3`),
and the overlap forces each element-Player into at most one Game. Hence the
maximum number of Formed Games equals `q` if and only if `M` contains a perfect
matching covering every element of `X ∪ Y ∪ Z` exactly once. The decision uses only
the **primary level** of the Static_Objective, with threshold `K = q`. A
polynomial-time exact algorithm for maximizing Formed Games would therefore decide
3DM in polynomial time, so the problem is NP-hard.

### Scope caveat (Req 17.3)

**The reduction uses an arbitrary, explicitly supplied eligibility graph.** It
builds the three edges per Game directly from the triples. It does **not** derive
eligibility from geometry. Explicit edges bypass the `d(i, j) ≤ r` and
`T(i, j) ≥ τ` filters and carry `c = 0` (Req 4.7). Consequently:

> **NP-hardness is established for the problem with an arbitrary eligibility
> graph. It has _not_ been established for the restricted case where eligibility
> comes from geometry**, that is, where an edge exists only when
> Haversine_Distance ≤ `r` and Temporal_Compatibility ≥ `τ`.

Geometric eligibility graphs are a structured subclass, and hardness on arbitrary
graphs does not transfer to them automatically. We make no claim about the
geometric case.

## 4. Summary

| Setting | Complexity | Evidence |
| --- | --- | --- |
| No minimum roster, one Game per Player (one-game special case) | Polynomial (exact min-cost flow) | Transportation / min-cost-flow characterization; reference method `B3_one_game_flow` |
| Minimum-viability threshold, arbitrary eligibility graph | NP-hard | 3DM reduction in `engine/reduction.py`, checked by Req 17.2 |
| Minimum-viability threshold, eligibility from geometry only | **Open, not claimed** | Scope caveat (Req 17.3) |
| No minimum roster, overlap rule (several non-overlapping Games per Player, the primary model) | **Not classified here** | Section 3. Exact reference in the experiments: CP-SAT (B5) |

The one-game case without a minimum roster is a min-cost-flow problem, which is
solvable exactly in polynomial time. With the minimum roster, the problem is
NP-hard for arbitrary eligibility graphs. The primary model (overlap rule) without
a minimum roster is not classified in this document.
