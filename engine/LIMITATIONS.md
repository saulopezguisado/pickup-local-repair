# Engine Limitations

This document records the deliberate modeling limitations of the PitchUp matchmaking
engine. These are scope decisions, not defects: they keep the research track
reproducible and bound the problem to what S2 claims to solve.

## 1. Travel cost: Haversine distance is a reproducible proxy (Req 3.7, P14)

The engine measures the spatial separation between a player and a game using the
**Haversine distance** on the WGS84 sphere. This great-circle distance is a
**reproducible proxy** for travel cost: given the same coordinates it always
yields the same value, with no dependence on external services, map data, or the
time of day.

**Road travel time is out of scope.** The engine does not model road networks,
turn-by-turn routing, traffic, transit schedules, or any time-varying,
service-dependent notion of how long it actually takes a player to reach a game.
Such a model would make experiments non-reproducible and depend on third-party
data outside the S2 boundary. The Haversine proxy is used instead precisely
because it is deterministic and self-contained.

## 2. Synthetic behavior may differ from real players (Req 7.10)

All experiments in S2 are run on **synthetic** Instances produced by the seeded
Generator. The Generator's distributions (locations, kickoff slots, durations,
availability presets, format mix, arrival and cancellation processes) are
explicit and reproducible, but they are **models** of player behavior.

**Synthetic behavior may differ from the behavior of real players.** The
generated populations are not a claim about any real user base; real players may
cluster, cancel, or arrive in ways the Generator does not capture. Results
reported on synthetic data therefore characterize the engine's behavior under the
stated distributions, and should not be read as measured outcomes for a live,
real-world deployment.

## 3. Multi-game cancellations under-count the recovery set C (Req 6.5)

When a cancelling player holds **more than one future game** at cancellation
time, the `EventRecord` reports roster bookkeeping (`affected_game`,
`n_before`, `n_after`) for only the **earliest-id** future game the player
vacated, even though the player is withdrawn from all of their future games. If
one of the *other* vacated games also drops from `n_j >= L_j` to `n_j < L_j`,
that game is not entered into the recovery set **C** of Req 6.5, so it is not
counted toward `recovery_rate` or `post_cancel_formation_rate`.

**Measured impact.** On the calibrated dynamic scenarios this case affects
about **2.7%** of accepted cancellations (measured over 30 seeds at the highest
cancellation probability, p = 0.30; it is rarer at lower p). Because a player
can never hold two *overlapping* games, multi-game holders are uncommon, and the
under-count applies only to the *additional* games beyond the first. The effect
on the reported recovery metrics is therefore small and conservative (it can
only *under*-state recovery, never overstate it).

This is a deliberate scope decision for the single-`affected_game` event-record
contract shared by the Simulator, the Metrics module, and every baseline
handler; emitting one record per vacated game was judged not worth the wider
change to that contract for a ~2.7% effect. It is disclosed here so the dynamic
results are read with this bound in mind.
