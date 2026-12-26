"""Proposed_Dynamic -- Algorithm 2, Dynamic Cancellation Recovery (Req 11).

Proposed_Dynamic is the research contribution's *local* recovery procedure. It
sits on top of Proposed_Static: at simulated time 0 the full static phase forms
the initial rosters, and from then on a stream of cancellation and arrival
events is handled one at a time, each touching only the Games that could be
affected -- never reshuffling every roster (Req 11, P12/P13).

Two things live in this module:

1. The public :data:`match` callable. The dynamic-ablation ids
   ``"Proposed-no_recovery"`` and ``"Proposed-no_churn_penalty"`` resolve here
   through the registry, but their *static* phase is identical to
   Proposed_Static (design "Proposed_Dynamic"): the dynamic ablation changes
   only how events are handled, not the time-0 match. So :data:`match` simply
   reuses :func:`engine.methods.proposed_static._core` as its ``core`` and wraps
   it with :func:`engine.methods.base.make_match`. The static-ablation flags are
   not set for these ids, so the full static algorithm runs (Req 11.9, 11.10).

2. The :class:`ProposedDynamicHandler`, which implements the
   :class:`~engine.methods.dynamic_base.DynamicHandler` protocol
   (``handle(state, event) -> EventRecord``) following Algorithm 2. The Simulator
   builds the handler with :func:`make_dynamic_handler`, which maps the
   method-id suffix (``"Proposed-no_recovery"`` / ``"Proposed-no_churn_penalty"``)
   into the Config's ``ablation`` set -- exactly as the static-ablation ids carry
   their flag -- and then delegates to :func:`make_proposed_handler`, the single
   place that reads the two dynamic ablation flags from ``config.ablation``:

   - ``no_recovery`` (Req 11.10): a cancellation removes only the cancelling
     Player with no replacement search; arrival events are still handled
     normally (they run the recovery and fill of criterion 5), so a pending
     Game can still be recovered on a later arrival.
   - ``no_churn_penalty`` (Req 11.9): the churn weight γ is forced to 0 in the
     candidate score; every other Config value is unchanged.

Algorithm 2 (design "Proposed_Dynamic", Req 11.1-11.13)::

    on cancel(i, t):
      if i unknown or holds no game with s_j > t: reject, log reason      (11.12)
      x0 <- x;  j <- i's game with s_j > t (each handled in id order); remove (i,j)
      if n_j >= L_j: churn = reassignments = 0; return                     (11.2)
      Cand <- { p != i : (p,j) in E, p not on j, p arrived by t, p not ineligible, and either
                (a) p holds no game overlapping j, or
                (b) p holds exactly one game k overlapping j, with s_k > t and n_k - 1 >= L_k }
                (a holder of two or more overlapping games is excluded)                (11.3, D30)
      if not no_recovery:
        score(p) = (1 - c_pj) - gamma                   case (a): p joins j, leaves nothing
                 = (1 - c_pj) - (1 - c_pk) - gamma*2    case (b): p moves from k
        add p by (-score, player_id) until n_j >= L_j or Cand empty;
        recompute Cand after each move (donor k must stay n_k >= L_k)      (11.4)
      if n_j < L_j: keep remaining players in x; D <- D union {j}          (11.11)

    on arrive_player(p,t) / arrive_game(g,t):
      scope <- games with s_j > t sharing an edge with the new entity (+ D)
      recover games in scope below L_j, then fill open scope slots by
      (c, player_id);  any game in D reaching L_j: record recovered_at_s=t (11.5)

Locality and feasibility. Only Game ``j`` and the Games that donated Players may
differ from x0 (Req 11.4); for an arrival only in-scope Games change (Req 11.5).
Every move preserves the Eligible_Edge, capacity (n_j <= U_j), overlap
(a Player never holds two Overlapping_Games), and donor-game viability
(n_k >= L_k) invariants, so the Evaluator reports zero Constraint_Violations for
the result (Req 11.7).

Determinism. There is no randomness; every ordering (candidate score ties, the
pending set, the scope, fills) breaks by ascending identifier, so two runs on
the same Instance, Config, x0, and event sequence give identical assignments and
identical per-event records (Req 11.13).

Churn / reassignments. Reported per :class:`~engine.events.EventRecord` using the
Glossary definitions (Req 6.8): Churn counts Players (excluding the cancelling
Player) whose set of held Games changed between x0 and the post-event assignment;
reassignments is the subset that moved between Games or moved into a Game from
unassigned (an added or moved Player), i.e. Churn minus Players who were only
removed. The ``recovered_at_s`` field is set when a Game that had fallen below
L_j first returns to n_j >= L_j (Req 6.6, 11.6).

Only the standard library, NumPy, and engine internals are used (Req 1.2).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional

import numpy as np

from engine.events import Event, EventRecord, displacement_counts
from engine.methods.base import make_match
from engine.methods.dynamic_base import DynamicState
from engine.methods.proposed_static import _core as _static_core

__all__ = [
    "match",
    "ProposedDynamicHandler",
    "make_proposed_handler",
    "make_dynamic_handler",
    "ablation_from_method_id",
    "DYNAMIC_FLAGS",
    "VARIANT_FLAGS",
]

# The two dynamic ablation flags read from ``config.ablation`` (design
# "Proposed_Dynamic", Req 11.9, 11.10). They never affect the static phase.
DYNAMIC_FLAGS: frozenset[str] = frozenset({"no_recovery", "no_churn_penalty", "no_arrival_repair"})

# The three cancellation-step variants (V3.A17, decision D29). Each is selected
# through ``config.ablation`` the same way the dynamic ablation flags are: the
# method-id suffix maps to one flag, and :func:`make_proposed_handler` reads it.
# At most one variant flag may be set. ``"ner"`` and ``"gr"`` use only case (a)
# candidates, ordered by distance d or Edge_Cost c. ``"blr"`` searches change
# sets of at most ``BLR_MAX_CHANGES`` over the top ``BLR_TOP`` candidates.
VARIANT_FLAGS: frozenset[str] = frozenset({"ner", "gr", "blr"})
_VARIANT_SUFFIX_FLAG: dict[str, str] = {"NER": "ner", "GR": "gr", "BLR": "blr"}
BLR_TOP: int = 10
BLR_MAX_CHANGES: int = 2

# Flag value of the unmodified Algorithm 2 rule (no variant flag set).
_RULE_PROPOSED = "proposed"
# Variant rules whose candidate list holds only case (a) candidates (V3.A17).
_CASE_A_ONLY_RULES: frozenset[str] = frozenset({"ner", "gr"})


# ---------------------------------------------------------------------------
# Public match callable: full Proposed_Static static phase (Req 11.9, 11.10)
# ---------------------------------------------------------------------------
def _core(inst, graph):
    """Run the full Proposed_Static static phase for the time-0 match.

    The dynamic-ablation ids reuse Proposed_Static unchanged for their time-0
    match; the ablation affects only event handling (design "Proposed_Dynamic").
    No static ablation flag is set here, so Algorithm 1 runs in full. The handler
    for the dynamic phase is built separately by :func:`make_proposed_handler`
    from the same Config.
    """
    return _static_core(inst, graph)


_core.method_id = "Proposed"  # type: ignore[attr-defined]

# The public Method callable (Req 1.1, 1.4); registry resolves
# "Proposed-no_recovery" and "Proposed-no_churn_penalty" to this.
match = make_match(_core)


# ---------------------------------------------------------------------------
# Helpers shared by the handler
# ---------------------------------------------------------------------------
def _index_of_sorted(ids: tuple[str, ...], value: str) -> Optional[int]:
    """Return the index of ``value`` in the sorted id tuple ``ids`` or ``None``.

    ``ids`` (the graph's ``player_ids`` / ``game_ids``) is sorted ascending, so a
    binary search locates the id; a missing id returns ``None``.
    """
    pos = int(np.searchsorted(np.asarray(ids, dtype=object), value, side="left"))
    if pos < len(ids) and ids[pos] == value:
        return pos
    return None


def _blr_change_sets(pool_size: int):
    """Yield every BLR change set as a tuple of pool indices (V3.A17).

    Sets have 1 to ``BLR_MAX_CHANGES`` distinct indices, so no candidate Player
    appears twice in one set. Candidate Players are unique in the pool, so an
    index is a Player.
    """
    for size in range(1, BLR_MAX_CHANGES + 1):
        yield from combinations(range(pool_size), size)


# ---------------------------------------------------------------------------
# The Proposed_Dynamic handler (Algorithm 2)
# ---------------------------------------------------------------------------
@dataclass
class ProposedDynamicHandler:
    """Dynamic event handler implementing Algorithm 2 (Req 11.1-11.13).

    ``gamma`` is the churn weight from the Config (0 under ``no_churn_penalty``,
    Req 11.9); ``no_recovery`` disables the replacement search on cancellations
    (Req 11.10). ``pending`` is the set D of Games that have dropped below L_j and
    are awaiting recovery; it persists across events for one run so a Game can be
    retried on each later arrival before its kickoff (Req 11.11).
    """

    gamma: float
    no_recovery: bool
    # Arrival repair off (D40 control): an arrival runs no recovery and no fill.
    no_arrival_repair: bool = False
    # Set D: Games below L_j awaiting recovery (Req 11.11). Game id -> the
    # Engine_Time of the cancellation that first took it below L_j, used to leave
    # it on D until an arrival recovers it.
    pending: dict[str, int] = field(default_factory=dict)
    # Recovery rule (V3.A17): "proposed" (Algorithm 2), "ner", "gr", or "blr".
    # Set only by make_proposed_handler from the variant flag in config.ablation.
    rule: str = _RULE_PROPOSED
    # V3.A25 (a): True once _candidates lists a case (b) candidate during the current
    # event. handle() resets it, and the EventRecord copies it. No recovery decision
    # reads it.
    _donor_seen: bool = field(default=False, init=False, repr=False, compare=False)

    # -- public entry point ---------------------------------------------
    def handle(self, state: DynamicState, event: Event) -> EventRecord:
        """Dispatch ``event`` to the cancellation or arrival routine (Req 11)."""
        self._donor_seen = False
        if event.kind == "cancel":
            return self._handle_cancel(state, event)
        # arrive_player / arrive_game share the arrival routine (Req 11.5).
        return self._handle_arrival(state, event)

    # -- per-game lower bound -------------------------------------------
    @staticmethod
    def _lower(state: DynamicState, gid: str) -> int:
        """Return L_j for Game ``gid`` from the Instance."""
        for g in state.instance.games:
            if g.id == gid:
                return int(g.min_players)
        return 0

    # -- overlap test ---------------------------------------------------
    @staticmethod
    def _overlaps(state: DynamicState, a: str, b: str) -> bool:
        """True iff Games ``a`` and ``b`` are Overlapping_Games (Req 4.5)."""
        if a == b:
            return False
        for pair in state.graph.overlap_pairs:
            if a in pair and b in pair:
                return True
        return False

    def _player_has_overlap(self, state: DynamicState, pid: str, gid: str) -> bool:
        """True iff ``pid`` already holds a Game overlapping ``gid`` (Req 11.3)."""
        return any(self._overlaps(state, gid, k) for k in state.games_of_player(pid))

    # -- edge cost ------------------------------------------------------
    @staticmethod
    def _edge_cost(state: DynamicState, pid: str, gid: str) -> Optional[float]:
        """Return the Edge_Cost c for pair ``(pid, gid)`` or ``None`` if no edge.

        Read from the graph's ``c`` array (the single source of edge values,
        Req 3.10), never recomputed.
        """
        idx = state.graph.lookup(pid, gid)
        if idx is None:
            return None
        return float(state.graph.c[idx])

    @staticmethod
    def _edge_distance(state: DynamicState, pid: str, gid: str) -> Optional[float]:
        """Return the Haversine_Distance d in miles for ``(pid, gid)`` or ``None``.

        Read from the graph's ``d`` array (Req 3.10), as :meth:`_edge_cost` reads
        ``c``. Used only by the NER variant (V3.A17).
        """
        idx = state.graph.lookup(pid, gid)
        if idx is None:
            return None
        return float(state.graph.d[idx])

    # -- churn / reassignment accounting --------------------------------
    @staticmethod
    def _churn_counts(
        before: set[tuple[str, str]],
        after: set[tuple[str, str]],
        exclude: Optional[str],
    ) -> tuple[int, int]:
        """Return (churn, reassignments) between two assignments (Req 6.8).

        Churn counts Players (excluding ``exclude``, the cancelling Player) whose
        set of held Games changed; reassignments is the subset that gained or
        changed a Game (added or moved), i.e. every churned Player that holds at
        least one Game after the event that they did not hold before. A Player
        who was only removed from Games counts toward churn but not
        reassignments (Glossary, Req 6.8).
        """
        churn, reassignments, _recruits = displacement_counts(before, after, exclude)
        return churn, reassignments

    # ------------------------------------------------------------------
    # Cancellation (Req 11.1-11.4, 11.11, 11.12)
    # ------------------------------------------------------------------
    def _handle_cancel(self, state: DynamicState, event: Event) -> EventRecord:
        """Handle a cancellation per Algorithm 2 (Req 11.1-11.4, 11.11, 11.12)."""
        pid = event.entity_id
        t = event.time_s

        known = _index_of_sorted(state.graph.player_ids, pid) is not None
        held = state.games_of_player(pid)
        # Games the player holds whose kickoff is still ahead (Req 11.1).
        future = sorted(g for g in held if state.kickoff_s(g) > t)

        if not known or not future:
            # Unknown player or a player holding no later Game: reject (11.12).
            state.ineligible.add(pid)
            reason = "unknown player" if not known else "player holds no future game"
            return EventRecord(
                event=event,
                accepted=False,
                reason=reason,
                added=frozenset(),
                removed=frozenset(),
                affected_game=None,
                n_before=None,
                n_after=None,
                n_end=None,
                churn=0,
                reassignments=0,
                recovered_at_s=None,
            )

        x0 = set(state.assignment)
        # v3 (Req 11.1): every future Game the Player held is affected. Each is
        # handled in ascending Game id order, and the Player leaves all of them.
        n_before_by_game = {g: state.roster_size(g) for g in future}
        removed: set[tuple[str, str]] = {(pid, g) for g in future}
        state.assignment -= removed
        state.ineligible.add(pid)

        added: set[tuple[str, str]] = set()
        per_game: list[tuple[str, int, int, int, Optional[int]]] = []
        for affected in future:
            lower = self._lower(state, affected)
            n_after = state.roster_size(affected)
            if n_after >= lower:
                # Still viable: no recovery and no churn for this Game (Req 11.2).
                self.pending.pop(affected, None)
                per_game.append(
                    (affected, n_before_by_game[affected], n_after, n_after, None)
                )
                continue

            # Below L_j: local recovery unless the recovery ablation is set
            # (Req 11.3, 11.4, 11.10). Donor Games must have kickoff after t.
            if not self.no_recovery:
                moved_added, moved_removed = self._recover_game(
                    state, affected, cancelling=pid, t=t
                )
                added |= moved_added
                removed |= moved_removed

            n_end = state.roster_size(affected)
            recovered_at_s: Optional[int] = None
            if n_end >= lower:
                # Recovery restored viability within this same event (Req 11.6).
                recovered_at_s = t
                self.pending.pop(affected, None)
            else:
                # Unrecoverable now: retry on later arrivals before kickoff (11.11).
                self.pending[affected] = t
            per_game.append(
                (affected, n_before_by_game[affected], n_after, n_end, recovered_at_s)
            )

        after = set(state.assignment)
        churn, reassignments = self._churn_counts(x0, after, exclude=pid)
        first_gid, first_nb, first_na, first_ne, first_rta = per_game[0]
        return EventRecord(
            event=event,
            accepted=True,
            reason=None,
            added=frozenset(added),
            removed=frozenset(removed),
            affected_game=first_gid,
            n_before=first_nb,
            n_after=first_na,
            n_end=first_ne,
            churn=churn,
            reassignments=reassignments,
            recovered_at_s=first_rta,
            per_game=tuple(per_game),
            donor_candidate=self._donor_seen,
        )

    # ------------------------------------------------------------------
    # Candidate procedure shared by recovery and arrival (Req 11.3, 11.4)
    # ------------------------------------------------------------------
    def _rule_for(self, cancelling: Optional[str]) -> str:
        """Return the recovery rule for this step (V3.A17).

        The variant rule applies only to the cancellation step, where
        ``cancelling`` names the cancelling Player. Arrivals call recovery with
        ``cancelling=None`` and always use the Proposed rule, so arrival handling
        and the pending set are shared with Proposed.
        """
        return self.rule if cancelling is not None else _RULE_PROPOSED

    def _candidates(
        self,
        state: DynamicState,
        gid: str,
        cancelling: Optional[str],
        t: int,
    ) -> list[tuple[float, str, Optional[str]]]:
        """Build the candidate set for recovering Game ``gid`` (Req 11.3, D30).

        A candidate Player ``p`` qualifies iff: ``p`` is not the cancelling
        Player, has arrived by the event time ``t`` (v3 A28: a Player who arrives
        later is never a candidate), has an Eligible_Edge to ``gid``, is not
        already on ``gid``, is not ineligible, and falls in one of two cases by
        the Games ``p`` holds that overlap ``gid``:

        - case (a): ``p`` holds no overlapping Game. ``p`` joins ``gid`` and
          leaves every Game it holds, so there is no donor.
        - case (b): ``p`` holds exactly one overlapping Game ``k``. ``p`` moves
          from ``k`` only if the donor rule holds: ``k`` has not kicked off
          (``s_k > t``, decision D6) and ``n_k - 1 >= L_k``. Any other Games ``p``
          holds stay unchanged.
        - ``p`` holding two or more overlapping Games is excluded.

        Each returned entry is ``(score, player_id, donor_game)`` with the
        Algorithm 2 score (higher is better): ``1 - c_pj - gamma`` for case (a),
        and ``(1 - c_pj) - (1 - c_pk) - 2*gamma`` for case (b). ``donor_game`` is
        ``None`` for case (a) or the overlapping Game ``k`` for case (b). The list
        is sorted by ``(-score, player_id)`` so the caller consumes it in order.
        """
        gidx = _index_of_sorted(state.graph.game_ids, gid)
        if gidx is None:
            return []
        rule = self._rule_for(cancelling)

        # Per candidate Player: (c_pj, d_pj) read from the edge arrays (Req 3.10).
        edge_by_player: dict[str, tuple[float, float]] = {}
        for e in state.graph.edges_of_game(gidx):
            e = int(e)
            cand_pid = state.graph.player_ids[int(state.graph.pi[e])]
            edge_by_player[cand_pid] = (float(state.graph.c[e]), float(state.graph.d[e]))

        out: list[tuple[float, str, Optional[str]]] = []
        for cand_pid, (c_pj, d_pj) in edge_by_player.items():
            if cand_pid == cancelling:
                continue
            # v3 A28 (Req 11.3, 11.14): a Player who has not arrived by t is never
            # a candidate. Initial Players arrive at 0, so they always pass.
            if state.arrival_of(cand_pid) > t:
                continue
            if cand_pid in state.ineligible:
                continue
            held = state.games_of_player(cand_pid)
            if gid in held:
                continue
            # D30 (V3.A16): classify the candidate by its overlapping Games only.
            # Holding none is case (a); holding exactly one is case (b); holding
            # two or more is excluded. Non-overlapping Games are never touched.
            overlapping = [k for k in held if self._overlaps(state, gid, k)]
            if len(overlapping) >= 2:
                continue

            if rule in _CASE_A_ONLY_RULES:
                # V3.A17 (NER, GR): only case (a) candidates, which have no donor.
                # The list is ordered by (-score, player_id), so the score is the
                # negated sort key: -d for NER, -c for GR (smallest key first).
                if overlapping:
                    continue
                key = d_pj if rule == "ner" else c_pj
                out.append((-key, cand_pid, None))
                continue

            donor: Optional[str] = None
            if overlapping:
                donor = overlapping[0]
                # v3 (decision D6): a donor Game that has kicked off is never changed.
                if state.kickoff_s(donor) <= t:
                    continue
                # Donor viability: n_k - 1 >= L_k (Req 11.3).
                if state.roster_size(donor) - 1 < self._lower(state, donor):
                    continue

            if donor is None:
                score = (1.0 - c_pj) - self.gamma
            else:
                c_pk = self._edge_cost(state, cand_pid, donor)
                # Donor edge always exists (the player holds it via an edge).
                c_pk = 0.0 if c_pk is None else c_pk
                score = (1.0 - c_pj) - (1.0 - c_pk) - 2.0 * self.gamma
            out.append((score, cand_pid, donor))

        # V3.A25 (a): record that this event had a donor candidate (case (b)).
        if any(donor is not None for _score, _pid, donor in out):
            self._donor_seen = True
        out.sort(key=lambda rec: (-rec[0], rec[1]))
        return out

    def _recover_game(
        self,
        state: DynamicState,
        gid: str,
        cancelling: Optional[str],
        t: int,
    ) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
        """Add candidates to Game ``gid`` until n_j >= L_j or none remain (Req 11.4).

        Candidates are consumed in ``(-score, player_id)`` order with the set
        recomputed after each move so a donor Game that would fall below L_k is
        never used (Req 11.3, 11.4). A chosen candidate who holds a donor Game is
        moved (removed from the donor, added to ``gid``); a case (a) candidate,
        who holds no overlapping Game, is added and leaves nothing (D30). Returns
        the ``(added, removed)`` pair sets, so the caller can report them in the
        EventRecord.
        """
        if self._rule_for(cancelling) == "blr":
            return self._recover_game_blr(state, gid, cancelling, t)

        lower = self._lower(state, gid)
        cap = state.capacity(gid)
        added: set[tuple[str, str]] = set()
        removed: set[tuple[str, str]] = set()

        while state.roster_size(gid) < lower:
            cands = self._candidates(state, gid, cancelling, t)
            if not cands:
                break
            _score, cand_pid, donor = cands[0]
            if state.roster_size(gid) >= cap:
                break  # defensive: never exceed U_j (Req 11.7)
            if donor is not None:
                state.assignment.discard((cand_pid, donor))
                removed.add((cand_pid, donor))
            state.assignment.add((cand_pid, gid))
            added.add((cand_pid, gid))

        return added, removed

    def _donors_stay_viable(
        self,
        state: DynamicState,
        moves: list[tuple[float, str, Optional[str]]],
    ) -> bool:
        """True iff every donor Game touched by ``moves`` keeps n_k >= L_k jointly.

        Moves are counted per donor, so two Players leaving the same donor are
        tested together (Req 11.3, 11.4, V3.A17).
        """
        taken: dict[str, int] = {}
        for _score, _pid, donor in moves:
            if donor is not None:
                taken[donor] = taken.get(donor, 0) + 1
        return all(
            state.roster_size(k) - n >= self._lower(state, k) for k, n in taken.items()
        )

    def _recover_game_blr(
        self,
        state: DynamicState,
        gid: str,
        cancelling: Optional[str],
        t: int,
    ) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
        """Recover Game ``gid`` with the BLR joint search (V3.A17, D29).

        The candidates are the Algorithm 2 candidates (cases (a) and (b)), and the
        top ``BLR_TOP`` by score are kept. Every change set of 1 to
        ``BLR_MAX_CHANGES`` distinct candidates is tested. A set is feasible when
        it brings n_j to at least L_j without exceeding U_j, and every donor it
        touches stays at n_k >= L_k with all of its moves counted together. The
        best feasible set has the fewest changes, then the largest sum of scores,
        then the smallest sorted player ids. The set is applied as a whole, so no
        partial change remains. When no set is feasible, nothing changes and the
        caller adds ``gid`` to the pending set (Req 11.11).
        """
        lower = self._lower(state, gid)
        cap = state.capacity(gid)
        n_j = state.roster_size(gid)
        pool = self._candidates(state, gid, cancelling, t)[:BLR_TOP]

        best: Optional[tuple[tuple, tuple[int, ...]]] = None
        for members in _blr_change_sets(len(pool)):
            size = len(members)
            if not (lower <= n_j + size <= cap):
                continue
            moves = [pool[i] for i in members]
            if not self._donors_stay_viable(state, moves):
                continue
            total = sum(score for score, _pid, _donor in moves)
            key = (size, -total, tuple(sorted(pid for _s, pid, _d in moves)))
            if best is None or key < best[0]:
                best = (key, members)

        added: set[tuple[str, str]] = set()
        removed: set[tuple[str, str]] = set()
        if best is None:
            return added, removed
        for i in best[1]:
            _score, pid, donor = pool[i]
            if donor is not None:
                state.assignment.discard((pid, donor))
                removed.add((pid, donor))
            state.assignment.add((pid, gid))
            added.add((pid, gid))
        return added, removed

    # ------------------------------------------------------------------
    # Arrival (Req 11.5, 11.11)
    # ------------------------------------------------------------------
    def _handle_arrival(self, state: DynamicState, event: Event) -> EventRecord:
        """Handle an arriving Player or Game per Algorithm 2 (Req 11.5, 11.11).

        The scope is every Game with kickoff s_j > t that shares an Eligible_Edge
        with the arriving entity, together with the pending set D (Games awaiting
        recovery, Req 11.11). Games in scope below L_j are recovered first (the
        same candidate procedure as a cancellation, now able to use the newly
        arrived Player as a candidate), then open slots in scope are filled by
        ``(c, player_id)``. Any pending Game that reaches L_j is recorded with
        ``recovered_at_s = t`` and dropped from D (Req 11.5, 11.6).
        """
        if self.no_arrival_repair:
            # D40 control: arrival repair is off, so an arrival changes nothing.
            return EventRecord(
                event=event, accepted=True, reason=None, added=frozenset(), removed=frozenset(),
                affected_game=None, n_before=None, n_after=None, n_end=None, churn=0,
                reassignments=0, recovered_at_s=None, donor_candidate=self._donor_seen,
            )
        t = event.time_s
        x0 = set(state.assignment)

        scope = self._arrival_scope(state, event)
        added: set[tuple[str, str]] = set()
        removed: set[tuple[str, str]] = set()
        recovered_any = False

        # (a) Recover in-scope Games below L_j (Req 11.5). Process by ascending id
        # for determinism (Req 11.13).
        for gid in sorted(scope):
            if state.kickoff_s(gid) <= t:
                continue
            lower = self._lower(state, gid)
            if state.roster_size(gid) >= lower:
                continue
            # The recovery ablation disables the replacement search only on
            # cancellations; arrivals are handled normally, so recovery runs here
            # even under no_recovery (Req 11.10, criterion 5).
            g_added, g_removed = self._recover_game(state, gid, cancelling=None, t=t)
            added |= g_added
            removed |= g_removed
            if state.roster_size(gid) >= lower and gid in self.pending:
                self.pending.pop(gid, None)
                recovered_any = True

        # Churn/reassignments measure recovery DISPLACEMENT only (Req 6.8):
        # Players moved by the recovery search relative to x0. The open-slot fill
        # in step (b) back-fills under-capacity formed Games with inflow and is
        # NOT a reassignment of existing Players, so it must be excluded from the
        # churn delta. Snapshot here, before the fill, so churn reflects recovery
        # alone (fixes the arrival-fill-counted-as-churn defect).
        after_recovery = set(state.assignment)
        churn, reassignments = self._churn_counts(x0, after_recovery, exclude=None)

        # (b) Fill open slots in scope by (c, player_id) (Req 11.5). This also
        # lets the arriving Player (an unassigned candidate) join a formed Game.
        # Fills are not counted toward churn (snapshot already taken above).
        self._fill_scope(state, scope, t, added)

        # Any pending Game that is now viable is recovered at t (Req 11.6).
        for gid in list(self.pending):
            if state.kickoff_s(gid) <= t:
                continue
            if state.roster_size(gid) >= self._lower(state, gid):
                self.pending.pop(gid, None)
                recovered_any = True

        return EventRecord(
            event=event,
            accepted=True,
            reason=None,
            added=frozenset(added),
            removed=frozenset(removed),
            affected_game=None,
            n_before=None,
            n_after=None,
            n_end=None,
            churn=churn,
            reassignments=reassignments,
            recovered_at_s=t if recovered_any else None,
            donor_candidate=self._donor_seen,
        )

    def _arrival_scope(self, state: DynamicState, event: Event) -> set[str]:
        """Return the in-scope Game ids for an arrival (Req 11.5, 11.11).

        For ``arrive_player`` the entity shares an edge with a Game iff there is
        an Eligible_Edge between the Player and that Game; for ``arrive_game`` the
        new Game is itself in scope (plus any Game, but only the new Game shares
        the arriving entity directly). The pending set D is always added so a
        previously unrecoverable Game is retried (Req 11.11). Only Games with
        kickoff s_j > t are kept.
        """
        t = event.time_s
        scope: set[str] = set()

        if event.kind == "arrive_player":
            i = _index_of_sorted(state.graph.player_ids, event.entity_id)
            if i is not None:
                block = state.graph.edges_of_player(i)
                for e in range(block.start, block.stop):
                    scope.add(state.graph.game_ids[int(state.graph.gj[e])])
        elif event.kind == "arrive_game":
            if _index_of_sorted(state.graph.game_ids, event.entity_id) is not None:
                scope.add(event.entity_id)

        # Add the pending set D for retry (Req 11.11).
        scope |= set(self.pending)

        return {gid for gid in scope if state.kickoff_s(gid) > t}

    def _fill_scope(
        self,
        state: DynamicState,
        scope: set[str],
        t: int,
        added: set[tuple[str, str]],
    ) -> None:
        """Fill open slots of formed in-scope Games by (c, player_id) (Req 11.5).

        An open slot of Game ``gid`` (n_j < U_j, formed with n_j >= L_j) is filled
        by the lowest-Edge_Cost eligible Player who has arrived by ``t``, is not
        ineligible, and holds no overlapping Game; ties by ascending Player id.
        Only Games in ``scope`` with kickoff ahead of ``t`` are touched, so
        locality holds (Req 11.5).
        """
        for gid in sorted(scope):
            if state.kickoff_s(gid) <= t:
                continue
            lower = self._lower(state, gid)
            cap = state.capacity(gid)
            if state.roster_size(gid) < lower:
                continue  # not formed -> not filled toward U_j
            gidx = _index_of_sorted(state.graph.game_ids, gid)
            if gidx is None:
                continue
            # Candidate edges into this game, as (c, player_id), ascending.
            edge_list: list[tuple[float, str]] = []
            for e in state.graph.edges_of_game(gidx):
                e = int(e)
                cand_pid = state.graph.player_ids[int(state.graph.pi[e])]
                edge_list.append((float(state.graph.c[e]), cand_pid))
            edge_list.sort(key=lambda rec: (rec[0], rec[1]))
            for _c, cand_pid in edge_list:
                if state.roster_size(gid) >= cap:
                    break
                # v3 A28 (Req 11.5, 11.14): skip a Player who has not arrived by t.
                if state.arrival_of(cand_pid) > t:
                    continue
                if cand_pid in state.ineligible:
                    continue
                held = state.games_of_player(cand_pid)
                if gid in held:
                    continue
                if self._player_has_overlap(state, cand_pid, gid):
                    continue
                state.assignment.add((cand_pid, gid))
                added.add((cand_pid, gid))


def make_proposed_handler(config) -> ProposedDynamicHandler:
    """Build the Proposed_Dynamic handler from ``config`` (Req 11.9, 11.10).

    Reads the two dynamic ablation flags from ``config.ablation``:
    ``no_churn_penalty`` forces γ = 0 (Req 11.9); ``no_recovery`` disables the
    cancellation replacement search (Req 11.10). Every other Config value is left
    unchanged. The static-ablation flags are irrelevant here -- the static phase
    is run by :data:`match` / Proposed_Static, not by this handler.
    """
    no_churn = "no_churn_penalty" in config.ablation
    no_recovery = "no_recovery" in config.ablation
    no_arrival_repair = "no_arrival_repair" in config.ablation
    gamma = 0.0 if no_churn else float(config.gamma)

    variants = sorted(f for f in VARIANT_FLAGS if f in config.ablation)
    if len(variants) > 1:
        raise ValueError(
            f"at most one cancellation variant flag may be set; got: {', '.join(variants)}"
        )
    rule = variants[0] if variants else _RULE_PROPOSED
    return ProposedDynamicHandler(
        gamma=gamma, no_recovery=no_recovery, rule=rule, no_arrival_repair=no_arrival_repair
    )


def ablation_from_method_id(method_id: str) -> Optional[str]:
    """Return the dynamic ablation or variant flag named by ``method_id``, or None.

    Mirrors how the static-ablation ids carry their flag (``"Proposed-no_distance"``
    etc., read from ``config.ablation``): the id ``"Proposed-no_recovery"`` names
    the ``no_recovery`` flag, ``"Proposed-no_churn_penalty"`` names
    ``no_churn_penalty`` (Req 11.9, 11.10), and the cancellation variants
    ``"Proposed-NER"``, ``"Proposed-GR"`` and ``"Proposed-BLR"`` name the flags
    ``ner``, ``gr`` and ``blr`` (V3.A17). Plain ``"Proposed"`` names no flag. The
    suffix is validated against :data:`DYNAMIC_FLAGS` and the variant suffixes.

    Raises :class:`ValueError` for a ``"Proposed-"`` id whose suffix is neither a
    dynamic flag nor a variant suffix (e.g. a static-ablation id, which has no
    dynamic handler of its own), naming the id and the valid suffixes.
    """
    if method_id == "Proposed":
        return None
    if method_id.startswith("Proposed-"):
        suffix = method_id[len("Proposed-"):]
        if suffix in DYNAMIC_FLAGS:
            return suffix
        if suffix in _VARIANT_SUFFIX_FLAG:
            return _VARIANT_SUFFIX_FLAG[suffix]
        valid = sorted(DYNAMIC_FLAGS) + sorted(_VARIANT_SUFFIX_FLAG)
        raise ValueError(
            f"method id {method_id!r} is not a dynamic Proposed variant; "
            f"valid dynamic flags are: {', '.join(valid)}"
        )
    raise ValueError(
        f"method id {method_id!r} is not a Proposed_Dynamic method id"
    )


def make_dynamic_handler(method_id: str, config) -> ProposedDynamicHandler:
    """Build the Proposed_Dynamic handler for ``method_id`` from ``config``.

    This is the Simulator's entry point (design "Simulator"): it maps the
    method-id suffix into the Config's ``ablation`` set and then builds the
    handler from that single source of truth, exactly as the static-ablation ids
    carry their flag through ``config.ablation``. For ``"Proposed-no_recovery"``
    the ``no_recovery`` flag is unioned into ``config.ablation``; for
    ``"Proposed-no_churn_penalty"`` the ``no_churn_penalty`` flag is unioned;
    plain ``"Proposed"`` adds nothing. The resulting handler's flags therefore
    reflect both any flag already present in ``config.ablation`` and the one
    named by the id (Req 11.9, 11.10).

    The incoming ``config`` is never mutated (Req 1.7): a frozen copy with the
    augmented ``ablation`` is passed to :func:`make_proposed_handler`.
    """
    flag = ablation_from_method_id(method_id)
    if flag is not None and flag not in config.ablation:
        config = dataclasses.replace(config, ablation=config.ablation | {flag})
    return make_proposed_handler(config)
