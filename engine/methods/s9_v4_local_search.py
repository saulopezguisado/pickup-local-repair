"""S9 provisional V4_Local_Search candidate (R5, R6, R7, R12).

The candidate starts from the better of the unchanged V3_Proposed and
V3_B3_repair assignments under the Evaluator-computed lexicographic
Static_Objective, then applies deterministic, Evaluator-gated local search.

Every accepted plan is built on copied state and must have zero Evaluator
Constraint_Violations and a strictly better lexicographic key::

    (formed_count, quality)

Internal beam scores are used only to order/prune the beam.  They are never an
acceptance criterion.  There is no search-pass cap: a pass that accepts no
strict improvement terminates the search with
``search_stop_reason="completed_no_improvement"``.

Production source/macro choices are fixed by the R4 source-selection rule in
task 12 and recorded in ``PRODUCTION_SEARCH_SPEC``.  The selection is derived
from the complete development diagnostic's actual-start additive arms across
both primary sizes; subtractive diagnostics remain separate mechanism
evidence.  Donor-macro switches come only from the pre-registered pair-arm
minimum-synergy rule.  An explicitly unconfigured SearchSpec still raises
:class:`SearchSpecNotConfiguredError` rather than silently using all sources.

Only the standard library and engine internals are used here.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Optional, Sequence

from engine.eligibility import EligibilityGraph
from engine.evaluator import EvaluationResult, evaluate
from engine.methods import b3_repair, proposed_static
from engine.methods.base import make_match
from engine.methods.s9_sources import (
    MOVE_SOURCES,
    SOURCE_FREE,
    SOURCE_SURPLUS,
    SOURCE_UNFORMED,
    normalize_source_mask,
    source_mask_tuple,
)
from engine.model import Instance

__all__ = [
    # Constants
    "BEAM_WIDTH",
    "MAX_BACKFILLS_PER_TARGET_MOVE",
    "TIE_START",
    "SEARCH_STOP_REASON_COMPLETED",
    "DONOR_MACRO_SOURCES",
    "COMPONENT_NAMES",
    "COMPONENT_VARIANTS",
    "UNCONFIGURED_SEARCH_SPEC",
    "PRODUCTION_SEARCH_SPEC",
    "PRODUCTION_SEARCH_SPEC_PROVENANCE",
    "TEST_SEARCH_SPEC",
    # Errors / specs
    "SearchSpecNotConfiguredError",
    "CandidateNotConfiguredError",
    "UnconfiguredSearchSpecError",
    "SearchSpec",
    "spec_for_method",
    "apply_component_variant",
    "component_applicability",
    "component_status",
    "component_not_applicable_reasons",
    # Data containers
    "SearchState",
    "PlanResult",
    "ReferenceEvaluation",
    "SearchCounters",
    # Pseudocode-to-function map
    "evaluate_references",
    "select_better_start",
    "build_state",
    "formation_pass",
    "beam_fill_target",
    "donor_supported_moves",
    "unformed_rebuild",
    "quality_pass",
    "evaluate_plan",
    "commit_plan",
    "finalize",
    # Public entry points
    "run_search",
    "core",
    "core_with_spec",
    "match_with_spec",
    "match_for_method",
    "match",
    "match_no_compound",
    "match_no_donor_macro",
    "match_no_unformed_rebuild",
    "match_no_quality",
    "match_no_surplus",
    "test_match",
]


# ---------------------------------------------------------------------------
# Immutable search constants (design choices, not measured results)
# ---------------------------------------------------------------------------
BEAM_WIDTH = 8
MAX_BACKFILLS_PER_TARGET_MOVE = 1
TIE_START = "B3-repair"
SEARCH_STOP_REASON_COMPLETED = "completed_no_improvement"

#: Donor-supported backfill may use these source classes only.  The macro is
#: enabled per source by the R4 pair-arm synergy rule, not by this tuple.
DONOR_MACRO_SOURCES: tuple[str, ...] = (SOURCE_FREE, SOURCE_UNFORMED)

COMPONENT_NAMES: tuple[str, ...] = (
    "direct_source_fill",
    "donor_supported_fill",
    "unformed_rebuild",
    "quality_exchange",
    "surplus_source",
)

#: Registry suffix -> disabled component(s).  ``no_surplus`` additionally
#: disables donor_supported_fill because that macro requires the surplus source.
COMPONENT_VARIANTS: dict[str, tuple[str, ...]] = {
    "no_compound": ("donor_supported_fill", "unformed_rebuild"),
    "no_donor_macro": ("donor_supported_fill",),
    "no_unformed_rebuild": ("unformed_rebuild",),
    "no_quality": ("quality_exchange",),
    "no_surplus": ("surplus_source",),
}


class SearchSpecNotConfiguredError(RuntimeError):
    """Raised when a production SearchSpec has not been selected by R4."""


# Compatibility spellings for callers that name the refusal differently.
CandidateNotConfiguredError = SearchSpecNotConfiguredError
UnconfiguredSearchSpecError = SearchSpecNotConfiguredError


@dataclass(frozen=True)
class SearchSpec:
    """Immutable candidate search specification.

    ``source_mask=None`` and ``donor_macro_sources=None`` mean *unselected*.
    They are not empty sets: an empty source mask is a configured choice that
    disables every move source.  Production values remain ``None`` until task
    12 applies the R4 rule.
    """

    beam_width: int = BEAM_WIDTH
    source_mask: Optional[frozenset[str]] = None
    donor_macro_sources: Optional[frozenset[str]] = None
    enable_direct_source_fill: bool = True
    enable_donor_supported_fill: bool = True
    enable_unformed_rebuild: bool = True
    enable_quality_exchange: bool = True
    start_tie: str = TIE_START

    def __post_init__(self) -> None:
        if type(self.beam_width) is not int or self.beam_width < 1:
            raise ValueError("beam_width must be a positive integer")
        if self.source_mask is not None:
            object.__setattr__(
                self, "source_mask", normalize_source_mask(self.source_mask)
            )
        if self.donor_macro_sources is not None:
            macro_sources = frozenset(self.donor_macro_sources)
            unknown = macro_sources.difference(DONOR_MACRO_SOURCES)
            if unknown:
                raise ValueError(
                    "donor_macro_sources may contain only "
                    f"{DONOR_MACRO_SOURCES!r}; got {sorted(unknown)!r}"
                )
            object.__setattr__(self, "donor_macro_sources", macro_sources)
        if self.start_tie not in {"B3-repair", "Proposed"}:
            raise ValueError("start_tie must be 'B3-repair' or 'Proposed'")

    @property
    def is_configured(self) -> bool:
        """True only when both production choices have been made.

        A disabled donor macro does not need a donor-source selection.  A
        source mask is always required: an unconfigured candidate must never
        default to all sources.
        """
        if self.source_mask is None:
            return False
        if not self.enable_donor_supported_fill:
            return True
        return self.donor_macro_sources is not None

    @property
    def configured(self) -> bool:
        return self.is_configured


#: Explicit unconfigured value: an unconfigured SearchSpec still refuses to
#: run rather than silently defaulting to all sources.
UNCONFIGURED_SEARCH_SPEC = SearchSpec()

#: R4 task-12 selection provenance (complete development diagnostic
#: s9d-20261203T205410Z-7db67d211c, seeds 1300-1329):
#:
#: * actual-start additive enablement, ``mean(Add-s - Add-none) > 0`` at either
#:   primary size: free is enabled at both sizes (500x10: 0.070000,
#:   250x25: 0.049333); unformed and surplus are zero at both sizes;
#: * final source mask is the union of those per-size additive decisions:
#:   ``frozenset({"free"})``; subtractive diagnostics are not production
#:   source selections;
#: * pair-arm minimum synergy: free_surplus has synergy_min 0.003333 (500x10)
#:   and 0.001333 (250x25), unformed_surplus has 0.0 at both sizes.  The
#:   donor macro additionally requires surplus in the final source mask, so
#:   both donor-macro switches are disabled.
#:
#: Component switches leave the two Evaluator-gated safe operators enabled;
#: donor_supported_fill is disabled because no donor-macro source qualified.
PRODUCTION_SEARCH_SPEC = SearchSpec(
    beam_width=BEAM_WIDTH,
    source_mask=frozenset({SOURCE_FREE}),
    donor_macro_sources=frozenset(),
    enable_direct_source_fill=True,
    enable_donor_supported_fill=False,
    enable_unformed_rebuild=True,
    enable_quality_exchange=True,
    start_tie=TIE_START,
)

#: Canonical provenance used by the task-12 development log/report.
PRODUCTION_SEARCH_SPEC_PROVENANCE: dict[str, Any] = {
    "diagnostic_run_id": "s9d-20261203T205410Z-7db67d211c",
    "seed_range": [1300, 1329],
    "rule": (
        "actual-start additive marginal mean(Add-s - Add-none) > 0 at "
        "either primary size; union across 500x10 and 250x25; subtractive "
        "diagnostics kept separate"
    ),
    "additive_marginal": {
        "free": {"500x10": 0.07, "250x25": 0.04933333333333335},
        "unformed": {"500x10": 0.0, "250x25": 0.0},
        "surplus": {"500x10": 0.0, "250x25": 0.0},
    },
    "pair_synergy_min": {
        "free_surplus": {"500x10": 0.0033333333333333335, "250x25": 0.0013333333333333333},
        "unformed_surplus": {"500x10": 0.0, "250x25": 0.0},
    },
    "source_mask": ["free"],
    "donor_macro_sources": [],
    "donor_macro_switches": {"free": False, "unformed": False},
    "component_switches": {
        "direct_source_fill": True,
        "donor_supported_fill": False,
        "unformed_rebuild": True,
        "quality_exchange": True,
    },
}

#: Deterministic all-components fixture used by tests and development
#: diagnostics.  It is not a production source selection.
TEST_SEARCH_SPEC = SearchSpec(
    beam_width=BEAM_WIDTH,
    source_mask=frozenset(MOVE_SOURCES),
    donor_macro_sources=frozenset(DONOR_MACRO_SOURCES),
    enable_direct_source_fill=True,
    enable_donor_supported_fill=True,
    enable_unformed_rebuild=True,
    enable_quality_exchange=True,
)
TEST_SPEC = TEST_SEARCH_SPEC


def _require_configured(spec: SearchSpec) -> SearchSpec:
    if not spec.is_configured:
        raise SearchSpecNotConfiguredError(
            "S9-V4-LS is provisional and has no production SearchSpec. "
            "Task 12 must apply the R4 source-mask and pair-synergy rules and "
            "record the selected immutable SearchSpec before this candidate "
            "may run; refusing to default to all sources."
        )
    return spec


def apply_component_variant(
    spec: SearchSpec, variant: str
) -> SearchSpec:
    """Return ``spec`` with exactly the named component effect applied.

    ``no_surplus`` removes surplus from the source mask and therefore also
    disables donor_supported_fill.  Other variants touch only their named
    component(s).  The input spec is never mutated.
    """
    name = str(variant)
    if name.startswith("S9-V4-LS-"):
        name = name[len("S9-V4-LS-") :]
    if name in {"", "full", "S9-V4-LS"}:
        return spec
    if name not in COMPONENT_VARIANTS:
        raise ValueError(f"unknown S9-V4-LS component variant: {variant!r}")

    disabled = set(COMPONENT_VARIANTS[name])
    changes: dict[str, Any] = {}
    if "donor_supported_fill" in disabled:
        changes["enable_donor_supported_fill"] = False
    if "unformed_rebuild" in disabled:
        changes["enable_unformed_rebuild"] = False
    if "quality_exchange" in disabled:
        changes["enable_quality_exchange"] = False
    if "surplus_source" in disabled:
        if spec.source_mask is not None:
            changes["source_mask"] = frozenset(
                source for source in spec.source_mask if source != SOURCE_SURPLUS
            )
        # Surplus removal necessarily disables the donor macro, which is
        # defined as a surplus donation after backfill.
        changes["enable_donor_supported_fill"] = False
        if spec.donor_macro_sources is not None:
            changes["donor_macro_sources"] = frozenset(
                spec.donor_macro_sources
            )
    return replace(spec, **changes)


def spec_for_method(
    method_id: str, base_spec: SearchSpec = PRODUCTION_SEARCH_SPEC
) -> SearchSpec:
    """Return the SearchSpec for a full or component-variant method id."""
    if method_id == "S9-V4-LS":
        return base_spec
    prefix = "S9-V4-LS-"
    if method_id.startswith(prefix):
        return apply_component_variant(base_spec, method_id[len(prefix) :])
    raise ValueError(f"not an S9-V4-LS method id: {method_id!r}")


def component_applicability(spec: SearchSpec) -> dict[str, bool]:
    """Return whether each switchable component is present and usable."""
    mask = spec.source_mask or frozenset()
    donor_sources = spec.donor_macro_sources or frozenset()
    return {
        "direct_source_fill": bool(
            spec.enable_direct_source_fill and mask
        ),
        "donor_supported_fill": bool(
            spec.enable_donor_supported_fill
            and SOURCE_SURPLUS in mask
            and bool(donor_sources.intersection(mask))
            and bool(donor_sources)
        ),
        "unformed_rebuild": bool(
            spec.enable_unformed_rebuild and mask
        ),
        "quality_exchange": bool(
            spec.enable_quality_exchange and mask
        ),
        "surplus_source": bool(SOURCE_SURPLUS in mask),
    }


def component_not_applicable_reasons(spec: SearchSpec) -> dict[str, str]:
    """Return a reason for every component that is absent/not applicable."""
    applicability = component_applicability(spec)
    reasons: dict[str, str] = {}
    for name, applicable in applicability.items():
        if applicable:
            continue
        if spec.source_mask is None:
            reasons[name] = "not_applicable: production source mask is unset"
        elif name == "donor_supported_fill":
            reasons[name] = (
                "not_applicable: requires surplus and a synergy-enabled "
                "free/unformed donor-macro source"
            )
        elif name == "surplus_source":
            reasons[name] = "not_applicable: surplus is not in the source mask"
        else:
            reasons[name] = f"not_applicable: {name} is disabled"
    return reasons


def component_status(spec: SearchSpec) -> dict[str, str]:
    """Return ``applicable``/``not_applicable`` per component."""
    return {
        name: ("applicable" if applicable else "not_applicable")
        for name, applicable in component_applicability(spec).items()
    }


# ---------------------------------------------------------------------------
# Immutable search state and results
# ---------------------------------------------------------------------------
@dataclass
class SearchState:
    """A copied assignment plus the plan that produced it.

    ``moves`` contains only the current plan's elementary moves, not the whole
    search history.  A free source is the empty string in signatures.
    """

    held: dict[str, set[str]]
    roster: dict[str, int]
    moves: tuple[tuple[str, str, str], ...] = ()
    move_classes: tuple[str, ...] = ()
    added_pairs: frozenset = frozenset()
    removed_pairs: frozenset = frozenset()

    def clone(self) -> "SearchState":
        return SearchState(
            held={pid: set(games) for pid, games in self.held.items()},
            roster=dict(self.roster),
            moves=tuple(self.moves),
            move_classes=tuple(self.move_classes),
            added_pairs=frozenset(self.added_pairs),
            removed_pairs=frozenset(self.removed_pairs),
        )

    @property
    def signature(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(sorted(self.moves))


@dataclass(frozen=True)
class ReferenceEvaluation:
    method: str
    raw: tuple[tuple[str, str], ...]
    evaluation: EvaluationResult


@dataclass
class PlanResult:
    accepted: bool
    state: Optional[SearchState] = None
    evaluation: Optional[EvaluationResult] = None
    target_game: str = ""
    neighborhood: str = ""
    neighborhood_rank: int = 0
    signature: tuple[tuple[str, str, str], ...] = ()
    moves: tuple[tuple[str, str, str], ...] = ()
    reason: str = ""

    @property
    def formed(self) -> int:
        return int(self.evaluation.static_obj[0]) if self.evaluation else -1

    @property
    def quality(self) -> float:
        return float(self.evaluation.static_obj[1]) if self.evaluation else float("-inf")


@dataclass
class SearchCounters:
    candidate_moves_evaluated: int = 0
    compound_plans_evaluated: int = 0
    tentative_fills: int = 0
    kept_moves: int = 0
    search_passes: int = 0
    search_stop_reason: str = SEARCH_STOP_REASON_COMPLETED
    source_mask: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_moves_evaluated": int(self.candidate_moves_evaluated),
            "compound_plans_evaluated": int(self.compound_plans_evaluated),
            "tentative_fills": int(self.tentative_fills),
            "kept_moves": int(self.kept_moves),
            "search_passes": int(self.search_passes),
            "search_stop_reason": self.search_stop_reason,
            "source_mask": tuple(self.source_mask),
        }


@dataclass(frozen=True)
class _Move:
    player_id: str
    source_game: Optional[str]
    target_game: str
    source_class: str
    kind: str

    @property
    def signature(self) -> tuple[str, str, str]:
        return (self.player_id, self.source_game or "", self.target_game)


@dataclass(frozen=True)
class _Macro:
    """Backfill q into donor h, then donate p from h to target."""

    backfill: _Move
    donation: _Move

    @property
    def signature(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(sorted((self.backfill.signature, self.donation.signature)))


# ---------------------------------------------------------------------------
# Basic graph/state helpers
# ---------------------------------------------------------------------------
def _game_bounds(inst: Instance) -> tuple[dict[str, int], dict[str, int]]:
    lo = {g.id: int(g.min_players) for g in inst.games}
    hi = {g.id: int(g.max_players) for g in inst.games}
    return lo, hi


def _eligible_by_game(
    graph: EligibilityGraph,
) -> dict[str, list[tuple[float, str]]]:
    eligible: dict[str, list[tuple[float, str]]] = {
        gid: [] for gid in graph.game_ids
    }
    for e in range(int(graph.pi.size)):
        pid = graph.player_ids[int(graph.pi[e])]
        gid = graph.game_ids[int(graph.gj[e])]
        eligible[gid].append((float(graph.c[e]), pid))
    for gid in eligible:
        eligible[gid].sort()
    return eligible


def _quality(graph: EligibilityGraph, pid: str, gid: str) -> float:
    idx = graph.lookup(pid, gid)
    if idx is None:  # pragma: no cover - callers only pass eligible pairs
        return 0.0
    return 1.0 - float(graph.c[idx])


def _raw_tuple(
    state: SearchState, graph: EligibilityGraph
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (pid, gid)
        for pid in graph.player_ids
        for gid in sorted(state.held.get(pid, ()))
    )


def _classify(roster: Mapping[str, int], gid: str, lo: Mapping[str, int], hi: Mapping[str, int]) -> str:
    n_j = int(roster[gid])
    if n_j > hi[gid]:
        return "over_capacity"
    if n_j < lo[gid]:
        return "not_formed"
    return "formed"


def _overlaps_any(
    target: str, others: Iterable[str], overlap_pairs: frozenset
) -> bool:
    return any(
        frozenset((target, other)) in overlap_pairs for other in others
    )


# ---------------------------------------------------------------------------
# Pseudocode map: evaluate_references / select_better_start / build_state
# ---------------------------------------------------------------------------
def evaluate_references(
    inst: Instance, graph: EligibilityGraph
) -> dict[str, ReferenceEvaluation]:
    """Run the unchanged reference cores and Evaluator-score both."""
    proposed_raw, _, _ = proposed_static._core(inst, graph)
    repair_raw, _, _ = b3_repair.core(inst, graph)
    proposed_tuple = tuple((pid, gid) for pid, gid in proposed_raw)
    repair_tuple = tuple((pid, gid) for pid, gid in repair_raw)
    return {
        "Proposed": ReferenceEvaluation(
            method="Proposed",
            raw=proposed_tuple,
            evaluation=evaluate(inst, graph, proposed_tuple),
        ),
        "B3-repair": ReferenceEvaluation(
            method="B3-repair",
            raw=repair_tuple,
            evaluation=evaluate(inst, graph, repair_tuple),
        ),
    }


def select_better_start(
    inst: Instance,
    graph: EligibilityGraph,
    references: Optional[Mapping[str, ReferenceEvaluation]] = None,
) -> tuple[tuple[tuple[str, str], ...], dict[str, ReferenceEvaluation]]:
    """Select the Evaluator-lexicographic better reference.

    Ties are resolved deterministically by ``start_tie`` (B3-repair in the
    pre-registered candidate).  The comparison uses only Final_Assignment
    Static_Objective values, never raw size or internal counters.
    """
    refs = dict(references) if references is not None else evaluate_references(inst, graph)
    proposed = refs["Proposed"]
    repair = refs["B3-repair"]
    proposed_key = tuple(proposed.evaluation.static_obj)
    repair_key = tuple(repair.evaluation.static_obj)
    tie = refs.get("tie_start", TIE_START)  # type: ignore[assignment]
    if repair_key > proposed_key:
        return repair.raw, refs
    if proposed_key > repair_key:
        return proposed.raw, refs
    if tie == "Proposed":
        return proposed.raw, refs
    return repair.raw, refs


def build_state(
    inst: Instance,
    graph: EligibilityGraph,
    raw: Iterable[Sequence[str]],
) -> SearchState:
    """Build the working assignment state from a Raw_Assignment."""
    held: dict[str, set[str]] = {pid: set() for pid in graph.player_ids}
    roster: dict[str, int] = {gid: 0 for gid in graph.game_ids}
    seen: set[tuple[str, str]] = set()
    for pid, gid in raw:
        pair = (str(pid), str(gid))
        if pair in seen:
            continue
        seen.add(pair)
        if pair[0] not in held or pair[1] not in roster:
            # References are valid; ignore defensively rather than corrupt
            # working counters.  The Evaluator remains the final authority.
            continue
        held[pair[0]].add(pair[1])
        roster[pair[1]] += 1
    return SearchState(held=held, roster=roster)


# ---------------------------------------------------------------------------
# Move generation and application (copied state only)
# ---------------------------------------------------------------------------
def _source_for_player(
    state: SearchState,
    pid: str,
    target: str,
    *,
    spec: SearchSpec,
    lo: Mapping[str, int],
    overlap_pairs: frozenset,
) -> Optional[tuple[Optional[str], str]]:
    """Return ``(source_game, source_class)`` for one player and target."""
    others = state.held.get(pid, set())
    if target in others:
        return None
    if not others:
        if SOURCE_FREE in (spec.source_mask or frozenset()):
            return None, SOURCE_FREE
        return None

    candidates = sorted(others, key=lambda h: (not (state.roster[h] < lo[h]), h))
    for source in candidates:
        if state.roster[source] < lo[source]:
            source_class = SOURCE_UNFORMED
        elif state.roster[source] - 1 >= lo[source]:
            source_class = SOURCE_SURPLUS
        else:
            # A formed donor at exactly L_j is protected.
            continue
        if source_class not in (spec.source_mask or frozenset()):
            continue
        if _overlaps_any(target, others - {source}, overlap_pairs):
            continue
        return source, source_class
    return None


def _direct_moves(
    state: SearchState,
    target: str,
    *,
    spec: SearchSpec,
    lo: Mapping[str, int],
    hi: Mapping[str, int],
    eligible: Mapping[str, Sequence[tuple[float, str]]],
    overlap_pairs: frozenset,
) -> list[_Move]:
    if not spec.enable_direct_source_fill:
        return []
    if state.roster[target] >= hi[target]:
        return []
    moves: list[_Move] = []
    for _cost, pid in eligible[target]:
        if state.roster[target] >= hi[target]:
            break
        if target in state.held.get(pid, ()):
            continue
        source = _source_for_player(
            state,
            pid,
            target,
            spec=spec,
            lo=lo,
            overlap_pairs=overlap_pairs,
        )
        if source is None:
            continue
        source_game, source_class = source
        moves.append(
            _Move(
                player_id=pid,
                source_game=source_game,
                target_game=target,
                source_class=source_class,
                kind="direct",
            )
        )
    return moves


def _donor_backfill_source(
    state: SearchState,
    pid: str,
    donor: str,
    *,
    spec: SearchSpec,
    lo: Mapping[str, int],
    overlap_pairs: frozenset,
) -> Optional[tuple[Optional[str], str]]:
    allowed = spec.donor_macro_sources or frozenset()
    source_mask = spec.source_mask or frozenset()
    others = state.held.get(pid, set())
    if donor in others:
        return None
    if not others:
        # The pair-arm synergy rule enables a macro for b only when b is in
        # the final source mask, so a free backfill requires both.
        if SOURCE_FREE in allowed and SOURCE_FREE in source_mask:
            return None, SOURCE_FREE
        return None
    candidates = sorted(others, key=lambda h: (not (state.roster[h] < lo[h]), h))
    for source in candidates:
        if state.roster[source] < lo[source]:
            source_class = SOURCE_UNFORMED
        elif state.roster[source] - 1 >= lo[source]:
            source_class = SOURCE_SURPLUS
        else:
            continue
        if source_class not in allowed or source_class not in source_mask:
            continue
        if _overlaps_any(donor, others - {source}, overlap_pairs):
            continue
        return source, source_class
    return None


def donor_supported_moves(
    inst: Instance,
    graph: EligibilityGraph,
    state: SearchState,
    target: str,
    spec: SearchSpec,
    *,
    counters: Optional[SearchCounters] = None,
) -> list[_Macro]:
    """Generate backfill-first donor-supported macro moves.

    A macro first adds a free/unformed player ``q`` to a formed donor ``h``
    with ``roster[h] < U_h``, then moves a different player ``p`` from ``h``
    to the target.  ``q`` may not come from the target.  After the backfill
    and donation ``roster[h] >= L_h``; at the instant of donation ``p`` is a
    surplus player.  At most one backfill is made per target move.
    """
    if not spec.enable_donor_supported_fill:
        return []
    if SOURCE_SURPLUS not in (spec.source_mask or frozenset()):
        return []
    if not spec.donor_macro_sources:
        return []
    lo, hi = _game_bounds(inst)
    if state.roster[target] >= hi[target]:
        return []

    macros: list[_Macro] = []
    for donor in graph.game_ids:
        if donor == target:
            continue
        if state.roster[donor] < lo[donor] or state.roster[donor] >= hi[donor]:
            continue
        for q in graph.player_ids:
            if target in state.held.get(q, ()):
                continue
            if graph.lookup(q, donor) is None:
                # The backfill must be an eligible player-game edge; an
                # infeasible macro is never a valid candidate plan.
                continue
            backfill_source = _donor_backfill_source(
                state,
                q,
                donor,
                spec=spec,
                lo=lo,
                overlap_pairs=graph.overlap_pairs,
            )
            if backfill_source is None:
                continue
            q_source, q_class = backfill_source
            # After backfill the donor has one more player; choose p from the
            # pre-backfill donor roster, so p is a genuine donor player.
            donor_players = sorted(
                pid
                for pid in graph.player_ids
                if donor in state.held.get(pid, ())
            )
            for p in donor_players:
                if p == q:
                    continue
                if target in state.held.get(p, ()):
                    continue
                if graph.lookup(p, target) is None:
                    continue
                if _overlaps_any(
                    target,
                    state.held.get(p, set()) - {donor},
                    graph.overlap_pairs,
                ):
                    continue
                # Backfill adds one before p leaves, so a donor at L remains
                # at L.  This explicit check protects every elementary step.
                if state.roster[donor] + 1 - 1 < lo[donor]:
                    continue
                macros.append(
                    _Macro(
                        backfill=_Move(
                            player_id=q,
                            source_game=q_source,
                            target_game=donor,
                            source_class=q_class,
                            kind="donor_backfill",
                        ),
                        donation=_Move(
                            player_id=p,
                            source_game=donor,
                            target_game=target,
                            source_class=SOURCE_SURPLUS,
                            kind="donor_donation",
                        ),
                    )
                )
    return macros


def _apply_elementary(
    state: SearchState,
    move: _Move,
    *,
    lo: Mapping[str, int],
    hi: Mapping[str, int],
    overlap_pairs: frozenset,
) -> Optional[SearchState]:
    """Apply one feasible elementary move to a copied state."""
    pid = move.player_id
    target = move.target_game
    source = move.source_game
    if target in state.held.get(pid, ()):
        return None
    if state.roster[target] >= hi[target]:
        return None

    new = state.clone()
    if source is not None:
        if source not in new.held.get(pid, ()):
            return None
        if new.roster[source] < lo[source]:
            source_class = SOURCE_UNFORMED
        elif new.roster[source] - 1 >= lo[source]:
            source_class = SOURCE_SURPLUS
        else:
            return None
        if source_class != move.source_class:
            return None
        if _overlaps_any(
            target, new.held[pid] - {source}, overlap_pairs
        ):
            return None
        new.held[pid].discard(source)
        new.roster[source] -= 1
        new.removed_pairs = frozenset(new.removed_pairs | {(pid, source)})
    new.held[pid].add(target)
    new.roster[target] += 1
    new.added_pairs = frozenset(new.added_pairs | {(pid, target)})
    new.moves = tuple(new.moves) + (move.signature,)
    new.move_classes = tuple(new.move_classes) + (move.source_class,)
    return new


def _apply_macro(
    state: SearchState,
    macro: _Macro,
    *,
    lo: Mapping[str, int],
    hi: Mapping[str, int],
    overlap_pairs: frozenset,
) -> Optional[SearchState]:
    after_backfill = _apply_elementary(
        state,
        macro.backfill,
        lo=lo,
        hi=hi,
        overlap_pairs=overlap_pairs,
    )
    if after_backfill is None:
        return None
    return _apply_elementary(
        after_backfill,
        macro.donation,
        lo=lo,
        hi=hi,
        overlap_pairs=overlap_pairs,
    )


def _quality_delta_estimate(
    state: SearchState,
    incumbent_final: frozenset,
    graph: EligibilityGraph,
) -> float:
    added = sum(
        _quality(graph, pid, gid) for pid, gid in state.added_pairs
    )
    removed = sum(
        _quality(graph, pid, gid)
        for pid, gid in state.removed_pairs
        if (pid, gid) in incumbent_final
    )
    return float(added - removed)


# ---------------------------------------------------------------------------
# Evaluator gate
# ---------------------------------------------------------------------------
def evaluate_plan(
    inst: Instance,
    graph: EligibilityGraph,
    plan: Any,
) -> EvaluationResult:
    """Evaluator-score a plan/state/raw assignment.

    The Evaluator is the only acceptance scorer.  Unknown ids or malformed
    plans raise from the Evaluator and are treated as an infeasible plan by
    the caller.
    """
    if isinstance(plan, SearchState):
        raw = _raw_tuple(plan, graph)
    elif isinstance(plan, PlanResult):
        if plan.state is None:
            raw = ()
        else:
            raw = _raw_tuple(plan.state, graph)
    else:
        raw = tuple((pid, gid) for pid, gid in plan)
    return evaluate(inst, graph, raw)


def _strictly_better(
    candidate: EvaluationResult, incumbent: EvaluationResult
) -> bool:
    cand = (int(candidate.static_obj[0]), float(candidate.static_obj[1]))
    inc = (int(incumbent.static_obj[0]), float(incumbent.static_obj[1]))
    return cand[0] > inc[0] or (cand[0] == inc[0] and cand[1] > inc[1])


def _plan_from_state(
    *,
    state: SearchState,
    evaluation: EvaluationResult,
    target: str,
    neighborhood: str,
    rank: int,
) -> PlanResult:
    return PlanResult(
        accepted=True,
        state=state,
        evaluation=evaluation,
        target_game=target,
        neighborhood=neighborhood,
        neighborhood_rank=rank,
        signature=state.signature,
        moves=tuple(state.moves),
    )


# ---------------------------------------------------------------------------
# Beam search / neighborhoods
# ---------------------------------------------------------------------------
def beam_fill_target(
    inst: Instance,
    graph: EligibilityGraph,
    state: SearchState,
    target: str,
    spec: SearchSpec,
    *,
    counters: Optional[SearchCounters] = None,
    allow_donor_macros: bool = False,
    initial_state: Optional[SearchState] = None,
    neighborhood: Optional[str] = None,
    neighborhood_rank: Optional[int] = None,
) -> list[PlanResult]:
    """Bounded deterministic beam search for one unformed target.

    States at one depth are deduplicated by ``(added_pairs, removed_pairs)``
    and ranked by remaining deficit, internal quality estimate, then canonical
    signature.  The internal estimate only prunes the beam; complete plans are
    returned for Evaluator-gated acceptance.

    ``initial_state`` is the copied state a compound neighborhood starts from
    (for example the cleared target of ``unformed_rebuild``).  Beam depth is
    the deficit of that actual start state, not of the pre-compound incumbent.
    ``neighborhood``/``neighborhood_rank`` name the calling neighborhood for
    the design's deterministic acceptance tie-break.
    """
    _require_configured(spec)
    counters = counters if counters is not None else SearchCounters()
    lo, hi = _game_bounds(inst)
    if _classify(state.roster, target, lo, hi) != "not_formed":
        return []

    counters.tentative_fills += 1
    start = (initial_state if initial_state is not None else state).clone()
    start.moves = tuple(start.moves)
    beam = [start]
    results: list[PlanResult] = []
    deficit = max(0, lo[target] - start.roster[target])
    if deficit == 0:
        return []
    plan_neighborhood = neighborhood or (
        "donor_supported_fill" if allow_donor_macros else "direct_source_fill"
    )
    plan_rank = (
        int(neighborhood_rank)
        if neighborhood_rank is not None
        else (1 if allow_donor_macros else 0)
    )

    eligible = _eligible_by_game(graph)
    incumbent_eval = evaluate_plan(inst, graph, state)
    incumbent_final = incumbent_eval.final

    for _depth in range(deficit):
        expansions: list[SearchState] = []
        for current in beam:
            for move in _direct_moves(
                current,
                target,
                spec=spec,
                lo=lo,
                hi=hi,
                eligible=eligible,
                overlap_pairs=graph.overlap_pairs,
            ):
                new_state = _apply_elementary(
                    current,
                    move,
                    lo=lo,
                    hi=hi,
                    overlap_pairs=graph.overlap_pairs,
                )
                if new_state is not None:
                    expansions.append(new_state)
                    counters.candidate_moves_evaluated += 1
            if allow_donor_macros and spec.enable_donor_supported_fill:
                for macro in donor_supported_moves(
                    inst, graph, current, target, spec, counters=counters
                ):
                    new_state = _apply_macro(
                        current,
                        macro,
                        lo=lo,
                        hi=hi,
                        overlap_pairs=graph.overlap_pairs,
                    )
                    if new_state is not None:
                        expansions.append(new_state)
                        counters.candidate_moves_evaluated += 2
        if not expansions:
            break

        # Deduplicate by the design's (added, removed) pair sets, retaining
        # the lexicographically first canonical signature.
        unique: dict[tuple[frozenset, frozenset], SearchState] = {}
        for candidate in expansions:
            key = (candidate.added_pairs, candidate.removed_pairs)
            incumbent = unique.get(key)
            if incumbent is None or candidate.signature < incumbent.signature:
                unique[key] = candidate
        ordered = sorted(
            unique.values(),
            key=lambda s: (
                lo[target] - s.roster[target],
                -_quality_delta_estimate(s, incumbent_final, graph),
                s.signature,
            ),
        )
        beam = ordered[: int(spec.beam_width)]
        complete = [
            candidate
            for candidate in beam
            if candidate.roster[target] >= lo[target]
        ]
        if complete:
            for candidate in complete:
                counters.compound_plans_evaluated += 1
                try:
                    evaluation = evaluate_plan(inst, graph, candidate)
                except Exception:
                    continue
                results.append(
                    _plan_from_state(
                        state=candidate,
                        evaluation=evaluation,
                        target=target,
                        neighborhood=plan_neighborhood,
                        rank=plan_rank,
                    )
                )
            break
    return results


def unformed_rebuild(
    inst: Instance,
    graph: EligibilityGraph,
    state: SearchState,
    target: str,
    spec: SearchSpec,
    *,
    counters: Optional[SearchCounters] = None,
) -> list[PlanResult]:
    """Clear one Not_Formed target's raw pairs, then rebuild it on a copy.

    Removing pairs from a Not_Formed game does not change Final_Assignment.
    The rebuilt plan still needs a strict Evaluator improvement to be
    accepted.  Over-capacity targets are not rebuilt.
    """
    if not spec.enable_unformed_rebuild:
        return []
    lo, hi = _game_bounds(inst)
    classification = _classify(state.roster, target, lo, hi)
    if classification != "not_formed" or state.roster[target] == 0:
        return []

    counters = counters if counters is not None else SearchCounters()
    base = state.clone()
    for pid in sorted(graph.player_ids):
        if target not in base.held.get(pid, ()):
            continue
        base.held[pid].discard(target)
        base.roster[target] -= 1
        base.removed_pairs = frozenset(base.removed_pairs | {(pid, target)})
        base.moves = tuple(base.moves) + ((pid, target, target),)
        base.move_classes = tuple(base.move_classes) + (SOURCE_UNFORMED,)
        counters.candidate_moves_evaluated += 1

    return beam_fill_target(
        inst,
        graph,
        state,
        target,
        spec,
        counters=counters,
        allow_donor_macros=spec.enable_donor_supported_fill,
        initial_state=base,
        neighborhood="unformed_rebuild",
        neighborhood_rank=2,
    )


def _acceptable(evaluation: EvaluationResult, incumbent: EvaluationResult) -> bool:
    if not evaluation.feasible:
        return False
    if any(int(value) != 0 for value in evaluation.violations.values()):
        return False
    return _strictly_better(evaluation, incumbent)


def formation_pass(
    inst: Instance,
    graph: EligibilityGraph,
    state: SearchState,
    spec: SearchSpec,
    *,
    counters: Optional[SearchCounters] = None,
) -> PlanResult:
    """Evaluate direct, donor-supported, and unformed-rebuild neighborhoods."""
    _require_configured(spec)
    counters = counters if counters is not None else SearchCounters()
    incumbent_eval = evaluate_plan(inst, graph, state)
    lo, hi = _game_bounds(inst)
    targets = sorted(
        (
            gid
            for gid in graph.game_ids
            if _classify(state.roster, gid, lo, hi) == "not_formed"
        ),
        key=lambda gid: (lo[gid] - state.roster[gid], gid),
    )

    plans: list[PlanResult] = []
    for target in targets:
        if spec.enable_direct_source_fill:
            plans.extend(
                beam_fill_target(
                    inst,
                    graph,
                    state,
                    target,
                    spec,
                    counters=counters,
                    allow_donor_macros=False,
                    neighborhood="direct_source_fill",
                    neighborhood_rank=0,
                )
            )
        if spec.enable_donor_supported_fill:
            plans.extend(
                beam_fill_target(
                    inst,
                    graph,
                    state,
                    target,
                    spec,
                    counters=counters,
                    allow_donor_macros=True,
                    neighborhood="donor_supported_fill",
                    neighborhood_rank=1,
                )
            )
        if spec.enable_unformed_rebuild:
            plans.extend(
                unformed_rebuild(
                    inst, graph, state, target, spec, counters=counters
                )
            )

    acceptable = [
        plan
        for plan in plans
        if plan.evaluation is not None
        and _acceptable(plan.evaluation, incumbent_eval)
    ]
    if not acceptable:
        return PlanResult(accepted=False, reason="no_strict_improvement")

    acceptable.sort(
        key=lambda plan: (
            -plan.formed,
            -plan.quality,
            plan.target_game,
            plan.neighborhood_rank,
            plan.signature,
        )
    )
    return acceptable[0]


# ---------------------------------------------------------------------------
# Quality exchange
# ---------------------------------------------------------------------------
def _quality_candidates(
    inst: Instance,
    graph: EligibilityGraph,
    state: SearchState,
    spec: SearchSpec,
) -> list[dict[str, Any]]:
    """Enumerate feasible equal-formation quality moves.

    The returned descriptors carry an exact analytic quality delta.  The
    formed set is unchanged by construction, so the delta is exactly the
    Evaluator secondary-objective change; the chosen plan is still sent to
    the Evaluator for acceptance.
    """
    lo, hi = _game_bounds(inst)
    incumbent_eval = evaluate_plan(inst, graph, state)
    formed = set(incumbent_eval.formed)
    if not formed:
        return []
    mask = spec.source_mask or frozenset()
    candidates: list[dict[str, Any]] = []

    for target in sorted(formed):
        target_roster = state.roster[target]
        for pid in graph.player_ids:
            if target in state.held.get(pid, ()):
                continue
            if graph.lookup(pid, target) is None:
                continue

            # Source choices for moving pid into target.
            source_options: list[tuple[Optional[str], str]] = []
            others = state.held.get(pid, set())
            if not others:
                if SOURCE_FREE in mask:
                    source_options.append((None, SOURCE_FREE))
            else:
                for source in sorted(
                    others, key=lambda h: (not (state.roster[h] < lo[h]), h)
                ):
                    if state.roster[source] < lo[source]:
                        source_class = SOURCE_UNFORMED
                    elif state.roster[source] - 1 >= lo[source]:
                        source_class = SOURCE_SURPLUS
                    else:
                        continue
                    if source_class not in mask:
                        continue
                    if _overlaps_any(
                        target, others - {source}, graph.overlap_pairs
                    ):
                        continue
                    source_options.append((source, source_class))

            # Addition/relocation: target has spare capacity.
            if target_roster < hi[target]:
                for source, source_class in source_options:
                    delta = _quality(graph, pid, target)
                    if source is not None and source_class == SOURCE_SURPLUS:
                        delta -= _quality(graph, pid, source)
                    candidates.append(
                        {
                            "kind": "add" if source is None or source_class == SOURCE_UNFORMED else "relocate",
                            "target": target,
                            "source": source,
                            "player": pid,
                            "displaced": None,
                            "source_class": source_class,
                            "delta": float(delta),
                            "tie": (target, source or "", pid, ""),
                        }
                    )

            # One-for-one replacement: remove an existing target player.
            if target_roster - 1 < lo[target]:
                continue
            for displaced in sorted(
                player
                for player in graph.player_ids
                if target in state.held.get(player, ())
            ):
                for source, source_class in source_options:
                    delta = _quality(graph, pid, target) - _quality(
                        graph, displaced, target
                    )
                    if source is not None and source_class == SOURCE_SURPLUS:
                        delta -= _quality(graph, pid, source)
                    candidates.append(
                        {
                            "kind": "replace",
                            "target": target,
                            "source": source,
                            "player": pid,
                            "displaced": displaced,
                            "source_class": source_class,
                            "delta": float(delta),
                            "tie": (
                                target,
                                source or "",
                                pid,
                                displaced,
                            ),
                        }
                    )
    return candidates


def _apply_quality_descriptor(
    state: SearchState,
    descriptor: Mapping[str, Any],
    *,
    lo: Mapping[str, int],
    hi: Mapping[str, int],
    overlap_pairs: frozenset,
) -> Optional[SearchState]:
    target = str(descriptor["target"])
    source = descriptor["source"]
    pid = str(descriptor["player"])
    displaced = descriptor["displaced"]
    new = state.clone()

    if displaced is not None:
        if target not in new.held.get(str(displaced), ()):
            return None
        if new.roster[target] - 1 < lo[target]:
            return None
        new.held[str(displaced)].discard(target)
        new.roster[target] -= 1
        new.removed_pairs = frozenset(
            new.removed_pairs | {(str(displaced), target)}
        )
        new.moves = tuple(new.moves) + ((str(displaced), target, target),)
        new.move_classes = tuple(new.move_classes) + (SOURCE_UNFORMED,)

    move = _Move(
        player_id=pid,
        source_game=source,
        target_game=target,
        source_class=str(descriptor["source_class"]),
        kind=str(descriptor["kind"]),
    )
    return _apply_elementary(
        new, move, lo=lo, hi=hi, overlap_pairs=overlap_pairs
    )


def quality_pass(
    inst: Instance,
    graph: EligibilityGraph,
    state: SearchState,
    spec: SearchSpec,
    *,
    counters: Optional[SearchCounters] = None,
) -> PlanResult:
    """Return the best strictly quality-improving equal-formation plan."""
    _require_configured(spec)
    if not spec.enable_quality_exchange:
        return PlanResult(accepted=False, reason="component_disabled")
    counters = counters if counters is not None else SearchCounters()
    incumbent_eval = evaluate_plan(inst, graph, state)
    incumbent_formed = int(incumbent_eval.static_obj[0])
    incumbent_quality = float(incumbent_eval.static_obj[1])
    lo, hi = _game_bounds(inst)

    candidates = _quality_candidates(inst, graph, state, spec)
    counters.candidate_moves_evaluated += len(candidates)
    if not candidates:
        return PlanResult(accepted=False, reason="no_quality_move")

    # Highest analytic Q first, then the design's deterministic tie-break.
    candidates.sort(key=lambda item: (-item["delta"], item["tie"]))
    for descriptor in candidates:
        if descriptor["delta"] <= 0.0:
            break
        new_state = _apply_quality_descriptor(
            state,
            descriptor,
            lo=lo,
            hi=hi,
            overlap_pairs=graph.overlap_pairs,
        )
        if new_state is None:
            continue
        counters.compound_plans_evaluated += 1
        try:
            evaluation = evaluate_plan(inst, graph, new_state)
        except Exception:
            continue
        if not evaluation.feasible:
            continue
        if any(int(value) != 0 for value in evaluation.violations.values()):
            continue
        if int(evaluation.static_obj[0]) != incumbent_formed:
            continue
        if not float(evaluation.static_obj[1]) > incumbent_quality:
            continue
        return _plan_from_state(
            state=new_state,
            evaluation=evaluation,
            target=str(descriptor["target"]),
            neighborhood="quality_exchange",
            rank=3,
        )
    return PlanResult(accepted=False, reason="no_strict_improvement")


# ---------------------------------------------------------------------------
# Commit / finalize / main loop
# ---------------------------------------------------------------------------
def commit_plan(state: SearchState, plan: PlanResult) -> SearchState:
    """Return the accepted plan's state, reset for the next search pass."""
    if not plan.accepted or plan.state is None:
        return state.clone()
    committed = plan.state.clone()
    committed.moves = ()
    committed.move_classes = ()
    committed.added_pairs = frozenset()
    committed.removed_pairs = frozenset()
    return committed


def finalize(
    state: SearchState,
    spec: SearchSpec,
    counters: SearchCounters,
    references: Optional[Mapping[str, ReferenceEvaluation]] = None,
) -> tuple[list[tuple[str, str]], None, dict[str, Any]]:
    """Return the incumbent raw assignment and search-effort solver_info."""
    raw = [
        (pid, gid)
        for pid in sorted(state.held)
        for gid in sorted(state.held[pid])
    ]
    info: dict[str, Any] = {
        "method": "S9-V4-LS",
        "search_stop_reason": SEARCH_STOP_REASON_COMPLETED,
        "start_tie": spec.start_tie,
        "references": {
            name: tuple(ref.evaluation.static_obj)
            for name, ref in (references or {}).items()
            if isinstance(ref, ReferenceEvaluation)
        },
    }
    info.update(counters.as_dict())
    info["search_stop_reason"] = SEARCH_STOP_REASON_COMPLETED
    return raw, None, info


def run_search(
    inst: Instance,
    graph: EligibilityGraph,
    spec: SearchSpec,
    *,
    references: Optional[Mapping[str, ReferenceEvaluation]] = None,
) -> tuple[list[tuple[str, str]], None, dict[str, Any]]:
    """Run V4_LOCAL_SEARCH with no pass cap until no strict improvement."""
    _require_configured(spec)
    refs = dict(references) if references is not None else evaluate_references(inst, graph)
    start_raw, refs = select_better_start(inst, graph, refs)
    # Make the deterministic tie-break use the spec's value without changing
    # the reference map's public shape.
    if tuple(refs["Proposed"].evaluation.static_obj) == tuple(
        refs["B3-repair"].evaluation.static_obj
    ):
        start_raw = (
            refs["Proposed"].raw
            if spec.start_tie == "Proposed"
            else refs["B3-repair"].raw
        )

    state = build_state(inst, graph, start_raw)
    counters = SearchCounters(
        source_mask=source_mask_tuple(spec.source_mask or frozenset())
    )

    while True:
        formation = formation_pass(
            inst, graph, state, spec, counters=counters
        )
        if formation.accepted:
            counters.kept_moves += len(formation.moves)
            state = commit_plan(state, formation)
            counters.search_passes += 1
            continue
        quality = quality_pass(
            inst, graph, state, spec, counters=counters
        )
        if not quality.accepted:
            break
        counters.kept_moves += len(quality.moves)
        state = commit_plan(state, quality)
        counters.search_passes += 1

    counters.search_stop_reason = SEARCH_STOP_REASON_COMPLETED
    return finalize(state, spec, counters, refs)


def core_with_spec(
    inst: Instance, graph: EligibilityGraph, spec: SearchSpec
) -> tuple[list[tuple[str, str]], None, dict[str, Any]]:
    """Core entry point with an explicit immutable SearchSpec."""
    return run_search(inst, graph, spec)


def core(
    inst: Instance, graph: EligibilityGraph
) -> tuple[list[tuple[str, str]], None, dict[str, Any]]:
    """Production core using the R4-selected SearchSpec."""
    return run_search(inst, graph, PRODUCTION_SEARCH_SPEC)


core.method_id = "S9-V4-LS"  # type: ignore[attr-defined]


def match_with_spec(spec: SearchSpec):
    """Return a common ``match`` callable bound to ``spec``."""

    def _core(inst: Instance, graph: EligibilityGraph):
        return run_search(inst, graph, spec)

    _core.method_id = "S9-V4-LS"  # type: ignore[attr-defined]
    return make_match(_core)


def match_for_method(
    method_id: str, base_spec: SearchSpec = PRODUCTION_SEARCH_SPEC
):
    """Return a common ``match`` callable for a component variant."""
    spec = spec_for_method(method_id, base_spec)

    def _core(inst: Instance, graph: EligibilityGraph):
        return run_search(inst, graph, spec)

    _core.method_id = method_id  # type: ignore[attr-defined]
    return make_match(_core)


#: Public production match bound to the R4-selected SearchSpec.
match = make_match(core)
match_no_compound = match_for_method("S9-V4-LS-no_compound")
match_no_donor_macro = match_for_method("S9-V4-LS-no_donor_macro")
match_no_unformed_rebuild = match_for_method("S9-V4-LS-no_unformed_rebuild")
match_no_quality = match_for_method("S9-V4-LS-no_quality")
match_no_surplus = match_for_method("S9-V4-LS-no_surplus")

#: Explicit test fixture match (never used by a production config).
test_match = match_with_spec(TEST_SEARCH_SPEC)