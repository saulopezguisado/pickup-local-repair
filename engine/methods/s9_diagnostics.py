"""S9 two-direction source-attribution diagnostic arms (R4).

Additive arms start from the unchanged V3_Proposed raw assignment and enable a
selected subset of move sources. Subtractive arms start from the unchanged
greedy B3 raw assignment and disable a selected subset. Every arm uses the one
shared skeleton in :mod:`engine.methods.s9_sources`; no arm has a private repair
rule.

Required identities:

* additive ``none`` calls :func:`proposed_static._core` directly and returns its
  raw sequence unchanged;
* subtractive ``none`` calls :func:`b3_flow.core` directly and returns its raw
  sequence unchanged;
* subtractive ``all`` runs the S9 skeleton and must reproduce
  :func:`b3_repair.core` ordered raw tuples and v3-equivalent
  ``commits``/``moves``.

The other arms have no counter-equality requirement. S9 labels, source masks,
and audit fields are never part of an identity decision.

Each public ``match_*`` is a normal ``make_match``-wrapped ``core`` with the
common ``match(players, games, config) -> MatchResult`` signature. Every result
has ``reported_obj=None``; the Evaluator remains the only scorer.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from engine.eligibility import EligibilityGraph
from engine.methods import b3_flow, proposed_static
from engine.methods.base import make_match
from engine.methods.s9_sources import (
    SOURCE_FREE,
    SOURCE_SURPLUS,
    SOURCE_UNFORMED,
    SourceAudit,
    direct_return_result,
    game_summary_rows,
    move_rows,
    fill_rows,
    repair_from_assignment,
    source_mask_tuple,
)
from engine.model import Instance

__all__ = [
    "ADDITIVE_ARMS",
    "SUBTRACTIVE_ARMS",
    "DIAGNOSTIC_METHOD_IDS",
    "core_add_none",
    "core_add_free",
    "core_add_unformed",
    "core_add_surplus",
    "core_add_free_surplus",
    "core_add_unformed_surplus",
    "core_add_all",
    "core_sub_all",
    "core_sub_no_free",
    "core_sub_no_unformed",
    "core_sub_no_surplus",
    "core_sub_none",
    "match_add_none",
    "match_add_free",
    "match_add_unformed",
    "match_add_surplus",
    "match_add_free_surplus",
    "match_add_unformed_surplus",
    "match_add_all",
    "match_sub_all",
    "match_sub_no_free",
    "match_sub_no_unformed",
    "match_sub_no_surplus",
    "match_sub_none",
    "DIAGNOSTIC_MATCHES",
    "DIAGNOSTIC_CORES",
]


# ---------------------------------------------------------------------------
# Arm definitions: canonical id -> (direction, enabled source mask)
# ---------------------------------------------------------------------------
ADDITIVE_ARMS: dict[str, frozenset[str]] = {
    "S9-Diag-Add-none": frozenset(),
    "S9-Diag-Add-free": frozenset({SOURCE_FREE}),
    "S9-Diag-Add-unformed": frozenset({SOURCE_UNFORMED}),
    "S9-Diag-Add-surplus": frozenset({SOURCE_SURPLUS}),
    "S9-Diag-Add-free_surplus": frozenset({SOURCE_FREE, SOURCE_SURPLUS}),
    "S9-Diag-Add-unformed_surplus": frozenset(
        {SOURCE_UNFORMED, SOURCE_SURPLUS}
    ),
    "S9-Diag-Add-all": frozenset({SOURCE_FREE, SOURCE_UNFORMED, SOURCE_SURPLUS}),
}

SUBTRACTIVE_ARMS: dict[str, frozenset[str]] = {
    "S9-Diag-Sub-all": frozenset(
        {SOURCE_FREE, SOURCE_UNFORMED, SOURCE_SURPLUS}
    ),
    "S9-Diag-Sub-no_free": frozenset({SOURCE_UNFORMED, SOURCE_SURPLUS}),
    "S9-Diag-Sub-no_unformed": frozenset({SOURCE_FREE, SOURCE_SURPLUS}),
    "S9-Diag-Sub-no_surplus": frozenset({SOURCE_FREE, SOURCE_UNFORMED}),
    "S9-Diag-Sub-none": frozenset(),
}

DIAGNOSTIC_METHOD_IDS: tuple[str, ...] = tuple(ADDITIVE_ARMS) + tuple(
    SUBTRACTIVE_ARMS
)


def _solver_info(
    *,
    method_id: str,
    direction: str,
    allowed_sources: frozenset[str],
    counters: Mapping[str, Any],
    audit: SourceAudit,
) -> dict[str, Any]:
    """Build the diagnostic ``solver_info`` mapping.

    It carries the source mask, v3-equivalent ``commits``/``moves``, all
    counter totals, and the separate audit. The runner writes the audit CSVs
    from these values; identity checks use only the raw tuple and the
    v3-equivalent counters.
    """
    info: dict[str, Any] = {
        "method": method_id,
        "direction": direction,
        "source_mask": source_mask_tuple(allowed_sources),
        "commits": counters["commits"],
        "moves": counters["moves"],
        "kept_moves": counters["kept_moves"],
        "attempted_moves": counters["attempted_moves"],
        "attempted_fills": counters["attempted_fills"],
        "successful_fills": counters["successful_fills"],
        "failed_fills": counters["failed_fills"],
        "target_reached_L_count": counters["target_reached_L_count"],
        "attempted_free": counters["attempted_free"],
        "attempted_unformed": counters["attempted_unformed"],
        "attempted_surplus": counters["attempted_surplus"],
        "kept_free": counters["kept_free"],
        "kept_unformed": counters["kept_unformed"],
        "kept_surplus": counters["kept_surplus"],
        "passes": counters["passes"],
        "reference_core_direct_return": bool(counters["direct_return"]),
        "reference_core": counters["direct_reference"],
        "counters": counters,
        "source_audit": audit,
        "source_fills": fill_rows(audit),
        "source_game_summary": game_summary_rows(counters),
        "source_moves": move_rows(audit),
    }
    return info


def _run_arm(
    inst: Instance,
    graph: EligibilityGraph,
    *,
    method_id: str,
    direction: str,
    allowed_sources: frozenset[str],
    direct_reference: Optional[str],
) -> tuple[list[tuple[str, str]], None, dict[str, Any]]:
    """Run one arm: direct reference return, or skeleton from that reference."""
    if direction == "additive":
        reference_core = proposed_static._core
    elif direction == "subtractive":
        reference_core = b3_flow.core
    else:  # pragma: no cover - internal guard
        raise ValueError(f"unknown diagnostic direction {direction!r}")

    if direct_reference is not None:
        raw, _, _ = reference_core(inst, graph)
        raw_direct, counters, audit = direct_return_result(
            raw,
            game_ids=graph.game_ids,
            allowed_sources=allowed_sources,
            reference=direct_reference,
        )
        return (
            raw_direct,
            None,
            _solver_info(
                method_id=method_id,
                direction=direction,
                allowed_sources=allowed_sources,
                counters=counters,
                audit=audit,
            ),
        )

    start_raw, _, _ = reference_core(inst, graph)
    raw, counters, audit = repair_from_assignment(
        inst, graph, start_raw, allowed_sources
    )
    return (
        raw,
        None,
        _solver_info(
            method_id=method_id,
            direction=direction,
            allowed_sources=allowed_sources,
            counters=counters,
            audit=audit,
        ),
    )


# ---------------------------------------------------------------------------
# Additive cores: start from proposed_static._core
# ---------------------------------------------------------------------------
def core_add_none(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Add-none",
        direction="additive",
        allowed_sources=ADDITIVE_ARMS["S9-Diag-Add-none"],
        direct_reference="proposed_static._core",
    )


def core_add_free(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Add-free",
        direction="additive",
        allowed_sources=ADDITIVE_ARMS["S9-Diag-Add-free"],
        direct_reference=None,
    )


def core_add_unformed(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Add-unformed",
        direction="additive",
        allowed_sources=ADDITIVE_ARMS["S9-Diag-Add-unformed"],
        direct_reference=None,
    )


def core_add_surplus(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Add-surplus",
        direction="additive",
        allowed_sources=ADDITIVE_ARMS["S9-Diag-Add-surplus"],
        direct_reference=None,
    )


def core_add_free_surplus(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Add-free_surplus",
        direction="additive",
        allowed_sources=ADDITIVE_ARMS["S9-Diag-Add-free_surplus"],
        direct_reference=None,
    )


def core_add_unformed_surplus(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Add-unformed_surplus",
        direction="additive",
        allowed_sources=ADDITIVE_ARMS["S9-Diag-Add-unformed_surplus"],
        direct_reference=None,
    )


def core_add_all(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Add-all",
        direction="additive",
        allowed_sources=ADDITIVE_ARMS["S9-Diag-Add-all"],
        direct_reference=None,
    )


# ---------------------------------------------------------------------------
# Subtractive cores: start from b3_flow.core
# ---------------------------------------------------------------------------
def core_sub_all(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Sub-all",
        direction="subtractive",
        allowed_sources=SUBTRACTIVE_ARMS["S9-Diag-Sub-all"],
        direct_reference=None,
    )


def core_sub_no_free(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Sub-no_free",
        direction="subtractive",
        allowed_sources=SUBTRACTIVE_ARMS["S9-Diag-Sub-no_free"],
        direct_reference=None,
    )


def core_sub_no_unformed(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Sub-no_unformed",
        direction="subtractive",
        allowed_sources=SUBTRACTIVE_ARMS["S9-Diag-Sub-no_unformed"],
        direct_reference=None,
    )


def core_sub_no_surplus(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Sub-no_surplus",
        direction="subtractive",
        allowed_sources=SUBTRACTIVE_ARMS["S9-Diag-Sub-no_surplus"],
        direct_reference=None,
    )


def core_sub_none(inst: Instance, graph: EligibilityGraph):
    return _run_arm(
        inst,
        graph,
        method_id="S9-Diag-Sub-none",
        direction="subtractive",
        allowed_sources=SUBTRACTIVE_ARMS["S9-Diag-Sub-none"],
        direct_reference="b3_flow.core",
    )


# ---------------------------------------------------------------------------
# Public match callables (registry targets)
# ---------------------------------------------------------------------------
core_add_none.method_id = "S9-Diag-Add-none"  # type: ignore[attr-defined]
core_add_free.method_id = "S9-Diag-Add-free"  # type: ignore[attr-defined]
core_add_unformed.method_id = "S9-Diag-Add-unformed"  # type: ignore[attr-defined]
core_add_surplus.method_id = "S9-Diag-Add-surplus"  # type: ignore[attr-defined]
core_add_free_surplus.method_id = "S9-Diag-Add-free_surplus"  # type: ignore[attr-defined]
core_add_unformed_surplus.method_id = "S9-Diag-Add-unformed_surplus"  # type: ignore[attr-defined]
core_add_all.method_id = "S9-Diag-Add-all"  # type: ignore[attr-defined]
core_sub_all.method_id = "S9-Diag-Sub-all"  # type: ignore[attr-defined]
core_sub_no_free.method_id = "S9-Diag-Sub-no_free"  # type: ignore[attr-defined]
core_sub_no_unformed.method_id = "S9-Diag-Sub-no_unformed"  # type: ignore[attr-defined]
core_sub_no_surplus.method_id = "S9-Diag-Sub-no_surplus"  # type: ignore[attr-defined]
core_sub_none.method_id = "S9-Diag-Sub-none"  # type: ignore[attr-defined]

match_add_none = make_match(core_add_none)
match_add_free = make_match(core_add_free)
match_add_unformed = make_match(core_add_unformed)
match_add_surplus = make_match(core_add_surplus)
match_add_free_surplus = make_match(core_add_free_surplus)
match_add_unformed_surplus = make_match(core_add_unformed_surplus)
match_add_all = make_match(core_add_all)
match_sub_all = make_match(core_sub_all)
match_sub_no_free = make_match(core_sub_no_free)
match_sub_no_unformed = make_match(core_sub_no_unformed)
match_sub_no_surplus = make_match(core_sub_no_surplus)
match_sub_none = make_match(core_sub_none)

DIAGNOSTIC_CORES: dict[str, Any] = {
    "S9-Diag-Add-none": core_add_none,
    "S9-Diag-Add-free": core_add_free,
    "S9-Diag-Add-unformed": core_add_unformed,
    "S9-Diag-Add-surplus": core_add_surplus,
    "S9-Diag-Add-free_surplus": core_add_free_surplus,
    "S9-Diag-Add-unformed_surplus": core_add_unformed_surplus,
    "S9-Diag-Add-all": core_add_all,
    "S9-Diag-Sub-all": core_sub_all,
    "S9-Diag-Sub-no_free": core_sub_no_free,
    "S9-Diag-Sub-no_unformed": core_sub_no_unformed,
    "S9-Diag-Sub-no_surplus": core_sub_no_surplus,
    "S9-Diag-Sub-none": core_sub_none,
}

DIAGNOSTIC_MATCHES: dict[str, Any] = {
    "S9-Diag-Add-none": match_add_none,
    "S9-Diag-Add-free": match_add_free,
    "S9-Diag-Add-unformed": match_add_unformed,
    "S9-Diag-Add-surplus": match_add_surplus,
    "S9-Diag-Add-free_surplus": match_add_free_surplus,
    "S9-Diag-Add-unformed_surplus": match_add_unformed_surplus,
    "S9-Diag-Add-all": match_add_all,
    "S9-Diag-Sub-all": match_sub_all,
    "S9-Diag-Sub-no_free": match_sub_no_free,
    "S9-Diag-Sub-no_unformed": match_sub_no_unformed,
    "S9-Diag-Sub-no_surplus": match_sub_no_surplus,
    "S9-Diag-Sub-none": match_sub_none,
}