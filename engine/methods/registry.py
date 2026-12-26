"""Method registry (Req 1.3, 1.6).

Maps each Method identifier to a ``"module:function"`` target and resolves it
**lazily** via :mod:`importlib`. Lazy import is deliberate: later stages add the
Method modules (``b1_nearest`` … ``proposed_dynamic``) without ever editing this
registry, and importing the registry itself never imports any Method module.
This also means :func:`get_method` for a valid id whose module does not yet
exist raises ``ImportError``/``AttributeError`` at call time, which is expected
while those modules are unimplemented.

Public names ``METHOD_IDS`` and ``get_method`` are re-exported from
:mod:`engine` (Req 1.3). An unknown identifier raises :class:`UnknownMethodError`
(derived from ``KeyError`` per the design) that names the unknown id and lists
the valid ids (Req 1.6).
"""

from __future__ import annotations

import importlib
from typing import Callable

# The Method identifiers: the baselines (including B3-repair), the Proposed
# method, and its Ablation_Variant ids (design "Method registry and common
# wrapper"). The tuple below is the authoritative list.
METHOD_IDS: tuple[str, ...] = (
    "B1",
    "B2",
    "B3",
    "B3-repair",
    "B4",
    "B5",
    "Proposed",
    "Proposed-no_distance",
    "Proposed-no_temporal",
    "Proposed-no_min_roster",
    "Proposed-no_recovery",
    "Proposed-no_churn_penalty",
    "Proposed-no_arrival_repair",
    "Proposed-NER",
    "Proposed-GR",
    "Proposed-BLR",
)

# S9 method ids are deliberately separate from the public v3 tuple. The v3
# suite asserts exactly 16 public ids, so S9 identifiers must never be appended
# to METHOD_IDS. The combined tuple below is for S9 validation/enumeration only.
S9_METHOD_IDS: tuple[str, ...] = (
    # R4 two-direction source-attribution diagnostics (12 arms).
    "S9-Diag-Add-none",
    "S9-Diag-Add-free",
    "S9-Diag-Add-unformed",
    "S9-Diag-Add-surplus",
    "S9-Diag-Add-free_surplus",
    "S9-Diag-Add-unformed_surplus",
    "S9-Diag-Add-all",
    "S9-Diag-Sub-all",
    "S9-Diag-Sub-no_free",
    "S9-Diag-Sub-no_unformed",
    "S9-Diag-Sub-no_surplus",
    "S9-Diag-Sub-none",
    # Provisional candidate and development-only component ablations.
    "S9-V4-LS",
    "S9-V4-LS-no_compound",
    "S9-V4-LS-no_donor_macro",
    "S9-V4-LS-no_unformed_rebuild",
    "S9-V4-LS-no_quality",
    "S9-V4-LS-no_surplus",
    # Thin development fallback over the unchanged v3 B3-repair logic.
    "S9-B3-repair",
    # Stable confirmatory aliases; every one refuses to run before freeze.
    "S9-Static-Main",
    "S9-Recovery-Main",
    "S9-Recovery-no_recovery",
    "S9-Recovery-no_arrival_repair",
    "S9-Recovery-NER",
    "S9-Recovery-GR",
    "S9-Recovery-BLR",
    # Task 17: final recovery mechanism competitors (pending until freeze).
    "S9-Recovery-LQ-Greedy",
    "S9-Recovery-CPSAT",
    "S9-Recovery-Rolling",
    # Task 17: development-only combined ids, competitor ids and the nine
    # fixed-H/Delta rolling grid ids. Every id here starts with ``S9D-``.
    "S9D-Recovery-Main",
    "S9D-Recovery-no_recovery",
    "S9D-Recovery-no_arrival_repair",
    "S9D-Recovery-NER",
    "S9D-Recovery-GR",
    "S9D-Recovery-BLR",
    "S9D-Recovery-LQ-Greedy",
    "S9D-Recovery-CPSAT",
    "S9D-Recovery-Rolling",
    "S9D-Recovery-Rolling-H30-D15",
    "S9D-Recovery-Rolling-H30-D30",
    "S9D-Recovery-Rolling-H30-D60",
    "S9D-Recovery-Rolling-H60-D15",
    "S9D-Recovery-Rolling-H60-D30",
    "S9D-Recovery-Rolling-H60-D60",
    "S9D-Recovery-Rolling-H120-D15",
    "S9D-Recovery-Rolling-H120-D30",
    "S9D-Recovery-Rolling-H120-D60",
)

# Public union used by S9 config/runner validation. It must never contain a
# duplicate id; the v3 public tuple and error behaviour above stay unchanged.
ALL_METHOD_IDS: tuple[str, ...] = METHOD_IDS + S9_METHOD_IDS

#: The registry target used by every stable S9 static/recovery alias until the
#: R5 freeze selects the real target. The target is a deterministic refusal.
S9_PENDING_FREEZE_TARGET = "engine.methods.s9_pending_freeze:match"
S9_PENDING_TARGET = S9_PENDING_FREEZE_TARGET
PENDING_FREEZE_TARGET = S9_PENDING_FREEZE_TARGET

#: R5 freeze transition (task 23).  Approved v2 (amendment_freeze.json) selects
#: the conditionally pre-approved B3-repair fallback, so the single registry edit
#: at freeze points every final alias at the thin B3-repair fallback module.
#: ``s9_pending_freeze`` stays in the tree as the refusal target; setting
#: ``S9_FREEZE_APPLIED`` to False restores the pre-freeze state.
S9_FREEZE_APPLIED = True
S9_FROZEN_STATIC_TARGET = "engine.methods.s9_b3_repair_fallback:match"
S9_FINAL_STATIC_TARGET = (
    S9_FROZEN_STATIC_TARGET if S9_FREEZE_APPLIED else S9_PENDING_FREEZE_TARGET
)

#: Combined S9 ids whose static phase must resolve to the same selected target
#: at freeze. Before then, all are mapped to S9_PENDING_FREEZE_TARGET.
S9_PENDING_FREEZE_IDS: tuple[str, ...] = (
    "S9-Static-Main",
    "S9-Recovery-Main",
    "S9-Recovery-no_recovery",
    "S9-Recovery-no_arrival_repair",
    "S9-Recovery-NER",
    "S9-Recovery-GR",
    "S9-Recovery-BLR",
)

# Convenience spelling used by the S9 runner and tests.
PENDING_FREEZE_METHOD_IDS = S9_PENDING_FREEZE_IDS
S9_PENDING_METHOD_IDS = S9_PENDING_FREEZE_IDS
S9_RECOVERY_IDS: tuple[str, ...] = S9_PENDING_FREEZE_IDS[1:]
S9_RECOVERY_METHOD_IDS = S9_RECOVERY_IDS
S9_STATIC_ALIAS_IDS: tuple[str, ...] = ("S9-Static-Main",)

#: Task 17 recovery-competitor id groups. The final competitor ids are pending
#: before freeze exactly like the other final ``S9-Recovery-*`` ids, but they are
#: kept in their own tuple so the six-id legacy tuples above are unchanged.
S9_RECOVERY_COMPETITOR_IDS: tuple[str, ...] = (
    "S9-Recovery-LQ-Greedy",
    "S9-Recovery-CPSAT",
    "S9-Recovery-Rolling",
)
#: Every final id that resolves to the pending-freeze target before freeze.
S9_ALL_PENDING_FREEZE_IDS: tuple[str, ...] = (
    S9_PENDING_FREEZE_IDS + S9_RECOVERY_COMPETITOR_IDS
)
S9_DEVELOPMENT_RECOVERY_IDS: tuple[str, ...] = (
    "S9D-Recovery-Main",
    "S9D-Recovery-no_recovery",
    "S9D-Recovery-no_arrival_repair",
    "S9D-Recovery-NER",
    "S9D-Recovery-GR",
    "S9D-Recovery-BLR",
    "S9D-Recovery-LQ-Greedy",
    "S9D-Recovery-CPSAT",
    "S9D-Recovery-Rolling",
)
S9_ROLLING_GRID_IDS: tuple[str, ...] = tuple(
    f"S9D-Recovery-Rolling-H{h}-D{d}" for h in (30, 60, 120) for d in (15, 30, 60)
)
#: Every ``S9D-`` id, grid ids included. Protected (final) runs reject all of them.
S9_DEVELOPMENT_ONLY_IDS: frozenset[str] = frozenset(
    S9_DEVELOPMENT_RECOVERY_IDS + S9_ROLLING_GRID_IDS
)
#: The task-12 selected static target recorded in the development selection
#: record (``candidate_selection_freeze_20261204T014526Z.json``). Every
#: development recovery id starts from it, never from the pending target.
S9_DEVELOPMENT_STATIC_TARGET = "engine.methods.s9_v4_local_search:match"

# Each id maps to a "module:function" target resolved lazily by get_method.
# The static-ablation ids resolve to proposed_static; the dynamic-ablation ids
# resolve to proposed_dynamic, as do the cancellation variants Proposed-NER,
# Proposed-GR and Proposed-BLR (V3.A17). Their static phase reuses Proposed_Static. The target
# modules are added in later stages (do not create stub modules here).
_METHOD_TARGETS: dict[str, str] = {
    "B1": "engine.methods.b1_nearest:match",
    "B2": "engine.methods.b2_fcfs:match",
    "B3": "engine.methods.b3_flow:match",
    "B3-repair": "engine.methods.b3_repair:match",
    "B4": "engine.methods.b4_threshold:match",
    "B5": "engine.methods.b5_exact:match",
    "Proposed": "engine.methods.proposed_static:match",
    "Proposed-no_distance": "engine.methods.proposed_static:match",
    "Proposed-no_temporal": "engine.methods.proposed_static:match",
    "Proposed-no_min_roster": "engine.methods.proposed_static:match",
    "Proposed-no_recovery": "engine.methods.proposed_dynamic:match",
    "Proposed-no_churn_penalty": "engine.methods.proposed_dynamic:match",
    "Proposed-no_arrival_repair": "engine.methods.proposed_dynamic:match",
    "Proposed-NER": "engine.methods.proposed_dynamic:match",
    "Proposed-GR": "engine.methods.proposed_dynamic:match",
    "Proposed-BLR": "engine.methods.proposed_dynamic:match",
}

# S9 targets are additions under S9_METHOD_IDS keys only. The v3 entries above
# are frozen and must remain byte-for-byte equivalent in meaning. Diagnostic
# and development targets resolve to their own modules; stable aliases use the
# deterministic pending-freeze target until the R5 freeze.
_S9_METHOD_TARGETS: dict[str, str] = {
    "S9-Diag-Add-none": "engine.methods.s9_diagnostics:match_add_none",
    "S9-Diag-Add-free": "engine.methods.s9_diagnostics:match_add_free",
    "S9-Diag-Add-unformed": "engine.methods.s9_diagnostics:match_add_unformed",
    "S9-Diag-Add-surplus": "engine.methods.s9_diagnostics:match_add_surplus",
    "S9-Diag-Add-free_surplus": "engine.methods.s9_diagnostics:match_add_free_surplus",
    "S9-Diag-Add-unformed_surplus": "engine.methods.s9_diagnostics:match_add_unformed_surplus",
    "S9-Diag-Add-all": "engine.methods.s9_diagnostics:match_add_all",
    "S9-Diag-Sub-all": "engine.methods.s9_diagnostics:match_sub_all",
    "S9-Diag-Sub-no_free": "engine.methods.s9_diagnostics:match_sub_no_free",
    "S9-Diag-Sub-no_unformed": "engine.methods.s9_diagnostics:match_sub_no_unformed",
    "S9-Diag-Sub-no_surplus": "engine.methods.s9_diagnostics:match_sub_no_surplus",
    "S9-Diag-Sub-none": "engine.methods.s9_diagnostics:match_sub_none",
    "S9-V4-LS": "engine.methods.s9_v4_local_search:match",
    "S9-V4-LS-no_compound": "engine.methods.s9_v4_local_search:match_no_compound",
    "S9-V4-LS-no_donor_macro": "engine.methods.s9_v4_local_search:match_no_donor_macro",
    "S9-V4-LS-no_unformed_rebuild": "engine.methods.s9_v4_local_search:match_no_unformed_rebuild",
    "S9-V4-LS-no_quality": "engine.methods.s9_v4_local_search:match_no_quality",
    "S9-V4-LS-no_surplus": "engine.methods.s9_v4_local_search:match_no_surplus",
    "S9-B3-repair": "engine.methods.s9_b3_repair_fallback:match",
    "S9-Static-Main": S9_FINAL_STATIC_TARGET,
    "S9-Recovery-Main": S9_FINAL_STATIC_TARGET,
    "S9-Recovery-no_recovery": S9_FINAL_STATIC_TARGET,
    "S9-Recovery-no_arrival_repair": S9_FINAL_STATIC_TARGET,
    "S9-Recovery-NER": S9_FINAL_STATIC_TARGET,
    "S9-Recovery-GR": S9_FINAL_STATIC_TARGET,
    "S9-Recovery-BLR": S9_FINAL_STATIC_TARGET,
}
# Task 17: final competitors follow the same final static target as the other
# final aliases; every S9D- id is on the task-12 target.
_S9_METHOD_TARGETS.update(
    {method_id: S9_FINAL_STATIC_TARGET for method_id in S9_RECOVERY_COMPETITOR_IDS}
)
_S9_METHOD_TARGETS.update(
    {
        method_id: S9_DEVELOPMENT_STATIC_TARGET
        for method_id in S9_DEVELOPMENT_RECOVERY_IDS + S9_ROLLING_GRID_IDS
    }
)

# Extend the lookup with S9 keys after declaring the literal v3 map, keeping
# the v3 target entries untouched and preserving their values.
_METHOD_TARGETS.update(_S9_METHOD_TARGETS)


class UnknownMethodError(KeyError):
    """Raised when a Method identifier is not one of :data:`METHOD_IDS`.

    Derived from :class:`KeyError` per the design. The message names the unknown
    identifier and lists the valid identifiers (Req 1.6).
    """

    def __init__(self, method_id: object) -> None:
        self.method_id = method_id
        valid = ", ".join(METHOD_IDS)
        # KeyError repr()s its single arg, so pass a ready-made message string.
        super().__init__(
            f"unknown method id {method_id!r}; valid ids are: {valid}"
        )


def get_method(method_id: str) -> Callable:
    """Return the ``match`` callable for ``method_id``.

    The target module is imported lazily (Req 1.6), so this function works even
    before the Method module exists in the package import graph. An unknown
    ``method_id`` raises :class:`UnknownMethodError` naming the id and listing
    the valid ids (Req 1.6).
    """
    try:
        target = _METHOD_TARGETS[method_id]
    except KeyError:
        raise UnknownMethodError(method_id) from None

    module_name, _, func_name = target.partition(":")
    module = importlib.import_module(module_name)
    return getattr(module, func_name)
