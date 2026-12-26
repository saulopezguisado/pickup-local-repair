"""S10 Shadow_Pass: the gamma-decision Counters (design P5; R9.10 to R9.13, R8.2, interpretation I3).

Only Gamma_Cells, and only S9-Recovery-Main and Proposed. The Shadow_Pass is a second simulation
of the Replication, run in its own fresh process after the timed Replication returned. Inside
that process ``ProposedDynamicHandler._candidates`` is wrapped: the wrapper calls the original,
records ``(is_arrival, gamma, [(score, player_id, donor), ...])`` for every non-empty list and
returns the original list object unchanged, so the run is the same run. The handler is restored
in ``finally``. The parent process never substitutes anything.

One non-empty candidate list is one candidate selection: ``_recover_game`` takes ``cands[0]`` of
each non-empty list (``engine/methods/proposed_dynamic.py`` lines 485 to 523).

``gamma_decision_counts`` re-scores each list at gamma = 0 (add gamma to a case (a) score and
2 gamma to a case (b) score) and counts the lists whose first candidate changes. ``compare_runs``
checks the identity of the shadow run against the timed run (R9.13). Nothing here runs inside the
Timed_Region.
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from evaluation import simulator as sim
from evaluation.s9.runner import _build_exp_instance
from evaluation.s10 import constants as C
from evaluation.s10 import substitution
from evaluation.s10.observer import GAMMA_COUNTERS, NOT_APPLICABLE, NOT_PUBLISHED
from evaluation.s10.placement import build_instance

__all__ = [
    "ShadowResult",
    "ShadowOutcome",
    "shadow_applies",
    "shadow_run",
    "gamma_decision_counts",
    "compare_runs",
    "selection_cross_check",
    "shadow_outcome",
    "gamma_not_applicable",
    "gamma_not_published",
]

_IGNORED_RECORD_FIELDS = frozenset({"wall_s"})


@dataclass
class ShadowResult:
    """What the Shadow_Pass process returns (design "Workers")."""

    config_id: str = ""
    seed: int = 0
    method: str = ""
    sim_run: Any = None
    #: ``(is_arrival, gamma, ((score, player_id, donor), ...))`` per non-empty candidate list
    records: tuple = field(default_factory=tuple)
    wall_s: float = 0.0


@dataclass
class ShadowOutcome:
    """Parent-side verdict on a ``ShadowResult`` (R9.13, I3)."""

    #: ``identical`` (gamma Counters published) or ``shadow_mismatch`` (not published)
    status: str
    counters: dict[str, Any]
    differences: list[str] = field(default_factory=list)

    @property
    def identical(self) -> bool:
        return self.status == "identical"

    @property
    def shadow_status(self) -> str:
        """Value of the Raw_Row column ``shadow_status``."""
        return "identical" if self.identical else "not_published"


def shadow_applies(cell: Any, method: str) -> bool:
    """True only for a Gamma_Cell and S9-Recovery-Main or Proposed (R9.10, R9.12)."""
    return bool(cell.is_gamma_cell) and method in C.GAMMA_METHOD_SET


def gamma_not_applicable() -> dict[str, Any]:
    return {name: NOT_APPLICABLE for name in GAMMA_COUNTERS}


def gamma_not_published() -> dict[str, Any]:
    return {name: NOT_PUBLISHED for name in GAMMA_COUNTERS}


# -- the Shadow_Pass process -----------------------------------------------------------------
def shadow_run(payload: Mapping[str, Any]) -> ShadowResult:
    """Run the Replication again with candidate recording (runs in a fresh process).

    Payload: ``cell``, ``seed``, ``method``, ``config_id``. The instance, parameters, seed and
    method are those of the timed run. Raises ``ValueError`` for a Cell or method the
    Shadow_Pass does not cover.
    """
    cell = payload["cell"]
    seed = int(payload["seed"])
    method = str(payload["method"])
    if not shadow_applies(cell, method):
        raise ValueError(f"no Shadow_Pass for {method!r} in Cell {cell.config_id!r}")
    t0 = time.perf_counter()
    inst = build_instance(cell, seed)
    exp_inst = _build_exp_instance(inst, cell.config)

    # Engine submodule: imported inside the function (stage-1 import rule for evaluation/).
    from engine.methods import proposed_dynamic as pd

    handler_cls = pd.ProposedDynamicHandler
    original = handler_cls._candidates
    recorded: list[tuple[bool, float, tuple]] = []

    def recording_candidates(self, state, gid, cancelling, t):
        out = original(self, state, gid, cancelling, t)
        if out:
            recorded.append(
                (
                    cancelling is None,
                    float(self.gamma),
                    tuple((float(s), str(p), d) for s, p, d in out),
                )
            )
        return out

    substitution.assert_original_in_place()
    handler_cls._candidates = recording_candidates
    try:
        sim_run = sim.run(exp_inst, cell.sim_params, seed, method)
    finally:
        handler_cls._candidates = original
    if handler_cls._candidates is not original:  # pragma: no cover - defensive
        raise RuntimeError("ProposedDynamicHandler._candidates was not restored")
    substitution.assert_original_in_place()
    return ShadowResult(
        config_id=str(payload.get("config_id", cell.config_id)),
        seed=seed,
        method=method,
        sim_run=sim_run,
        records=tuple(recorded),
        wall_s=time.perf_counter() - t0,
    )


# -- the gamma-decision Counter ------------------------------------------------------------------
def gamma_decision_counts(records: Sequence[tuple]) -> dict[str, int]:
    """The four gamma Counters from recorded candidate lists (R9.10, R9.11).

    For each list the chosen candidate is element 0. Each score is re-scored at gamma = 0 by
    adding gamma (case (a), no donor) or 2 gamma (case (b), donor game); the re-scored first
    candidate is the minimum of ``(-score, player_id)``. The decision counts when its player
    differs from the chosen one. At gamma = 0 the counts are 0.
    """
    sel = {False: 0, True: 0}
    dec = {False: 0, True: 0}
    for is_arrival, gamma, cands in records:
        if not cands:
            continue
        chosen = cands[0]
        best = min(
            cands,
            key=lambda c: (-(c[0] + (gamma if c[2] is None else 2.0 * gamma)), c[1]),
        )
        sel[bool(is_arrival)] += 1
        if best[1] != chosen[1]:
            dec[bool(is_arrival)] += 1
    return {
        "cx_gamma_sel_cancel": sel[False],
        "cx_gamma_dec_cancel": dec[False],
        "cx_gamma_sel_arrival": sel[True],
        "cx_gamma_dec_arrival": dec[True],
    }


# -- identity of the shadow run (R9.13) ------------------------------------------------------------
def compare_runs(timed: Any, shadow: Any) -> list[str]:
    """Differences between the timed and the shadow ``SimRun``: event log record by record on
    every field except ``wall_s``, and the final assignment. Empty when identical."""
    out: list[str] = []
    a, b = tuple(timed.event_log), tuple(shadow.event_log)
    if len(a) != len(b):
        out.append(f"event_log length {len(a)} != {len(b)}")
    else:
        for i, (x, y) in enumerate(zip(a, b)):
            for f in dataclasses.fields(x):
                if f.name in _IGNORED_RECORD_FIELDS:
                    continue
                if getattr(x, f.name) != getattr(y, f.name):
                    out.append(f"event_log[{i}].{f.name}")
    if frozenset(timed.final_assignment) != frozenset(shadow.final_assignment):
        out.append("final_assignment")
    return out


def selection_cross_check(timed: Any, records: Sequence[tuple]) -> Optional[str]:
    """For cancellations the recorded selections equal the added pairs: a cancellation adds
    pairs only through ``_recover_game``. Returns a description of a disagreement, else None."""
    added = sum(len(r.added) for r in timed.event_log if r.event.kind == "cancel")
    selections = sum(1 for is_arrival, _g, cands in records if cands and not is_arrival)
    if added != selections:
        return f"cancellation selections {selections} != added pairs {added}"
    return None


def shadow_outcome(timed_sim_run: Any, result: ShadowResult) -> ShadowOutcome:
    """Compare a ``ShadowResult`` with the timed run and return the Counters (R9.13, I3).

    Identical run and consistent selection count: the four gamma Counters. Otherwise status
    ``shadow_mismatch`` and ``not_published`` Counters; the caller writes a ``shadow_mismatch``
    failure row that does not remove the timed row from the aggregates.
    """
    differences = compare_runs(timed_sim_run, result.sim_run)
    if not differences:
        cross = selection_cross_check(timed_sim_run, result.records)
        if cross is not None:
            differences.append(cross)
    if differences:
        return ShadowOutcome("shadow_mismatch", gamma_not_published(), differences)
    return ShadowOutcome("identical", gamma_decision_counts(result.records))
