"""PitchUp research engine (S2).

Public API for the matchmaking engine (Req 1.3). The Evaluation_Harness and S4
import only the names exported here.

``MatchResult`` is exported now that ``engine.results`` exists (task 11.1); it is
the result type returned by every Method's ``match`` callable. ``EvaluationResult``
is exported now that ``engine.evaluator`` exists (task 9.1).
"""

from __future__ import annotations

from engine.cost import R_MI, haversine_mi_np
from engine.eligibility import build_graph
from engine.evaluator import EvaluationResult, evaluate
from engine.events import (
    Event,
    EventRecord,
    LossUnit,
    displacement_counts,
    first_viability_at_or_after,
    loss_units,
)
from engine.methods.b5_exact import solve_static, solve_weighted_variant
from engine.methods.dynamic_base import (
    BASELINE_RULES,
    DynamicHandler,
    DynamicState,
    check_dynamic_invariants,
    make_baseline_handler,
)
from engine.methods.registry import METHOD_IDS, get_method
from engine.metrics import dynamic_metrics, static_metrics
from engine.model import (
    Config,
    EngineError,
    Game,
    Instance,
    Player,
    SolverError,
    ValidationError,
)
from engine.reduction import reduce_3dm
from engine.results import MatchResult
from engine.serialization import dumps, loads
from engine.timeutil import EPOCH, to_engine_time

__all__ = [
    "LossUnit",
    "displacement_counts",
    "first_viability_at_or_after",
    "loss_units",
    "check_dynamic_invariants",
    # Data types (Req 1.3)
    "Player",
    "Game",
    "Config",
    "Instance",
    "EvaluationResult",
    "MatchResult",
    # Dynamic-event records (shared by Metrics, Proposed_Dynamic, Simulator)
    "Event",
    "EventRecord",
    # Dynamic contract: handler protocol, mutable state, baseline handlers
    # (shared by the Simulator; design "Simulator", Req 1.3)
    "DynamicState",
    "DynamicHandler",
    "make_baseline_handler",
    "BASELINE_RULES",
    # Eligibility graph builder (used by the Simulator on an augmented Instance)
    "build_graph",
    # Evaluator, Metrics_Module, Exact_Solver, and 3DM reduction entry points
    # used by the Evaluation_Harness for the exact-comparison, metric, and
    # reduction-check paths (Req 1.3 public surface for evaluation/).
    "evaluate",
    "static_metrics",
    "dynamic_metrics",
    "solve_static",
    "solve_weighted_variant",
    "reduce_3dm",
    # Engine_Time helpers (UTC epoch + datetime -> integer seconds, Req 1.9)
    "EPOCH",
    "to_engine_time",
    # Errors (Req 1.3)
    "ValidationError",
    "EngineError",
    "SolverError",
    # Method lookup (Req 1.3, 1.6)
    "get_method",
    "METHOD_IDS",
    # Serialization (Req 1.3)
    "dumps",
    "loads",
    # Haversine (Req 3.1, 3.7); the calibration script uses it (V3.A11)
    "R_MI",
    "haversine_mi_np",
]
