"""Stage 0 pinned-library API checks (Req 18.1, 15.6, 9.3, 8.3, 12.1).

These tests guard the *design's* API assumptions against drift in the pinned
third-party libraries. Each assumption below was verified by inspection at the
pinned versions:

    scipy 1.18.1, statsmodels 0.15.0, ortools 9.15.6755, simpy 4.1.2

If a later version of any of these packages renames or drops one of the
parameters / methods / proto fields the design relies on, the corresponding
test fails loudly, names the real signature, and points at the design note that
must be updated.

Design references:
* ``evaluation/stats.py`` bootstrap call -> ``scipy.stats.bootstrap(..., rng=...)``
  (design.md "Stats_Module", Req 15.6). The ``rng`` keyword is explicitly
  re-checked here at the pinned SciPy version per the design note.
* ``engine/methods/b3_flow.py`` / ``b5_exact.py`` -> OR-Tools solver API
  (Req 8.3, 9.3).
* ``evaluation/simulator.py`` -> SimPy ``Environment``/``run`` (Req 12.1).
"""

from __future__ import annotations

import inspect

import pytest


# --------------------------------------------------------------------------- #
# SciPy / statsmodels statistics API (Req 15.6, Stats_Module)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("18.1", "15.6")
def test_scipy_bootstrap_has_resamples_method_and_rng_keyword() -> None:
    """``scipy.stats.bootstrap`` exposes ``n_resamples``, ``method`` and ``rng``.

    The design (``evaluation/stats.py`` ``bootstrap_ci``) calls
    ``scipy.stats.bootstrap((diffs,), statistic, n_resamples=..., method=...,
    rng=...)``. The ``rng`` keyword is the one the design assumes. SciPy renamed
    this parameter from ``random_state`` to ``rng`` across versions, so if the
    pinned SciPy ever drops ``rng`` this test must fail with the real signature
    so the design note and the ``bootstrap_ci`` call can be updated and the user
    told.
    """
    import scipy.stats

    params = inspect.signature(scipy.stats.bootstrap).parameters
    param_names = list(params)

    # Core parameters the design relies on, independent of the RNG keyword.
    for required in ("n_resamples", "method"):
        assert required in params, (
            f"scipy.stats.bootstrap no longer accepts '{required}'. "
            f"Actual signature parameters: {param_names}. "
            "Update evaluation/stats.py (bootstrap_ci) and the design note."
        )

    # The design's assumed RNG keyword. SciPy >= 1.15 provides ``rng`` (and may
    # keep ``random_state`` as a deprecated alias). We assert the design keyword
    # ``rng`` is present; if it is absent we fail with a message naming whatever
    # RNG keyword *does* exist so the design note (and the user) can be updated.
    design_rng_keyword = "rng"
    if design_rng_keyword not in params:
        rng_like = [
            name
            for name in param_names
            if name in ("rng", "random_state", "seed") or "rng" in name
        ]
        pytest.fail(
            "scipy.stats.bootstrap does not accept the design's assumed RNG "
            f"keyword {design_rng_keyword!r}. RNG-like keyword(s) actually "
            f"present: {rng_like or 'none'}. Full signature: {param_names}. "
            "Update the design note (evaluation/stats.py bootstrap call) to use "
            "the real keyword and tell the user."
        )

    assert design_rng_keyword in params


@pytest.mark.criteria("18.1", "15.6")
def test_scipy_friedmanchisquare_is_callable() -> None:
    """``scipy.stats.friedmanchisquare`` exists and is callable (Req 15.x)."""
    import scipy.stats

    assert callable(getattr(scipy.stats, "friedmanchisquare", None)), (
        "scipy.stats.friedmanchisquare is missing or not callable; the "
        "Stats_Module Friedman test (design friedman()) depends on it."
    )


@pytest.mark.criteria("18.1", "15.6")
def test_scipy_wilcoxon_accepts_zero_method_kwarg() -> None:
    """``scipy.stats.wilcoxon`` accepts the ``zero_method`` keyword (Req 15.6)."""
    import scipy.stats

    params = inspect.signature(scipy.stats.wilcoxon).parameters
    assert "zero_method" in params, (
        "scipy.stats.wilcoxon no longer accepts 'zero_method'. "
        f"Actual signature parameters: {list(params)}. "
        "The design's wilcoxon_pair() passes zero_method; update it and the "
        "design note."
    )


@pytest.mark.criteria("18.1", "15.6")
def test_statsmodels_multipletests_accepts_holm_method() -> None:
    """``statsmodels.stats.multitest.multipletests`` supports ``method='holm'``.

    The design's ``holm()`` calls ``multipletests(method="holm")``. We check the
    ``method`` parameter exists and that a real call with ``method="holm"``
    succeeds and returns a rejection/corrected-p result for a tiny p-value
    vector.
    """
    from statsmodels.stats.multitest import multipletests

    params = inspect.signature(multipletests).parameters
    assert "method" in params, (
        "statsmodels multipletests no longer accepts 'method'. "
        f"Actual signature parameters: {list(params)}. Update design holm()."
    )

    reject, p_corrected, *_ = multipletests([0.01, 0.04, 0.03], method="holm")
    assert len(reject) == 3 and len(p_corrected) == 3, (
        "multipletests(method='holm') did not return per-hypothesis results; "
        "the Holm correction in the Stats_Module relies on this shape."
    )


# --------------------------------------------------------------------------- #
# OR-Tools CP-SAT / min-cost-flow API (Req 8.3, 9.3)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("18.1", "9.3")
def test_ortools_cpmodel_has_hint_and_objective_methods() -> None:
    """``cp_model.CpModel`` exposes ``add_hint``, ``clear_hints``,
    ``clear_objective`` (Req 9.3).

    B5's two-stage lexicographic encoding (design b5_exact.py) fixes the stage-2
    objective with ``clear_objective`` and reseeds the solver with
    ``clear_hints`` + ``add_hint``.
    """
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    for method in ("add_hint", "clear_hints", "clear_objective"):
        assert hasattr(model, method), (
            f"ortools cp_model.CpModel is missing '{method}'. "
            f"Available CpModel members: {sorted(dir(model))}. "
            "Update engine/methods/b5_exact.py and the design note."
        )
        assert callable(getattr(model, method))


@pytest.mark.criteria("18.1", "9.3")
def test_ortools_sat_parameters_proto_has_expected_fields() -> None:
    """``SatParameters`` has the solver fields B5 sets (Req 9.3).

    The design configures CP-SAT via ``max_time_in_seconds``, ``random_seed``,
    ``num_workers``, ``interleave_search`` and ``max_deterministic_time``. At the
    pinned OR-Tools version the live ``CpSolver().parameters`` wrapper does not
    expose a ``DESCRIPTOR``, so the authoritative check is against the generated
    protobuf message ``sat_parameters_pb2.SatParameters``; we additionally
    confirm the live solver-parameters object accepts each field as an attribute.
    """
    from ortools.sat import sat_parameters_pb2
    from ortools.sat.python import cp_model

    expected_fields = {
        "max_time_in_seconds",
        "random_seed",
        "num_workers",
        "interleave_search",
        "max_deterministic_time",
    }

    proto = sat_parameters_pb2.SatParameters()
    proto_fields = {field.name for field in proto.DESCRIPTOR.fields}
    missing = sorted(expected_fields - proto_fields)
    assert not missing, (
        f"sat_parameters_pb2.SatParameters is missing fields {missing}. "
        "Update engine/methods/b5_exact.py CP-SAT parameter setup and the "
        "design note."
    )

    # The live parameters object B5 actually mutates must accept each field too.
    live_params = cp_model.CpSolver().parameters
    for field in sorted(expected_fields):
        assert hasattr(live_params, field), (
            f"CpSolver().parameters does not expose '{field}' at the pinned "
            "OR-Tools version; update B5's parameter configuration."
        )


@pytest.mark.criteria("18.1", "8.3")
def test_ortools_min_cost_flow_has_expected_methods() -> None:
    """``SimpleMinCostFlow`` has the methods B3 uses (Req 8.3).

    B3 (design b3_flow.py) builds the flow network with
    ``add_arcs_with_capacity_and_unit_cost`` and solves with
    ``solve_max_flow_with_min_cost``.
    """
    from ortools.graph.python import min_cost_flow

    smcf = min_cost_flow.SimpleMinCostFlow()
    for method in (
        "add_arcs_with_capacity_and_unit_cost",
        "solve_max_flow_with_min_cost",
    ):
        assert hasattr(smcf, method), (
            f"ortools SimpleMinCostFlow is missing '{method}'. "
            f"Available members: {sorted(dir(smcf))}. "
            "Update engine/methods/b3_flow.py and the design note."
        )
        assert callable(getattr(smcf, method))


# --------------------------------------------------------------------------- #
# SimPy environment API (Req 12.1, Simulator)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("18.1", "12.1")
def test_simpy_environment_initial_time_and_run() -> None:
    """``simpy.Environment(initial_time=0)`` constructs and has ``run(until=...)``.

    The Simulator (design simulator.py) builds ``simpy.Environment(initial_time=0)``
    and drives it with ``run(until=...)``.
    """
    import simpy

    env = simpy.Environment(initial_time=0)
    assert env.now == 0, (
        f"simpy.Environment(initial_time=0).now == {env.now!r}, expected 0; "
        "the Simulator assumes the clock starts at the given initial_time."
    )

    run = getattr(env, "run", None)
    assert callable(run), "simpy.Environment has no callable 'run' method."
    run_params = inspect.signature(run).parameters
    assert "until" in run_params, (
        "simpy.Environment.run no longer accepts 'until'. "
        f"Actual signature parameters: {list(run_params)}. "
        "Update evaluation/simulator.py and the design note."
    )
