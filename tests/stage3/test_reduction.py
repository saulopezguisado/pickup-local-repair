"""Stage 3 hand-example unit tests for the 3DM reduction (Req 17.3, 17.5, 17.6).

Two kinds of check live here, both worked out by hand (no Hypothesis):

* **Malformed-input validation (Req 17.6).** Every malformed 3DM case called out
  by Req 17.6 is fed to :func:`engine.reduction.reduce_3dm` on a small, explicit
  instance and asserted to raise :class:`~engine.model.ValidationError` that
  *names the offending element or triple* and returns no Instance. The cases are:
  unequal ground-set sizes; ``q < 1`` (empty ground sets); an element appearing
  in more than one of X/Y/Z; an intra-set duplicate element; a triple of the
  wrong arity; a triple component not in its ground set; and a duplicate triple
  in M. A single valid instance is also reduced to confirm the harness builds the
  expected ``3q`` Players / ``|M|`` Games so the negative tests are meaningful.

* **Documentation smoke tests (Req 17.3, 17.5).** ``engine/COMPLEXITY.md`` is
  read and asserted to carry the Req 17.3 scope caveat (NP-hardness is *not*
  established when eligibility comes from geometry) and the two Req 17.5
  statements (polynomial exact min-cost flow only without a minimum roster and
  with each Player in at most one Game; and *not* a pure min-cost-flow problem
  once the minimum roster, or overlap with Players holding more than one Game,
  is present).

These are example/edge-case unit tests, so they do not use Hypothesis; each
carries ``@pytest.mark.criteria(...)`` for the Req 19.7 coverage check.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.model import Config, ValidationError
from engine.reduction import ReductionResult, reduce_3dm

# COMPLEXITY.md lives in the engine package, two directories up from this file:
# tests/stage3/test_reduction.py -> <root>/engine/COMPLEXITY.md
_COMPLEXITY_MD = (
    Path(__file__).resolve().parent.parent.parent / "engine" / "COMPLEXITY.md"
)


def _config(**overrides) -> Config:
    """A valid Config. Its geometry parameters are irrelevant to the reduction
    (explicit edges skip every filter) but a Config is required to build one."""
    base = dict(radius_mi=100.0, tau=0.5, alpha=1.0, beta=1.0, gamma=0.0, seed=0)
    base.update(overrides)
    return Config(**base)


def _messages(exc: pytest.ExceptionInfo) -> str:
    """All failure messages of a ValidationError joined for substring checks."""
    return " | ".join(msg for _entity, _field, msg in exc.value.failures)


def _offending(exc: pytest.ExceptionInfo) -> set[str]:
    """The offending element/triple labels named by a ValidationError.

    ``reduce_3dm`` reports failures as ``("3DM", <label>, <message>)`` where the
    label names the offending element or triple (Req 17.6).
    """
    return {field for _entity, field, _msg in exc.value.failures}


# --------------------------------------------------------------------------- #
# Sanity: a well-formed 3DM instance reduces without error (anchors the file)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("17.6")
def test_valid_instance_reduces_without_error():
    """A well-formed instance (q = 2, |M| = 2) builds 3q Players / |M| Games."""
    result = reduce_3dm(
        ["x1", "x2"],
        ["y1", "y2"],
        ["z1", "z2"],
        [("x1", "y1", "z1"), ("x2", "y2", "z2")],
        _config(),
    )
    assert isinstance(result, ReductionResult)
    assert result.q == 2
    assert len(result.instance.players) == 6  # 3q
    assert len(result.instance.games) == 2  # |M|
    assert len(result.instance.explicit_edges) == 6  # 3|M|


# --------------------------------------------------------------------------- #
# Req 17.6 — each malformed case raises ValidationError naming the offender
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("17.6")
def test_unequal_ground_set_sizes_rejected():
    """|X|, |Y|, |Z| not all equal is rejected naming the ground sets."""
    with pytest.raises(ValidationError) as exc:
        reduce_3dm(
            ["x1", "x2"],  # |X| = 2
            ["y1"],  # |Y| = 1
            ["z1"],  # |Z| = 1
            [],
            _config(),
        )
    assert "equal size" in _messages(exc)
    assert "ground_sets" in _offending(exc)


@pytest.mark.criteria("17.6")
def test_q_less_than_one_rejected():
    """q < 1 (empty ground sets) is rejected naming the q check."""
    with pytest.raises(ValidationError) as exc:
        reduce_3dm([], [], [], [], _config())
    assert "q" in _offending(exc)
    assert ">= 1" in _messages(exc)


@pytest.mark.criteria("17.6")
def test_element_in_more_than_one_ground_set_rejected():
    """An element appearing in more than one of X, Y, Z is rejected naming it."""
    with pytest.raises(ValidationError) as exc:
        reduce_3dm(
            ["shared", "x2"],
            ["shared", "y2"],  # "shared" is in both X and Y
            ["z1", "z2"],
            [],
            _config(),
        )
    assert "shared" in _offending(exc)
    assert "both X and Y" in _messages(exc)


@pytest.mark.criteria("17.6")
def test_intra_set_duplicate_element_rejected():
    """A duplicate element within a single ground set is rejected naming it."""
    with pytest.raises(ValidationError) as exc:
        reduce_3dm(
            ["x1", "x1"],  # "x1" duplicated within X
            ["y1", "y2"],
            ["z1", "z2"],
            [],
            _config(),
        )
    named = _offending(exc)
    assert "X" in named
    assert "duplicate element 'x1'" in _messages(exc)


@pytest.mark.criteria("17.6")
def test_triple_wrong_arity_rejected():
    """A triple without exactly three components is rejected naming the triple."""
    with pytest.raises(ValidationError) as exc:
        reduce_3dm(
            ["x1"],
            ["y1"],
            ["z1"],
            [("x1", "y1")],  # arity 2, not 3
            _config(),
        )
    assert "exactly three components" in _messages(exc)
    # The offending triple is named (its rendered components appear in the label).
    assert any("x1" in field and "y1" in field for field in _offending(exc))


@pytest.mark.criteria("17.6")
def test_triple_component_not_in_ground_set_rejected():
    """A triple component absent from its ground set is rejected naming the triple."""
    with pytest.raises(ValidationError) as exc:
        reduce_3dm(
            ["x1"],
            ["y1"],
            ["z1"],
            [("x1", "yGHOST", "z1")],  # yGHOST is not in Y
            _config(),
        )
    assert "is not in Y" in _messages(exc)
    assert "(x1,yGHOST,z1)" in _offending(exc)


@pytest.mark.criteria("17.6")
def test_duplicate_triple_in_M_rejected():
    """A duplicate triple in M is rejected naming the repeated triple."""
    with pytest.raises(ValidationError) as exc:
        reduce_3dm(
            ["x1"],
            ["y1"],
            ["z1"],
            [("x1", "y1", "z1"), ("x1", "y1", "z1")],  # same triple twice
            _config(),
        )
    assert "duplicate triple in M" in _messages(exc)
    assert "(x1,y1,z1)" in _offending(exc)


@pytest.mark.criteria("17.6")
def test_malformed_instance_returns_no_instance():
    """A malformed instance raises and yields no Instance (Req 17.6)."""
    result = None
    with pytest.raises(ValidationError):
        result = reduce_3dm(["x1", "x2"], ["y1"], ["z1"], [], _config())
    assert result is None


# --------------------------------------------------------------------------- #
# Req 17.3 — documentation scope caveat (geometry-based eligibility)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("17.3")
def test_complexity_doc_contains_geometry_scope_caveat():
    """COMPLEXITY.md states NP-hardness is NOT established for geometric eligibility."""
    text = _COMPLEXITY_MD.read_text(encoding="utf-8")
    lowered = text.lower()

    # The reduction is scoped to an arbitrary, explicitly supplied eligibility
    # graph, not geometry-derived eligibility.
    assert "arbitrary" in lowered
    assert "eligibility graph" in lowered

    # The explicit caveat: hardness NOT established for geometry-based eligibility.
    assert "not" in lowered and "established" in lowered
    assert "haversine_distance" in lowered
    assert "temporal_compatibility" in lowered
    # The structural clause that geometric eligibility is a restricted subclass.
    assert "geometry" in lowered


# --------------------------------------------------------------------------- #
# Req 17.5 — documentation polynomial / not-pure-flow statements
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("17.5")
def test_complexity_doc_states_polynomial_min_cost_flow_case():
    """COMPLEXITY.md states the polynomial exact min-cost-flow regime (Req 17.5)."""
    text = _COMPLEXITY_MD.read_text(encoding="utf-8")
    lowered = text.lower()

    # Polynomial / exact only without a minimum roster and with <= 1 Game per Player.
    assert "min-cost" in lowered and "flow" in lowered
    assert "polynomial" in lowered
    assert "no minimum-roster" in lowered or "without" in lowered
    assert "at most one game" in lowered


@pytest.mark.criteria("17.5")
def test_complexity_doc_states_not_pure_flow_case():
    """COMPLEXITY.md states the problem is not a pure flow problem (Req 17.5)."""
    text = _COMPLEXITY_MD.read_text(encoding="utf-8")
    lowered = text.lower()

    # With the minimum roster, OR overlap while Players hold > 1 Game, it is no
    # longer a pure min-cost-flow problem.
    assert "no longer a pure min-cost-flow problem" in lowered
    assert "minimum-roster" in lowered or "minimum roster" in lowered
    assert "overlap-conflict" in lowered
    assert "more than one" in lowered
