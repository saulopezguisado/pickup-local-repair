"""Stage 1 Generator unit tests and the evaluation/ public-API import scan.

This file covers task 7.5 and two unrelated-looking but complementary concerns:

**Part 1 - Generator unit tests** (example/edge-case tests that complement the
Generator property tests in task 7.2/7.3). They are *not* optional: the Req 19.7
coverage check (task 21.1) needs each listed acceptance criterion exercised by at
least one test, so every test carries ``@pytest.mark.criteria(...)``.

* **Preset ordering (Req 7.6).** The named availability presets have configured
  mean window durations satisfying ``tight < medium < broad``.
* **Format L/U in metadata (Req 7.7, 7.9).** A generated Instance assigns every
  Game a ``(min_players, max_players)`` equal to one configured format's
  ``(L, U)``, and the per-format L/U values appear in the Instance metadata.
* **Metadata round-trip example (Req 7.13).** One concrete ``(seed, params)``:
  ``generate`` -> ``params_from_metadata`` -> ``generate`` serializes
  byte-identically (``engine.dumps``).

**Part 2 - evaluation/ import scan (Req 1.3).** A static AST scan of every
``evaluation/**/*.py`` module-level import. The Evaluation_Harness may import
from the Engine *only* the names exported by the Engine's top-level package
(``engine.__all__``). Allowed forms:

* ``import engine`` (the whole top-level package), and
* ``from engine import <name>`` where every ``<name>`` is in ``engine.__all__``.

Any import of an Engine *submodule* (``import engine.cost`` /
``from engine.eligibility import ...``) or of an *unexported* top-level name
(``from engine import _private``) is a violation, reported with file, line, and
name. Relative imports within ``evaluation/`` (``from . import x``) are fine, as
are imports of unrelated third-party / stdlib modules (NumPy, SimPy, SciPy, ...)
-- Req 1.3 constrains only what is pulled *from the Engine*.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from engine import dumps
from evaluation.generator import (
    AVAILABILITY_PRESETS,
    ScenarioParams,
    generate,
    params_from_metadata,
)

# Project root is two directories above this file (tests/stage1/).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_EVALUATION_DIR = _PROJECT_ROOT / "evaluation"


# --------------------------------------------------------------------------- #
# Shared fixture: one fully specified, valid scenario.
# --------------------------------------------------------------------------- #


def _example_params() -> ScenarioParams:
    """A concrete, valid scenario used by the Generator unit tests.

    Two formats with distinct ``(L, U)`` so the format-check and metadata
    assertions have something to compare against, and a mixed location
    distribution with several kickoff slots so the draw order is exercised.
    """
    return ScenarioParams(
        name="s2-task75-example",
        n_players=60,
        n_games=8,
        bbox=(40.6, -74.1, 40.9, -73.8),
        location="mixed",
        n_clusters=3,
        cluster_sd_mi=2.0,
        mixed_uniform_frac=0.25,
        n_fields=4,
        kickoff_slots=(
            ("weekday_evening", 3.0),
            ("weekend_morning", 1.0),
            ("weekend_afternoon", 2.0),
        ),
        durations_min=(60, 90, 120),
        availability="medium",
        format_mix={"7aside": 2.0, "11aside": 1.0},
        formats={"7aside": (5, 7), "11aside": (8, 11)},
        horizon_days=14,
        epoch_utc="2025-06-02T00:00:00Z",
    )


# --------------------------------------------------------------------------- #
# Part 1 - Generator unit tests
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("7.6")
def test_availability_presets_mean_durations_are_ordered() -> None:
    """tight < medium < broad by configured mean window duration (Req 7.6)."""
    for name in ("tight", "medium", "broad"):
        assert name in AVAILABILITY_PRESETS, f"missing availability preset {name!r}"

    tight = AVAILABILITY_PRESETS["tight"].mean_min
    medium = AVAILABILITY_PRESETS["medium"].mean_min
    broad = AVAILABILITY_PRESETS["broad"].mean_min

    assert tight < medium < broad, (
        "availability preset mean durations must satisfy tight < medium < broad "
        f"(Req 7.6); got tight={tight}, medium={medium}, broad={broad}"
    )


@pytest.mark.criteria("7.7", "7.9")
def test_game_roster_bounds_match_a_configured_format_and_metadata() -> None:
    """Every Game's (L, U) is a configured format's, and L/U is in metadata.

    Req 7.7: each Game's ``(min_players, max_players)`` equals the ``(L, U)``
    configured for one of the scenario's formats. Req 7.9: the per-format L/U
    values are recorded in the Instance metadata.
    """
    params = _example_params()
    inst = generate(2024, params)

    configured_lu = {tuple(lu) for lu in params.formats.values()}
    assert len(inst.games) == params.n_games

    for game in inst.games:
        lu = (game.min_players, game.max_players)
        assert lu in configured_lu, (
            f"game {game.id!r} roster bounds {lu} do not match any configured "
            f"format L/U {sorted(configured_lu)} (Req 7.7)"
        )

    # Per-format L/U appears in metadata exactly as configured (Req 7.9).
    meta_formats = inst.metadata["scenario"]["formats"]
    assert set(meta_formats) == set(params.formats), (
        "metadata formats keys must match the configured formats (Req 7.9); "
        f"got {sorted(meta_formats)} vs {sorted(params.formats)}"
    )
    for fmt, (expected_l, expected_u) in params.formats.items():
        recorded = meta_formats[fmt]
        assert tuple(recorded) == (expected_l, expected_u), (
            f"metadata format {fmt!r} L/U {tuple(recorded)} must equal the "
            f"configured ({expected_l}, {expected_u}) (Req 7.9)"
        )


@pytest.mark.criteria("7.13")
def test_metadata_round_trip_is_byte_identical() -> None:
    """generate -> params_from_metadata -> generate is byte-identical (Req 7.13)."""
    seed = 7777
    params = _example_params()

    inst = generate(seed, params)
    original_json = dumps(inst)

    seed2, params2 = params_from_metadata(inst.metadata)
    assert seed2 == seed, "round-tripped seed must equal the original seed"

    regenerated = generate(seed2, params2)
    regenerated_json = dumps(regenerated)

    assert regenerated_json == original_json, (
        "regenerating from the Instance's own metadata must produce a "
        "byte-identical serialization (Req 7.13)"
    )


# A representative set of invalid scenario perturbations, one per Req 7.11 case.
# Each entry is (field_overrides, expected_offending_field): generating from the
# perturbed params must raise a ValidationError whose failures name that field.
# ``seed`` is passed to generate() directly, so the seed<0 case overrides it via
# the sentinel key "__seed__".
_INVALID_SCENARIOS = [
    ({"__seed__": -1}, "seed"),  # seed < 0
    ({"n_players": 0}, "n_players"),  # player count < 1
    ({"n_games": 0}, "n_games"),  # game count < 1
    ({"n_fields": 0}, "n_fields"),  # field count < 1
    ({"n_clusters": 0}, "n_clusters"),  # cluster count < 1
    ({"cluster_sd_mi": 0.0}, "cluster_sd_mi"),  # cluster sd <= 0
    ({"mixed_uniform_frac": 1.5}, "mixed_uniform_frac"),  # mixed frac outside [0,1]
    ({"durations_min": (60, 0, 90)}, "durations_min"),  # a non-positive duration
    ({"bbox": (40.9, -74.1, 40.6, -73.8)}, "bbox"),  # min_lat > max_lat
    ({"formats": {"7aside": (0, 7)}, "format_mix": {"7aside": 1.0}}, "formats"),  # L < 1
    ({"formats": {"7aside": (9, 7)}, "format_mix": {"7aside": 1.0}}, "formats"),  # L > U
]


@pytest.mark.criteria("7.11")
@pytest.mark.parametrize("overrides, field", _INVALID_SCENARIOS)
def test_generator_rejects_invalid_parameters_naming_the_field(
    overrides: dict, field: str
) -> None:
    """Each invalid scenario parameter raises naming the offender (Req 7.11).

    One concrete example per Req 7.11 case (seed < 0, player/game/field/cluster
    count < 1, cluster sd <= 0, mixed fraction outside [0, 1], a non-positive
    duration, a minimum bounding coordinate greater than its maximum, and a
    format with L < 1 or L > U). ``generate`` collects every failing check and
    raises a single :class:`engine.ValidationError`; the failing field named for
    the perturbed parameter must appear, and no Instance is returned.
    """
    import dataclasses

    from engine import ValidationError

    seed = 123
    scenario_overrides = dict(overrides)
    if "__seed__" in scenario_overrides:
        seed = scenario_overrides.pop("__seed__")

    params = dataclasses.replace(_example_params(), **scenario_overrides)

    with pytest.raises(ValidationError) as excinfo:
        generate(seed, params)

    named_fields = {fld for _entity, fld, _msg in excinfo.value.failures}
    assert field in named_fields, (
        f"ValidationError must name the offending field {field!r} (Req 7.11); "
        f"got {sorted(named_fields)}"
    )


# --------------------------------------------------------------------------- #
# Part 2 - evaluation/ public-API import scan (Req 1.3)
# --------------------------------------------------------------------------- #


def _engine_public_names() -> frozenset[str]:
    """The set of allowed Engine import names: ``engine.__all__`` at test time."""
    engine = importlib.import_module("engine")
    return frozenset(engine.__all__)


# Two one-off S9 diagnostics are bound by SHA-256 in the approved recovery
# addendum v2 (deviation.diagnostic_evidence), so they cannot be edited. They
# replay engine internals offline and are never imported by the harness.
_HASH_BOUND_DIAGNOSTIC_SCRIPTS = frozenset(
    {
        "evaluation/s9_development/rolling_holder_diagnostic.py",
        "evaluation/s9_development/rolling_holder_mechanism_check.py",
    }
)


def _evaluation_python_files() -> list[Path]:
    """Every ``.py`` file under ``evaluation/`` (recursively), minus the
    hash-bound one-off diagnostics listed above."""
    return sorted(
        path
        for path in _EVALUATION_DIR.rglob("*.py")
        if path.relative_to(_PROJECT_ROOT).as_posix()
        not in _HASH_BOUND_DIAGNOSTIC_SCRIPTS
    )


def _module_level_imports(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    """Return the top-level (module-body) import statements only."""
    return [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]


def _engine_import_violations(allowed_names: frozenset[str]) -> list[str]:
    """Scan ``evaluation/**/*.py`` for forbidden Engine imports (Req 1.3).

    Returns one human-readable line per violation, naming the offending file
    (relative to the project root), source line, and the offending name.

    Rules:

    * ``import engine`` is allowed; ``import engine.<submodule>`` (or
      ``import engine.<sub> as x``) is a violation.
    * ``from engine import <name>`` is allowed only when every ``<name>`` is in
      ``engine.__all__``; an unexported name is a violation.
    * ``from engine.<submodule> import ...`` is a violation.
    * Relative imports (``from . import x``) and imports of modules whose
      top-level package is not ``engine`` are not Engine imports and are ignored.
    """
    violations: list[str] = []

    for path in _evaluation_python_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = path.relative_to(_PROJECT_ROOT)

        for node in _module_level_imports(tree):
            if isinstance(node, ast.Import):
                # ``import a`` / ``import a.b as c`` -- always absolute.
                for alias in node.names:
                    parts = alias.name.split(".")
                    if parts[0] != "engine":
                        continue  # not an Engine import
                    if len(parts) > 1:
                        violations.append(
                            f"{rel}:{node.lineno}: import of Engine submodule "
                            f"{alias.name!r}; evaluation/ may only 'import engine' "
                            "(the public top-level package) (Req 1.3)"
                        )
            else:  # ast.ImportFrom
                # Relative import (``from .`` / ``from ..pkg``) is internal to
                # evaluation/ and allowed.
                if node.level and node.level > 0:
                    continue
                module = node.module or ""
                parts = module.split(".")
                if parts[0] != "engine":
                    continue  # not an Engine import
                if len(parts) > 1:
                    # ``from engine.<submodule> import ...`` -- forbidden.
                    imported = ", ".join(alias.name for alias in node.names)
                    violations.append(
                        f"{rel}:{node.lineno}: import from Engine submodule "
                        f"{module!r} (imports: {imported}); evaluation/ may import "
                        "only names exported by the top-level 'engine' package "
                        "(Req 1.3)"
                    )
                    continue
                # ``from engine import <name>`` -- every name must be exported.
                for alias in node.names:
                    if alias.name == "*":
                        violations.append(
                            f"{rel}:{node.lineno}: 'from engine import *' is not "
                            "allowed; import only names in engine.__all__ "
                            "(Req 1.3)"
                        )
                        continue
                    if alias.name not in allowed_names:
                        violations.append(
                            f"{rel}:{node.lineno}: import of unexported Engine "
                            f"name {alias.name!r}; evaluation/ may import only "
                            f"names in engine.__all__ ({sorted(allowed_names)}) "
                            "(Req 1.3)"
                        )

    return violations


@pytest.mark.criteria("1.3")
def test_evaluation_imports_only_public_engine_api() -> None:
    """(Req 1.3) evaluation/ imports only exported top-level Engine names."""
    files = _evaluation_python_files()
    assert files, f"No Python files found under {_EVALUATION_DIR}; cannot scan."

    allowed_names = _engine_public_names()
    violations = _engine_import_violations(allowed_names)
    assert not violations, (
        "evaluation/ imports an unexported Engine name or an Engine submodule; "
        "the Evaluation_Harness may use only the public top-level engine API "
        "(Req 1.3):\n  - " + "\n  - ".join(violations)
    )
