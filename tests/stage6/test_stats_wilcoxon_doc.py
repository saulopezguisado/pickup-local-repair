"""Reproduce the SciPy ``scipy.stats.wilcoxon`` worked example (Req 15.9).

Requirement 15.9 requires the Stats_Module test suite to reproduce the Wilcoxon
worked example in the SciPy ``scipy.stats.wilcoxon`` documentation to within
1e-9 absolute tolerance of the published statistic and p-value; if either value
falls outside the tolerance the test fails.

Worked example (two-sided test), copied from the SciPy documentation page:

    doc URL: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html

The documentation's example uses the cross- vs self-fertilized corn-plant
height differences from Wilcoxon (1945):

    >>> d = [6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75]
    >>> from scipy.stats import wilcoxon
    >>> res = wilcoxon(d)
    >>> res.statistic, res.pvalue
    (24.0, 0.041259765625)

The pinned SciPy version for this project is 1.18.1 (see ``requirements.txt``;
the version gate in ``tests/conftest.py`` aborts the session if the installed
version differs). The documentation page served at the URL above renders the
"v1.18.x Manual" and the example data arrays are the stable part of that page.
To tie the reference values to the *exact* pinned build, this test also calls
``scipy.stats.wilcoxon`` directly on the documented input data and confirms the
published constants (24.0, 0.041259765625) are reproduced by the installed
1.18.1 build before asserting that ``evaluation.stats.wilcoxon_pair`` reproduces
them too. Both the published-constant check and the ``wilcoxon_pair`` check use
a 1e-9 absolute tolerance (Req 15.9).

These are fixed-worked-example assertions, so there is no Hypothesis here.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata

import pytest
from scipy.stats import wilcoxon

from evaluation.stats import wilcoxon_pair

# --------------------------------------------------------------------------- #
# The published worked example (copied verbatim from the SciPy doc page).
# --------------------------------------------------------------------------- #

# Source: scipy.stats.wilcoxon documentation, "Examples" section.
DOC_URL = (
    "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html"
)

# Pinned SciPy build the published constants below were confirmed against.
PINNED_SCIPY_VERSION = "1.18.1"

# The cross- vs self-fertilized corn-plant height differences from the doc page.
DOC_DIFFERENCES = [6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75]

# Published two-sided result from the doc page: ``res.statistic, res.pvalue``.
DOC_STATISTIC = 24.0
DOC_PVALUE = 0.041259765625

# Req 15.9 tolerance.
TOLERANCE = 1e-9


@pytest.mark.criteria("15.9")
def test_pinned_scipy_version_matches() -> None:
    """The reference values are tied to the pinned SciPy build (Req 18.2 context).

    The version gate in ``conftest.py`` already aborts the session on a mismatch;
    this assertion documents, at the point of use, which build the published
    constants in this module were confirmed against.
    """
    assert importlib_metadata.version("scipy") == PINNED_SCIPY_VERSION


@pytest.mark.criteria("15.9")
def test_scipy_reproduces_published_constants() -> None:
    """The installed SciPy reproduces the doc page's published two-sided result.

    Calling ``scipy.stats.wilcoxon`` directly on the documented input data must
    reproduce the published statistic (24.0) and p-value (0.041259765625) within
    1e-9 (Req 15.9). This anchors the published constants to the exact pinned
    build before the ``wilcoxon_pair`` wrapper is checked below.
    """
    res = wilcoxon(DOC_DIFFERENCES, alternative="two-sided")
    assert abs(float(res.statistic) - DOC_STATISTIC) <= TOLERANCE
    assert abs(float(res.pvalue) - DOC_PVALUE) <= TOLERANCE


@pytest.mark.criteria("15.9")
def test_wilcoxon_pair_reproduces_doc_example() -> None:
    """``wilcoxon_pair`` reproduces the doc worked example within 1e-9 (Req 15.9).

    ``wilcoxon_pair`` operates on two paired samples and tests the rounded
    per-seed differences ``round(a - b, decimals)``. Feeding the documented
    differences as ``a`` against an all-zero ``b`` (with ``decimals`` high enough
    that the integer differences are unchanged) makes the wrapper run the exact
    two-sided test from the doc page. Its statistic and p-value must match the
    published values within 1e-9 absolute tolerance; otherwise the test fails.
    """
    zeros = [0] * len(DOC_DIFFERENCES)
    result = wilcoxon_pair(
        DOC_DIFFERENCES,
        zeros,
        decimals=9,
        zero_method="wilcox",
    )

    assert result.status == "tested"
    assert result.statistic is not None
    assert result.p_uncorrected is not None
    assert abs(result.statistic - DOC_STATISTIC) <= TOLERANCE
    assert abs(result.p_uncorrected - DOC_PVALUE) <= TOLERANCE
