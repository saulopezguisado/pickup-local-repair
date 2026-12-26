"""Scoped substitution of ``evaluation.simulator.sample_event_stream`` (design P2; R6.16, R6.21).

The attribute is replaced only inside the fresh worker process of a Replication of
``S10_AR_PEAK`` or ``S10_AR_BURST``, only for the duration of the call to
``evaluation.simulator.run``, and is restored in a ``finally`` block. The parent process
never substitutes anything. ``evaluation/simulator.py`` is not changed.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator

from evaluation import simulator as sim

#: The frozen sampler as captured when this module is first imported.
ORIGINAL_SAMPLER = sim.sample_event_stream


class SubstitutionError(RuntimeError):
    """The sampler attribute was not the original where it had to be."""


def assert_original_in_place() -> None:
    """Fail unless the simulator's sampler is the original function object (R6.21)."""
    if sim.sample_event_stream is not ORIGINAL_SAMPLER:
        raise SubstitutionError("evaluation.simulator.sample_event_stream is not the original sampler")


@contextmanager
def substituted_event_stream(builder: Callable) -> Iterator[None]:
    """Replace the sampler by ``builder`` for the duration of the ``with`` block.

    ``builder`` has the frozen signature ``(inst, params, seed)``. The original is recorded,
    checked against the import-time original, restored in ``finally`` and checked again.
    """
    original = sim.sample_event_stream
    if original is not ORIGINAL_SAMPLER:
        raise SubstitutionError(
            "refusing to substitute: the sampler is already not the original function"
        )
    sim.sample_event_stream = builder
    try:
        yield
    finally:
        sim.sample_event_stream = original
        if sim.sample_event_stream is not ORIGINAL_SAMPLER:  # pragma: no cover - defensive
            raise SubstitutionError("the original sampler was not restored")
