"""Arrival window for the dynamic simulation (decision D5b, revised 2026-11-10).

Arrivals are a Poisson process over [origin, latest kickoff). The earlier v3 window ended at the
first kickoff, which left most cancelled Games with nobody to refill them. This test pins the
revised window and the expected count of about 50 arrivals per run on the baseline scenario.
"""

from __future__ import annotations

import statistics
import tomllib
from pathlib import Path

from evaluation import generator as gen
from evaluation import simulator as sim
from evaluation.runner import _scenario_from

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "evaluation" / "configs" / "baseline.toml"
LAMBDA = 0.0063  # per minute: about 50 expected arrivals over the baseline window (D5)
H_MIN = 180.0


def _stream(seed: int):
    cfg = tomllib.loads(BASELINE.read_text(encoding="utf-8"))
    inst = gen.generate(seed, _scenario_from(cfg["scenario"]))
    params = sim.SimParams(arrival_rate_per_min=LAMBDA, horizon_min=H_MIN, cancel_prob=0.0)
    return sim.sample_event_stream(inst, params, seed)


def test_arrivals_lie_inside_origin_to_latest_kickoff():
    for seed in range(1000, 1010):
        stream = _stream(seed)
        arrivals = [e.time_s for e in stream.events if e.kind == "arrive_player"]
        assert arrivals, "the baseline should produce arrivals"
        assert all(stream.origin_s <= t < stream.latest_kickoff_s for t in arrivals)


def test_arrivals_continue_after_the_first_kickoff():
    """The point of the revision: arrivals are not confined to the 3 hours before game one."""
    late_seen = 0
    for seed in range(1000, 1010):
        stream = _stream(seed)
        first_kickoff_s = stream.origin_s + int(H_MIN * 60)
        late_seen += sum(
            1 for e in stream.events if e.kind == "arrive_player" and e.time_s > first_kickoff_s
        )
    assert late_seen > 0


def test_mean_arrivals_per_run_is_near_fifty():
    counts = [
        sum(1 for e in _stream(seed).events if e.kind == "arrive_player")
        for seed in range(1000, 1040)
    ]
    assert 40 <= statistics.mean(counts) <= 60
