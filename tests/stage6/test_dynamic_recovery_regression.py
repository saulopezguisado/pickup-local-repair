"""Regression tests for the dynamic-recovery result bugs (Findings 1 & 2).

These are END-TO-END behavioral guards that would have caught the broken
experiment output (recovery_rate = 0.0 everywhere; churn a constant ~121
independent of cancel_prob). Unit tests of the handler/metrics passed while the
*results* were wrong, so these tests assert on the realized metrics of a live
Simulator run at a density where games actually form.

They are deliberately tolerant (small seed counts, loose thresholds) so they are
fast and not flaky, while still failing hard if either bug returns:

- recovery_rate must be DEFINABLE and can exceed 0 when cancellations drive
  formed games below L_j and the Proposed method recovers them (Finding 2 made
  it stuck at 0.0).
- churn must RESPOND to the cancellation rate rather than being a fixed constant
  dominated by arrival back-fill (Finding 1 made it ~121 regardless of p).
"""

from __future__ import annotations

import dataclasses
import statistics

import pytest

from evaluation import generator as gen
from evaluation import simulator as sim
from engine.metrics import dynamic_metrics


def _dense_scenario() -> gen.ScenarioParams:
    """A 500-player scenario in the calibrated partial-formation regime."""
    return gen.ScenarioParams(
        name="reg",
        n_players=500,
        n_games=10,
        bbox=(37.70, -122.52, 37.83, -122.36),
        location="clustered",
        n_clusters=4,
        cluster_sd_mi=2.0,
        mixed_uniform_frac=0.3,
        n_fields=8,
        kickoff_slots=(
            ("weekday_evening", 3.0),
            ("weekend_morning", 1.0),
            ("weekend_afternoon", 1.0),
            ("weekend_evening", 2.0),
        ),
        durations_min=(60, 90, 120),
        formats={"5v5": (8, 10), "7v7": (11, 14), "11v11": (18, 22)},
        format_mix={"5v5": 0.4, "7v7": 0.4, "11v11": 0.2},
        availability="medium",
        horizon_days=7,
        epoch_utc="2025-06-02T00:00:00Z",
    )


def _run(seed: int, cancel_prob: float):
    inst = gen.generate(seed, _dense_scenario())
    cfg = dataclasses.replace(
        inst.config, radius_mi=10.0, tau=0.5, alpha=0.5, gamma=0.25
    )
    inst = dataclasses.replace(inst, config=cfg)
    params = sim.SimParams(
        arrival_rate_per_min=0.1, horizon_min=180.0, cancel_prob=cancel_prob
    )
    r = sim.run(inst, params, seed, "Proposed")
    assert r.failure is None, f"sim failed: {r.failure}"
    games_by_id = {g.id: g for g in inst.games}
    dm = dynamic_metrics(
        r.event_log,
        r.kickoff_formed,
        games_by_id,
        recovery_time_by_game=r.recovery_time_by_game,
    )
    return r, dm


@pytest.mark.criteria("6.5", "11.6")
def test_recovery_rate_is_positive_under_cancellations():
    """At p=0.3, recovery_rate must be defined and >0 on at least one seed.

    Finding 2 made recovery_rate stuck at 0.0 at every p because arrival-path
    recovery was invisible to the metric. A positive recovery_rate here proves
    the pending->arrival recovery is now credited via kickoff_formed.
    """
    defined = []
    for seed in range(1000, 1006):
        _r, dm = _run(seed, cancel_prob=0.3)
        rr = dm["recovery_rate"]
        if not rr.undefined:
            defined.append(rr.value)
    assert defined, "recovery_rate was undefined on every seed (C never populated)"
    assert max(defined) > 0.0, (
        "recovery_rate is 0 on all seeds -- arrival-path recovery is not being "
        "credited (regression of Finding 2)"
    )


@pytest.mark.criteria("6.8")
def test_churn_responds_to_cancellation_rate():
    """Churn at p=0 must differ from churn at p=0.3 (not a fixed constant).

    Finding 1 made churn a constant ~121 dominated by arrival back-fill,
    independent of the cancellation rate. Churn should now reflect recovery
    displacement and move with p.
    """
    def mean_churn(p: float) -> float:
        vals = [self_dm["churn_total"].value for self_dm in
                (_run(seed, p)[1] for seed in range(1000, 1006))]
        return statistics.mean(vals)

    churn_p0 = mean_churn(0.0)
    churn_p30 = mean_churn(0.3)
    # They must not be identical (the old bug produced the same ~121 for both).
    assert churn_p0 != churn_p30, (
        f"churn identical at p=0 and p=0.3 ({churn_p0}) -- churn is not "
        "responding to cancellations (regression of Finding 1)"
    )


@pytest.mark.criteria("6.5")
def test_recovery_rate_undefined_when_no_viable_drop():
    """With p=0 (no cancellations), set C is empty -> recovery_rate undefined.

    Guards the correct 'undefined, never 0' handling (Req 6.11): with no
    cancellations there is nothing to recover, so the rate must be undefined
    rather than a misleading 0.0.
    """
    _r, dm = _run(1000, cancel_prob=0.0)
    assert dm["recovery_rate"].undefined
