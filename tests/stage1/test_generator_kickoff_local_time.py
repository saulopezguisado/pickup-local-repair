"""Stage 1 tests for the local-time kickoff windows (Req 7.5, decision D24).

``KICKOFF_SLOT_DEFS`` gives wall-clock hours in America/Los_Angeles. The Generator
converts each local day's window to UTC with zoneinfo. These tests cover a horizon
that crosses the 2024 spring-forward date (10 March) and fall-back date (3 November).
Every expected UTC instant is computed in the test from zoneinfo. None is typed in
from memory.
"""

from __future__ import annotations

import tomllib
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from evaluation import generator as gen

ROOT = Path(__file__).resolve().parents[2]
UTC = timezone.utc
LOS_ANGELES = ZoneInfo("America/Los_Angeles")
_SECONDS_PER_DAY = 86_400

# Crosses the spring-forward date (2024-03-10) and the fall-back date (2024-11-03).
_CROSSING_EPOCH = datetime(2024, 3, 1, tzinfo=UTC)
_CROSSING_DAYS = 280


def _utc_s(dt: datetime) -> int:
    return int(dt.timestamp())


def _local_s(day: date, hour: int) -> int:
    """UTC Engine_Time seconds of local wall-clock ``hour`` on ``day``, via zoneinfo."""
    return _utc_s(datetime(day.year, day.month, day.day, hour, tzinfo=LOS_ANGELES))


def _horizon_end(epoch: datetime, days: int) -> int:
    return _utc_s(epoch) + days * _SECONDS_PER_DAY


def _baseline_epoch_and_horizon() -> tuple[datetime, int]:
    """The baseline ``epoch_utc`` and ``horizon_days``, read from baseline.toml.

    The file is read the same way as in ``tests/stage6/test_dynamic_arrival_feasibility.py``,
    so these tests follow the config value and do not copy it.
    """
    raw = tomllib.loads((ROOT / "evaluation" / "configs" / "baseline.toml").read_text(encoding="utf-8"))
    scenario = raw["scenario"]
    epoch = datetime.fromisoformat(scenario["epoch_utc"].replace("Z", "+00:00"))
    return epoch, int(scenario["horizon_days"])


@pytest.mark.criteria("7.5")
def test_evening_window_moves_by_one_utc_hour_across_spring_forward():
    """Saturday 9 March 2024 is PST and Sunday 10 March 2024 is PDT (D24).

    The 18:00 to 22:00 local window is 4 hours long on both sides, and the gap between
    the two 18:00 starts in UTC is one hour less than 24 hours.
    """
    windows = gen._kickoff_candidate_windows(
        _utc_s(_CROSSING_EPOCH), _CROSSING_DAYS, "weekend_evening"
    )
    before = (_local_s(date(2024, 3, 9), 18), _local_s(date(2024, 3, 9), 22))
    after = (_local_s(date(2024, 3, 10), 18), _local_s(date(2024, 3, 10), 22))
    assert before in windows
    assert after in windows

    off_before = datetime.fromtimestamp(before[0], LOS_ANGELES).utcoffset()
    off_after = datetime.fromtimestamp(after[0], LOS_ANGELES).utcoffset()
    assert off_before != off_after, "the two dates must straddle the transition"
    assert before[1] - before[0] == 4 * 3600
    assert after[1] - after[0] == 4 * 3600
    gap = after[0] - before[0]
    assert gap == _SECONDS_PER_DAY - (off_after - off_before).total_seconds()


@pytest.mark.criteria("7.5")
def test_evening_window_moves_by_one_utc_hour_across_fall_back():
    """Saturday 2 November 2024 is PDT and Sunday 3 November 2024 is PST (D24).

    The UTC gap between the two 18:00 starts is one hour more than 24 hours.
    """
    windows = gen._kickoff_candidate_windows(
        _utc_s(_CROSSING_EPOCH), _CROSSING_DAYS, "weekend_evening"
    )
    before = (_local_s(date(2024, 11, 2), 18), _local_s(date(2024, 11, 2), 22))
    after = (_local_s(date(2024, 11, 3), 18), _local_s(date(2024, 11, 3), 22))
    assert before in windows
    assert after in windows

    off_before = datetime.fromtimestamp(before[0], LOS_ANGELES).utcoffset()
    off_after = datetime.fromtimestamp(after[0], LOS_ANGELES).utcoffset()
    assert off_before != off_after, "the two dates must straddle the transition"
    assert before[1] - before[0] == 4 * 3600
    assert after[1] - after[0] == 4 * 3600
    gap = after[0] - before[0]
    assert gap == _SECONDS_PER_DAY - (off_after - off_before).total_seconds()


@pytest.mark.criteria("7.5")
@pytest.mark.parametrize("label", sorted(gen.KICKOFF_SLOT_DEFS))
def test_every_window_in_the_crossing_horizon_matches_zoneinfo(label: str):
    """Each allowed local day gives the zoneinfo window, and no other window is kept.

    The expected list is built day by day from zoneinfo. Local days one day either side
    of the horizon are also checked, the same as the Generator does.
    """
    weekdays, hour_lo, hour_hi = gen.KICKOFF_SLOT_DEFS[label]
    epoch_s = _utc_s(_CROSSING_EPOCH)
    end_s = _horizon_end(_CROSSING_EPOCH, _CROSSING_DAYS)
    epoch_day = _CROSSING_EPOCH.astimezone(LOS_ANGELES).date()

    expected = []
    for offset in range(-1, _CROSSING_DAYS + 1):
        day = epoch_day + timedelta(days=offset)
        if day.weekday() not in weekdays:
            continue
        lo = _local_s(day, int(hour_lo))
        hi = _local_s(day, int(hour_hi))
        if epoch_s <= lo and hi <= end_s:
            expected.append((lo, hi))

    assert list(gen._kickoff_candidate_windows(epoch_s, _CROSSING_DAYS, label)) == expected
    assert expected, "the crossing horizon must hold at least one window for every slot"


@pytest.mark.criteria("7.5")
def test_sampled_kickoffs_fall_in_the_local_slot_on_both_sides_of_both_transitions():
    """Sampled kickoffs convert back to a local weekday and hour inside the slot (D24).

    A grid of day and second draws covers every candidate window. Both PST and PDT
    instants must occur, so the check exercises both offsets.
    """
    epoch_s = _utc_s(_CROSSING_EPOCH)
    end_s = _horizon_end(_CROSSING_EPOCH, _CROSSING_DAYS)
    offsets_seen: set[timedelta] = set()
    for label, (weekdays, hour_lo, hour_hi) in gen.KICKOFF_SLOT_DEFS.items():
        for i in range(200):
            for sec_draw in (0.0, 0.5, 0.999999):
                s = gen._sample_kickoff_second(epoch_s, _CROSSING_DAYS, label, i / 200, sec_draw)
                assert epoch_s <= s < end_s
                local = datetime.fromtimestamp(s, UTC).astimezone(LOS_ANGELES)
                local_s = local.hour * 3600 + local.minute * 60 + local.second
                assert local.weekday() in weekdays, (label, local)
                assert hour_lo * 3600 <= local_s < hour_hi * 3600, (label, local)
                offsets_seen.add(local.utcoffset())
    assert offsets_seen == {timedelta(hours=-8), timedelta(hours=-7)}


@pytest.mark.criteria("7.5")
def test_baseline_epoch_day_zero_is_its_los_angeles_calendar_date():
    """Day 0 of the baseline horizon is Monday 2 June 2025 in America/Los_Angeles (D24, V3.A22).

    The epoch is read from baseline.toml. It must be local midnight on a Monday. zoneinfo
    gives its Los Angeles date and time. The first weekday-evening window starts on that
    Monday and lies inside the horizon.
    """
    epoch, horizon_days = _baseline_epoch_and_horizon()
    local_epoch = epoch.astimezone(LOS_ANGELES)
    assert local_epoch.date() == date(2025, 6, 2)
    assert local_epoch.weekday() == 0, "day 0 must be a Monday"
    assert local_epoch.time() == time(0, 0), "the epoch must be local midnight"

    windows = gen._kickoff_candidate_windows(_utc_s(epoch), horizon_days, "weekday_evening")
    assert windows[0] == (_local_s(date(2025, 6, 2), 18), _local_s(date(2025, 6, 2), 22))
    assert windows[0][0] >= _utc_s(epoch)


@pytest.mark.criteria("7.5")
def test_baseline_horizon_holds_full_local_windows_for_both_weekend_days():
    """The 7-day baseline horizon holds full windows on Saturday 7 and Sunday 8 June 2025 (D24, V3.A22).

    Each window is the slot's local hours on that day, converted to UTC with zoneinfo.
    The epoch and horizon are read from baseline.toml. With the Monday start, each weekend
    slot has a window on both weekend days, so weekend_afternoon has two windows, not one.
    weekday_evening has the five windows of Monday 2 to Friday 6 June and no weekend window.
    """
    epoch, horizon_days = _baseline_epoch_and_horizon()
    assert horizon_days == 7
    epoch_s = _utc_s(epoch)
    weekend_days = (date(2025, 6, 7), date(2025, 6, 8))
    weekdays = tuple(date(2025, 6, 2) + timedelta(days=i) for i in range(5))

    def expected(days, label: str) -> list[tuple[int, int]]:
        _, hour_lo, hour_hi = gen.KICKOFF_SLOT_DEFS[label]
        return [(_local_s(d, int(hour_lo)), _local_s(d, int(hour_hi))) for d in days]

    for label in ("weekend_morning", "weekend_afternoon", "weekend_evening"):
        windows = gen._kickoff_candidate_windows(epoch_s, horizon_days, label)
        assert list(windows) == expected(weekend_days, label), label

    assert len(gen._kickoff_candidate_windows(epoch_s, horizon_days, "weekend_afternoon")) == 2

    windows = gen._kickoff_candidate_windows(epoch_s, horizon_days, "weekday_evening")
    assert list(windows) == expected(weekdays, "weekday_evening")


@pytest.mark.criteria("7.5")
@pytest.mark.parametrize(
    "epoch_utc",
    ["2024-05-31T00:00:00Z", "2025-06-02T00:00:00Z", "2024-03-09T12:00:00Z"],
)
@pytest.mark.parametrize("horizon_days", [1, 2, 3, 5, 7])
def test_short_horizons_keep_every_kickoff_inside_the_horizon(epoch_utc: str, horizon_days: int):
    """A horizon too short to hold a slot's weekdays still keeps kickoffs inside it (Req 7.5)."""
    epoch = datetime.fromisoformat(epoch_utc.replace("Z", "+00:00"))
    epoch_s = _utc_s(epoch)
    end_s = _horizon_end(epoch, horizon_days)
    for label in gen.KICKOFF_SLOT_DEFS:
        for i in range(50):
            for sec_draw in (0.0, 0.999999):
                s = gen._sample_kickoff_second(epoch_s, horizon_days, label, i / 50, sec_draw)
                assert epoch_s <= s < end_s, (label, epoch_utc, horizon_days, s)
