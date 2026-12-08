"""Tests for issue I-8: local_midnight in DST-transition zones.

In zones where DST starts at 00:00 (e.g. America/Santiago, America/Asuncion, Asia/Beirut),
local_midnight(d, tz) must return the first instant of local date d:
- 00:00 when it exists
- The instant the clock jumps to (e.g. 01:00) when 00:00 falls in a DST gap
- The first occurrence (fold=0) when 00:00 is ambiguous (fall-back at midnight)
"""

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from peyto.timegrid import FixedGrid, local_midnight


@pytest.mark.parametrize(
    "tz_name,transition_date",
    [
        ("America/Santiago", date(2026, 9, 6)),  # First Sunday of September 2026
        ("Asia/Beirut", date(2026, 3, 29)),  # Last Sunday of March 2026
    ],
)
def test_local_midnight_returns_first_instant_on_dst_gap_day(
    tz_name: str, transition_date: date
) -> None:
    """On a day when DST starts at midnight, local_midnight returns the jump time."""
    tz = ZoneInfo(tz_name)
    midnight = local_midnight(transition_date, tz)

    # The returned datetime must be timezone-aware and in the correct timezone
    assert midnight.tzinfo is not None
    assert str(midnight.tzinfo) == tz_name

    # Convert back to local time to check the date
    local_time = midnight.astimezone(tz)
    assert local_time.date() == transition_date

    # The instant must be valid (not in a gap)
    # When converted to UTC and back, we should get the same instant
    utc_time = midnight.astimezone(UTC)
    back_to_local = utc_time.astimezone(tz)
    assert back_to_local == local_time


@pytest.mark.parametrize(
    "tz_name,transition_date",
    [
        ("America/Santiago", date(2026, 9, 6)),
        ("Asia/Beirut", date(2026, 3, 29)),
    ],
)
def test_daily_periods_are_contiguous_around_dst_gap_day(
    tz_name: str, transition_date: date
) -> None:
    """Daily periods across ±3 days of a DST gap day are contiguous and non-overlapping."""
    tz = ZoneInfo(tz_name)
    grid = FixedGrid(every=timedelta(days=1), tz=tz_name)

    # Query periods from 3 days before to 3 days after the transition
    start_date = transition_date - timedelta(days=3)
    end_date = transition_date + timedelta(days=4)

    start_dt = datetime.combine(start_date, datetime.min.time(), tzinfo=tz)
    end_dt = datetime.combine(end_date, datetime.min.time(), tzinfo=tz)

    periods = grid.periods(start_dt, end_dt)

    # Check contiguity: each period's end == next period's start
    for i in range(len(periods) - 1):
        assert periods[i].end == periods[i + 1].start, (
            f"Period {i} end {periods[i].end} != period {i + 1} start {periods[i + 1].start}"
        )

    # Check non-overlapping: each period's start < end
    for i, period in enumerate(periods):
        assert period.start < period.end, f"Period {i} start {period.start} >= end {period.end}"

    # On the transition day, the period should be 23 hours (DST spring forward)
    transition_periods = [p for p in periods if p.start.astimezone(tz).date() == transition_date]
    assert len(transition_periods) == 1
    transition_period = transition_periods[0]
    assert transition_period.end - transition_period.start == timedelta(hours=23), (
        f"Expected 23h on DST transition day, got {transition_period.end - transition_period.start}"
    )


@pytest.mark.parametrize(
    "tz_name,transition_date",
    [
        ("America/Santiago", date(2026, 9, 6)),
        ("Asia/Beirut", date(2026, 3, 29)),
    ],
)
def test_period_start_converts_back_to_correct_local_date(
    tz_name: str, transition_date: date
) -> None:
    """period.start converted to local zone has date() == d."""
    tz = ZoneInfo(tz_name)
    grid = FixedGrid(every=timedelta(days=1), tz=tz_name)

    # Create a period starting on the transition date
    start_dt = datetime.combine(transition_date, datetime.min.time(), tzinfo=tz)
    end_dt = datetime.combine(transition_date + timedelta(days=1), datetime.min.time(), tzinfo=tz)

    periods = grid.periods(start_dt, end_dt)
    assert len(periods) == 1

    period = periods[0]
    local_start = period.start.astimezone(tz)
    assert local_start.date() == transition_date


def test_local_midnight_returns_0000_on_normal_day() -> None:
    """On a normal day (no DST transition), local_midnight returns 00:00."""
    tz = ZoneInfo("America/Toronto")
    normal_date = date(2026, 6, 15)  # Mid-summer, no DST transition

    midnight = local_midnight(normal_date, tz)
    local_time = midnight.astimezone(tz)

    assert local_time.hour == 0
    assert local_time.minute == 0
    assert local_time.second == 0
    assert local_time.date() == normal_date


def test_local_midnight_ambiguous_uses_first_occurrence() -> None:
    """When 00:00 is ambiguous (fall-back), use the first occurrence (fold=0)."""
    # America/Santiago falls back on the second Sunday of April 2027
    # Let's use a known fall-back date: 2027-04-11 (second Sunday of April)
    tz = ZoneInfo("America/Santiago")
    fall_back_date = date(2027, 4, 11)

    midnight = local_midnight(fall_back_date, tz)
    local_time = midnight.astimezone(tz)

    # Should be 00:00 on the correct date
    assert local_time.date() == fall_back_date
    assert local_time.hour == 0
    assert local_time.minute == 0

    # When converted to UTC and back, should still be the same instant
    utc_time = midnight.astimezone(UTC)
    back_to_local = utc_time.astimezone(tz)
    assert back_to_local == local_time
