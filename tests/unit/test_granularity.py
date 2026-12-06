"""Granularity decision from the grid alone: sub-daily → day partitions, daily+ → month."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

import pytest

from peyto.partitions import granularity_from_grid
from peyto.timegrid import CalendarGrid, FixedGrid

AT = datetime(2026, 12, 6, tzinfo=UTC)


def _weekdays_around(at: datetime) -> list[date]:
    return [
        at.date() + timedelta(days=k)
        for k in range(-7, 8)
        if (at.date() + timedelta(days=k)).weekday() < 5
    ]


def test_ten_minute_fixed_grid_is_day() -> None:
    assert granularity_from_grid(FixedGrid(timedelta(minutes=10), "UTC"), AT) == "day"


def test_daily_fixed_grid_is_month() -> None:
    assert granularity_from_grid(FixedGrid(timedelta(days=1), "America/Toronto"), AT) == "month"


def test_weekday_calendar_is_month() -> None:
    grid = CalendarGrid(_weekdays_around(AT), "America/Toronto")
    assert granularity_from_grid(grid, AT) == "month"


def test_session_bars_are_day() -> None:
    grid = CalendarGrid(
        _weekdays_around(AT),
        "America/New_York",
        timedelta(minutes=10),
        (time(9, 30), time(16, 0)),
    )
    assert granularity_from_grid(grid, AT) == "day"


def test_36h_fixed_grid_is_month() -> None:
    # 36 h >= 24 h: coarser than daily still gets month partitions.
    assert granularity_from_grid(FixedGrid(timedelta(hours=36), "UTC"), AT) == "month"


def test_daily_grid_on_dst_day_is_still_month() -> None:
    # 2026-03-08 springs forward in Toronto: the local day is 23 h of elapsed time but
    # one whole calendar day, so it must not read as sub-daily.
    at = datetime(2026, 3, 8, tzinfo=UTC)
    assert granularity_from_grid(FixedGrid(timedelta(days=1), "America/Toronto"), at) == "month"


def test_sparse_calendar_widens_the_sample() -> None:
    # Monthly-listed days: the ±2 d sample around AT is empty, wider windows find Dec 1.
    grid = CalendarGrid([date(2026, 11, 1), date(2026, 12, 1), date(2027, 1, 1)], "UTC")
    assert granularity_from_grid(grid, AT) == "month"


def test_no_periods_near_at_raises() -> None:
    # Listed days ~27 years away: beyond any reasonable sample window.
    grid = CalendarGrid([date(2000, 1, 3)], "UTC")
    with pytest.raises(ValueError, match="no grid periods"):
        granularity_from_grid(grid, AT)


def test_empty_calendar_raises() -> None:
    with pytest.raises(ValueError, match="no grid periods"):
        granularity_from_grid(CalendarGrid([], "UTC"), AT)


def test_naive_at_raises() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        granularity_from_grid(FixedGrid(timedelta(days=1), "UTC"), datetime(2026, 12, 6))
