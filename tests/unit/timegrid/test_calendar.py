from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from peyto.timegrid import CalendarGrid, last_complete, next_periods

TOR = ZoneInfo("America/Toronto")


def test_daily_origin_morning_is_previous_day(daily_grid: CalendarGrid) -> None:
    o = last_complete(daily_grid, datetime(2026, 12, 8, 11, 15, tzinfo=UTC), timedelta(hours=6))
    assert o.start == datetime(2026, 12, 7, 0, 0, tzinfo=TOR)


def test_daily_origin_evening_still_monday(daily_grid: CalendarGrid) -> None:
    o = last_complete(daily_grid, datetime(2026, 12, 9, 1, 0, tzinfo=UTC), timedelta(hours=6))
    assert o.start == datetime(2026, 12, 7, 0, 0, tzinfo=TOR)


def test_daily_origin_after_holidays(daily_grid: CalendarGrid) -> None:
    o = last_complete(daily_grid, datetime(2026, 12, 29, 11, 15, tzinfo=UTC), timedelta(hours=6))
    assert o.start == datetime(2026, 12, 24, 0, 0, tzinfo=TOR)


def test_next_periods_skip_holidays(daily_grid: CalendarGrid) -> None:
    start = datetime(2026, 12, 24, tzinfo=TOR)
    got = [p.start.astimezone(TOR).date() for p in next_periods(daily_grid, start, 3)]
    assert got == [date(2026, 12, 29), date(2026, 12, 30), date(2026, 12, 31)]


def test_session_grid_bar_count(session_grid: CalendarGrid) -> None:
    ps = session_grid.periods(
        datetime(2026, 12, 7, 0, tzinfo=TOR), datetime(2026, 12, 8, 0, tzinfo=TOR)
    )
    assert len(ps) == 39


def test_session_bar_after_last_bar_is_next_open(session_grid: CalendarGrid) -> None:
    nxt = next_periods(session_grid, datetime(2026, 12, 7, 15, 50, tzinfo=TOR), 1)[0]
    assert nxt.start == datetime(2026, 12, 8, 9, 30, tzinfo=TOR)


def test_session_origin_next_morning(session_grid: CalendarGrid) -> None:
    o = last_complete(session_grid, datetime(2026, 12, 8, 9, 31, tzinfo=TOR), timedelta(minutes=2))
    assert o.start == datetime(2026, 12, 7, 15, 50, tzinfo=TOR)


def test_every_without_session_rejected() -> None:
    with pytest.raises(ValueError):
        CalendarGrid([date(2026, 12, 7)], tz="UTC", every=timedelta(minutes=10))


def test_session_open_not_before_close_rejected() -> None:
    with pytest.raises(ValueError):
        CalendarGrid([date(2026, 12, 7)], tz="UTC", session=(time(16, 0), time(9, 30)))
