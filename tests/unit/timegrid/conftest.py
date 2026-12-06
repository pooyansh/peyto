"""Shared fixtures for timegrid tests."""

from __future__ import annotations

from datetime import date, time, timedelta

import pytest

from peyto.timegrid import CalendarGrid, InMemoryCalendarSource

HOLIDAYS = {date(2026, 12, 25), date(2026, 12, 28)}
TZ = "America/Toronto"


def market_days() -> list[date]:
    d, out = date(2026, 11, 2), []
    while d <= date(2027, 1, 31):
        if d.weekday() < 5 and d not in HOLIDAYS:
            out.append(d)
        d += timedelta(days=1)
    return out


@pytest.fixture
def calendars() -> InMemoryCalendarSource:
    return InMemoryCalendarSource({"tsx": market_days()})


@pytest.fixture
def daily_grid() -> CalendarGrid:
    return CalendarGrid(market_days(), tz=TZ)


@pytest.fixture
def session_grid() -> CalendarGrid:
    return CalendarGrid(
        market_days(), tz=TZ, every=timedelta(minutes=10), session=(time(9, 30), time(16, 0))
    )
