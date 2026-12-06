"""Shared weekday/market calendars and grids for tests and examples."""

from __future__ import annotations

from collections.abc import Collection
from datetime import date, time, timedelta

from peyto.timegrid import CalendarGrid

__all__ = [
    "MARKET_HOLIDAYS",
    "MARKET_TZ",
    "daily_market_grid",
    "market_days",
    "session_market_grid",
    "weekdays",
]

MARKET_TZ = "America/Toronto"
MARKET_HOLIDAYS = frozenset({date(2026, 12, 25), date(2026, 12, 28)})
_MARKET_FIRST = date(2026, 11, 2)
_MARKET_LAST = date(2027, 1, 31)
_WEEKDAY_LIMIT = 5
_SESSION = (time(9, 30), time(16, 0))
_SESSION_STEP = timedelta(minutes=10)


def weekdays(first: date, last: date, exclude: Collection[date] = ()) -> list[date]:
    """Monday-to-Friday dates from ``first`` to ``last`` inclusive, minus ``exclude``."""
    n_days = (last - first).days + 1
    days = (first + timedelta(days=i) for i in range(n_days))
    return [d for d in days if d.weekday() < _WEEKDAY_LIMIT and d not in exclude]


def market_days() -> list[date]:
    """Trading days 2026-11-02..2027-01-31: weekdays minus the Christmas holidays."""
    return weekdays(_MARKET_FIRST, _MARKET_LAST, MARKET_HOLIDAYS)


def daily_market_grid() -> CalendarGrid:
    """One period per trading day in America/Toronto."""
    return CalendarGrid(market_days(), tz=MARKET_TZ)


def session_market_grid() -> CalendarGrid:
    """10-minute periods during the 09:30-16:00 session of each trading day."""
    return CalendarGrid(market_days(), tz=MARKET_TZ, every=_SESSION_STEP, session=_SESSION)
