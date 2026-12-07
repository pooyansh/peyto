"""Day-list helpers for building calendars."""

from __future__ import annotations

from collections.abc import Collection
from datetime import date, timedelta

__all__ = ["weekdays"]

_WEEKDAY_LIMIT = 5


def weekdays(first: date, last: date, exclude: Collection[date] = ()) -> list[date]:
    """Monday-to-Friday dates from ``first`` to ``last`` inclusive, minus ``exclude``."""
    n_days = (last - first).days + 1
    days = (first + timedelta(days=i) for i in range(n_days))
    return [d for d in days if d.weekday() < _WEEKDAY_LIMIT and d not in exclude]
