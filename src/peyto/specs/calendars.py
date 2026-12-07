"""Calendar source backed by ``core.calendars``."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

import psycopg

from peyto.timegrid import GridError

__all__ = ["PostgresCalendarSource"]


class PostgresCalendarSource:
    """Reads the listed days of a named calendar from ``core.calendars``.

    Implements ``peyto.timegrid.CalendarSource``. Results are cached per instance, so
    create one per request or validation run, not one per process.
    """

    def __init__(self, conn: psycopg.Connection[Any]) -> None:
        self._conn = conn
        self._cache: dict[str, tuple[date, ...]] = {}

    def days(self, name: str) -> Sequence[date]:
        """Listed days of calendar ``name``, ascending.

        Raises:
            GridError: If no days are stored under ``name``.
        """
        cached = self._cache.get(name)
        if cached is None:
            rows = self._conn.execute(
                "SELECT day FROM core.calendars WHERE name = %s ORDER BY day", (name,)
            ).fetchall()
            if not rows:
                raise GridError(f"unknown calendar {name!r}")
            cached = tuple(row[0] for row in rows)
            self._cache[name] = cached
        return cached
