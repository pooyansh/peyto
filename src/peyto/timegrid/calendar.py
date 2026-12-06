"""Calendar grids: one period per listed day, or intraday bars within a session."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from peyto.timegrid.durations import parse_duration
from peyto.timegrid.period import DAY, GridError, Period, local_midnight, to_utc

__all__ = ["CalendarGrid", "CalendarSource", "InMemoryCalendarSource", "from_config"]


class CalendarSource(Protocol):
    """Provides the listed days of a named calendar."""

    def days(self, name: str) -> Sequence[date]:
        """Listed days of calendar ``name``."""
        ...


class InMemoryCalendarSource:
    """Calendar source backed by a mapping of name to dates."""

    def __init__(self, mapping: Mapping[str, Iterable[date]]) -> None:
        self._data = {k: tuple(sorted(set(v))) for k, v in mapping.items()}

    def days(self, name: str) -> Sequence[date]:
        """Listed days of calendar ``name``.

        Raises:
            GridError: If the calendar is unknown.
        """
        try:
            return self._data[name]
        except KeyError:
            raise GridError(f"unknown calendar {name!r}; known: {sorted(self._data)}") from None


class CalendarGrid:
    """Grid over listed days.

    Daily mode (``every is None``): ``[local midnight d, local midnight d+1)`` per day.
    Session mode: bars of size ``every`` from session open while ``bar_end <= close``.

    Raises:
        ValueError: If ``every`` is given without ``session``, ``every <= 0``, or the session
            open is not before close.
    """

    def __init__(
        self,
        days: Iterable[date],
        tz: str,
        every: timedelta | None = None,
        session: tuple[time, time] | None = None,
    ) -> None:
        if every is not None and session is None:
            raise ValueError("bars ('every') require a session")
        if every is not None and every <= timedelta(0):
            raise ValueError("every must be positive")
        if session is not None and session[0] >= session[1]:
            raise ValueError("session open must be before close")
        self.tz = ZoneInfo(tz)
        self.days = tuple(sorted(set(days)))
        self.every = every
        self.session = session
        self._all: tuple[Period, ...] | None = None
        self._starts: list[datetime] = []

    def _day_periods(self, d: date) -> list[Period]:
        if self.session is None:
            return [Period(local_midnight(d, self.tz), local_midnight(d + DAY, self.tz))]
        open_t, close_t = self.session
        open_utc = datetime.combine(d, open_t, tzinfo=self.tz).astimezone(UTC)
        close_utc = datetime.combine(d, close_t, tzinfo=self.tz).astimezone(UTC)
        step = self.every if self.every is not None else close_utc - open_utc
        out: list[Period] = []
        s = open_utc
        while s + step <= close_utc:
            out.append(Period(s, s + step))
            s += step
        return out

    def _table(self) -> tuple[tuple[Period, ...], list[datetime]]:
        """All periods and their UTC starts, built once on first use."""
        if self._all is None:
            built = tuple(p for d in self.days for p in self._day_periods(d))
            self._starts = [p.start for p in built]
            self._all = built
        return self._all, self._starts

    def periods(self, start: datetime, end: datetime) -> tuple[Period, ...]:
        """Periods whose start lies in ``[start, end)``."""
        everything, starts = self._table()
        lo = bisect_left(starts, to_utc(start))
        hi = bisect_left(starts, to_utc(end))
        return everything[lo:hi]

    def after(self, t: datetime, n: int) -> tuple[Period, ...]:
        """Up to ``n`` periods with start strictly after ``t``."""
        everything, starts = self._table()
        i = bisect_right(starts, to_utc(t))
        return everything[i : i + n]

    def before(self, t: datetime, n: int) -> tuple[Period, ...]:
        """The latest (up to) ``n`` periods with start strictly before ``t``, ordered."""
        everything, starts = self._table()
        i = bisect_left(starts, to_utc(t))
        return everything[max(0, i - n) : i]

    def period_starting(self, t: datetime) -> Period | None:
        """The period starting exactly at ``t``, if any."""
        everything, starts = self._table()
        t = to_utc(t)
        i = bisect_left(starts, t)
        return everything[i] if i < len(starts) and starts[i] == t else None


def from_config(
    cfg: Mapping[str, Any], tz: str, calendars: CalendarSource | None = None
) -> CalendarGrid:
    """Build from ``{kind: calendar, calendar: name, [every: "10m", session: {open, close}]}``."""
    if calendars is None:
        raise GridError("calendar grid requires a calendar source")
    if "calendar" not in cfg:
        raise GridError("calendar grid requires 'calendar'")
    every = parse_duration(str(cfg["every"])) if "every" in cfg else None
    session: tuple[time, time] | None = None
    if "session" in cfg:
        s = cfg["session"]
        session = (time.fromisoformat(s["open"]), time.fromisoformat(s["close"]))
    return CalendarGrid(calendars.days(str(cfg["calendar"])), tz, every, session)
