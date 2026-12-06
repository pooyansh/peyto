"""Calendar grids: one period per listed day, or intraday bars within a session."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from peyto.timegrid.durations import parse_duration
from peyto.timegrid.period import GridError, Period, require_aware

__all__ = ["CalendarGrid", "CalendarSource", "InMemoryCalendarSource", "from_config"]

_DAY = timedelta(days=1)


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

    def _midnight(self, d: date) -> datetime:
        return datetime.combine(d, time(0), tzinfo=self.tz)

    def _day_periods(self, d: date) -> tuple[Period, ...]:
        if self.session is None:
            return (Period(self._midnight(d), self._midnight(d + _DAY)),)
        assert self.every is not None or self.session is not None
        open_t, close_t = self.session
        open_utc = datetime.combine(d, open_t, tzinfo=self.tz).astimezone(UTC)
        close_utc = datetime.combine(d, close_t, tzinfo=self.tz).astimezone(UTC)
        step = self.every if self.every is not None else close_utc - open_utc
        out: list[Period] = []
        s = open_utc
        while s + step <= close_utc:
            out.append(Period(s.astimezone(self.tz), (s + step).astimezone(self.tz)))
            s += step
        return tuple(out)

    def periods(self, start: datetime, end: datetime) -> tuple[Period, ...]:
        """Periods whose start lies in ``[start, end)``."""
        require_aware(start, end)
        lo = start.astimezone(self.tz).date() - _DAY
        hi = end.astimezone(self.tz).date()
        i = bisect_left(self.days, lo)
        out: list[Period] = []
        while i < len(self.days) and self.days[i] <= hi:
            out.extend(p for p in self._day_periods(self.days[i]) if start <= p.start < end)
            i += 1
        return tuple(out)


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
