"""Fixed-step grids: UTC-anchored sub-daily steps or local-calendar whole-day steps."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from peyto.timegrid.durations import parse_duration
from peyto.timegrid.period import GridError, Period, require_aware

if TYPE_CHECKING:
    from peyto.timegrid.calendar import CalendarSource

__all__ = ["FixedGrid", "from_config"]

_DAY = timedelta(days=1)
_DEFAULT_ANCHOR = datetime(2000, 1, 1, tzinfo=UTC)


class FixedGrid:
    """Periods of constant length ``every``.

    Whole-day ``every`` steps over local calendar dates (local midnight to local midnight, so
    DST days are 23/25 h). Anything else is plain UTC arithmetic from a UTC anchor.

    Args:
        every: Step size; must be positive.
        tz: IANA time zone name.
        anchor: Alignment origin (default 2000-01-01T00:00Z). For whole-day grids only its
            local date matters.
    """

    def __init__(self, every: timedelta, tz: str, anchor: datetime | None = None) -> None:
        if every <= timedelta(0):
            raise ValueError("every must be positive")
        self.every = every
        self.tz = ZoneInfo(tz)
        self.anchor = anchor or _DEFAULT_ANCHOR
        require_aware(self.anchor)
        self._whole_days = every % _DAY == timedelta(0)

    def periods(self, start: datetime, end: datetime) -> tuple[Period, ...]:
        """Periods whose start lies in ``[start, end)``."""
        require_aware(start, end)
        if self._whole_days:
            return self._daily(start, end)
        return self._utc_steps(start, end)

    def _local_midnight(self, d: date) -> datetime:
        return datetime.combine(d, time(0), tzinfo=self.tz)

    def _daily(self, start: datetime, end: datetime) -> tuple[Period, ...]:
        n = self.every.days
        anchor = self.anchor.astimezone(self.tz).date()
        first = start.astimezone(self.tz).date() - _DAY
        k = -((anchor - first).days // n)  # ceil((first - anchor) / n)
        out: list[Period] = []
        while True:
            d = anchor + timedelta(days=k * n)
            s = self._local_midnight(d)
            if s >= end:
                return tuple(out)
            if s >= start:
                out.append(Period(s, self._local_midnight(d + self.every)))
            k += 1

    def _utc_steps(self, start: datetime, end: datetime) -> tuple[Period, ...]:
        anchor = self.anchor.astimezone(UTC)
        k = -((anchor - start.astimezone(UTC)) // self.every)  # ceil
        out: list[Period] = []
        while True:
            s = anchor + k * self.every
            if s >= end:
                return tuple(out)
            out.append(Period(s.astimezone(self.tz), (s + self.every).astimezone(self.tz)))
            k += 1


def from_config(
    cfg: Mapping[str, Any], tz: str, calendars: CalendarSource | None = None
) -> FixedGrid:
    """Build a FixedGrid from ``{kind: fixed, every: "10m", [anchor: ISO datetime]}``."""
    if "every" not in cfg:
        raise GridError("fixed grid requires 'every'")
    anchor = datetime.fromisoformat(cfg["anchor"]) if "anchor" in cfg else None
    return FixedGrid(parse_duration(str(cfg["every"])), tz, anchor)
