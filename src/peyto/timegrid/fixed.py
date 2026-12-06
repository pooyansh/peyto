"""Fixed-step grids: UTC-anchored sub-daily steps or local-calendar whole-day steps."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from peyto.timegrid.durations import parse_duration
from peyto.timegrid.period import DAY, GridError, Period, local_midnight, require_aware, to_utc

if TYPE_CHECKING:
    from peyto.timegrid.calendar import CalendarSource

__all__ = ["FixedGrid", "from_config"]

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
        self._whole_days = every % DAY == timedelta(0)
        # Whole-day grids step over local dates; others over UTC instants.
        self._anchor_utc = self.anchor.astimezone(UTC)
        self._anchor_date = self.anchor.astimezone(self.tz).date()

    def periods(self, start: datetime, end: datetime) -> tuple[Period, ...]:
        """Periods whose start lies in ``[start, end)``."""
        start, end = to_utc(start), to_utc(end)
        k = self._index_at_or_after(start)
        out: list[Period] = []
        while (s := self._start(k)) < end:
            out.append(self._period(k, s))
            k += 1
        return tuple(out)

    def after(self, t: datetime, n: int) -> tuple[Period, ...]:
        """The ``n`` periods with start strictly after ``t``."""
        k = self._index_at_or_after(to_utc(t))
        if self._start(k) == to_utc(t):
            k += 1
        return tuple(self._period(k + i) for i in range(n))

    def before(self, t: datetime, n: int) -> tuple[Period, ...]:
        """The latest ``n`` periods with start strictly before ``t``, ordered."""
        k = self._index_at_or_after(to_utc(t)) - 1
        return tuple(self._period(k - n + 1 + i) for i in range(n))

    def period_starting(self, t: datetime) -> Period | None:
        """The period starting exactly at ``t``, if any."""
        t = to_utc(t)
        k = self._index_at_or_after(t)
        return self._period(k) if self._start(k) == t else None

    def _start(self, k: int) -> datetime:
        """UTC start of the ``k``-th period (``k = 0`` starts at the anchor)."""
        if self._whole_days:
            d = self._anchor_date + k * self.every
            return local_midnight(d, self.tz).astimezone(UTC)
        return self._anchor_utc + k * self.every

    def _period(self, k: int, start: datetime | None = None) -> Period:
        return Period(start or self._start(k), self._start(k + 1))

    def _index_at_or_after(self, t: datetime) -> int:
        """Smallest ``k`` with ``start(k) >= t`` for a UTC ``t``."""
        if not self._whole_days:
            return -((self._anchor_utc - t) // self.every)  # ceil
        # Local midnight of t's date is <= t (barring a midnight DST gap), so step forward
        # from one period earlier.
        d = t.astimezone(self.tz).date()
        k = (d - self._anchor_date).days // self.every.days - 1
        while self._start(k) < t:
            k += 1
        return k


def from_config(
    cfg: Mapping[str, Any], tz: str, calendars: CalendarSource | None = None
) -> FixedGrid:
    """Build a FixedGrid from ``{kind: fixed, every: "10m", [anchor: ISO datetime]}``."""
    if "every" not in cfg:
        raise GridError("fixed grid requires 'every'")
    anchor = datetime.fromisoformat(cfg["anchor"]) if "anchor" in cfg else None
    return FixedGrid(parse_duration(str(cfg["every"])), tz, anchor)
