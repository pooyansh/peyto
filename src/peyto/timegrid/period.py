"""Core time model: periods, the grid protocol and origin/target/run rules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Protocol, runtime_checkable
from zoneinfo import ZoneInfo

__all__ = [
    "DAY",
    "GridError",
    "NavigableGrid",
    "Period",
    "TimeGrid",
    "deadline_for",
    "last_complete",
    "local_midnight",
    "next_periods",
    "period_starting",
    "previous_periods",
    "require_aware",
    "run_times",
    "target_periods",
    "to_utc",
    "validate_tz",
]

DAY = timedelta(days=1)
_MAX_SPAN = timedelta(days=3660)
_EPSILON = timedelta(microseconds=1)


class GridError(Exception):
    """Raised for grid construction or lookup failures."""


def require_aware(*values: datetime) -> None:
    """Raise ValueError if any datetime is naive."""
    for v in values:
        if v.tzinfo is None:
            raise ValueError("datetime must be timezone-aware")


def to_utc(value: datetime) -> datetime:
    """Validate awareness and convert to UTC.

    Python adds/subtracts timedeltas on ZoneInfo-aware datetimes in wall-clock terms (and
    subtracts same-zone datetimes ignoring the offset), so all instant arithmetic is done in UTC.
    """
    require_aware(value)
    return value.astimezone(UTC)


def validate_tz(name: str) -> ZoneInfo:
    """Return the zone called ``name``.

    Raises:
        ValueError: If ``name`` is not a known IANA time zone.
    """
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError) as exc:
        raise ValueError(f"unknown time zone {name!r}") from exc


def local_midnight(d: date, tz: ZoneInfo) -> datetime:
    """Midnight at the start of local date ``d`` in ``tz``.

    When DST starts at 00:00 (e.g., America/Santiago, Asia/Beirut), 00:00 doesn't exist.
    This function returns the first valid instant of the date (e.g., 01:00).
    When 00:00 is ambiguous (fall-back), returns the first occurrence (fold=0).
    """
    # Try to create midnight
    candidate = datetime.combine(d, time(0), tzinfo=tz)

    # Check if this time is valid by converting to UTC and back
    # If it's in a gap, the conversion will shift it to a different wall time
    utc_time = candidate.astimezone(UTC)
    back_to_local = utc_time.astimezone(tz)

    # If the wall time changed, we're in a DST gap
    # Try later times until we find one that's valid
    if back_to_local.time() != time(0):
        # Try 01:00, 02:00, etc. until we find a valid time
        for hour in range(1, 24):
            candidate = datetime.combine(d, time(hour), tzinfo=tz)
            utc_time = candidate.astimezone(UTC)
            back_to_local = utc_time.astimezone(tz)
            if back_to_local.time() == time(hour):
                # Found a valid time
                return candidate

    # Either 00:00 was valid, or we found the first valid hour
    return candidate


@dataclass(frozen=True, order=True)
class Period:
    """Half-open interval ``[start, end)`` labelled by ``start``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        require_aware(self.start, self.end)
        if self.start >= self.end:
            raise ValueError("period start must be before end")
        # Stored in UTC so that ``end - start`` is the true elapsed time (23/25 h on DST days).
        if self.start.tzinfo is not UTC:
            object.__setattr__(self, "start", self.start.astimezone(UTC))
        if self.end.tzinfo is not UTC:
            object.__setattr__(self, "end", self.end.astimezone(UTC))


@runtime_checkable
class TimeGrid(Protocol):
    """Ordered set of periods in a given time zone."""

    tz: ZoneInfo

    def periods(self, start: datetime, end: datetime) -> tuple[Period, ...]:
        """Periods whose start lies in ``[start, end)``, ordered."""
        ...


@runtime_checkable
class NavigableGrid(TimeGrid, Protocol):
    """A grid that can also navigate directly; the free functions prefer these methods.

    Grids implementing only ``tz`` and ``periods`` remain fully supported through a generic
    search. ``t`` is always an aware datetime.
    """

    def after(self, t: datetime, n: int) -> tuple[Period, ...]:
        """Up to ``n`` periods with start strictly after ``t``, ordered."""
        ...

    def before(self, t: datetime, n: int) -> tuple[Period, ...]:
        """Up to ``n`` periods with start strictly before ``t``, the latest ``n``, ordered."""
        ...

    def period_starting(self, t: datetime) -> Period | None:
        """The period starting exactly at ``t``, if any."""
        ...


def _search_after(grid: TimeGrid, t: datetime, n: int) -> tuple[Period, ...]:
    """Generic ``after``: widen the window forward until ``n`` periods are found."""
    found: list[Period] = []
    lo, span = t, DAY
    while len(found) < n and span <= _MAX_SPAN:
        found.extend(p for p in grid.periods(lo, t + span) if p.start > t)
        lo, span = t + span, span * 2
    return tuple(found[:n])


def _search_before(grid: TimeGrid, t: datetime, n: int) -> tuple[Period, ...]:
    """Generic ``before``: widen the window backward until ``n`` periods are found."""
    found: list[Period] = []
    hi, span = t, DAY
    while len(found) < n and span <= _MAX_SPAN:
        found[:0] = (p for p in grid.periods(t - span, hi) if p.start < t)
        hi, span = t - span, span * 2
    return tuple(found[-n:])


def _after(grid: TimeGrid, t: datetime, n: int) -> tuple[Period, ...]:
    fast = getattr(grid, "after", None)
    if fast is not None:
        result: tuple[Period, ...] = fast(t, n)
        return result
    return _search_after(grid, t, n)


def _before(grid: TimeGrid, t: datetime, n: int) -> tuple[Period, ...]:
    fast = getattr(grid, "before", None)
    if fast is not None:
        result: tuple[Period, ...] = fast(t, n)
        return result
    return _search_before(grid, t, n)


def period_starting(grid: TimeGrid, t: datetime) -> Period | None:
    """The period of ``grid`` starting exactly at ``t``, or None."""
    t = to_utc(t)
    fast = getattr(grid, "period_starting", None)
    if fast is not None:
        found: Period | None = fast(t)
        return found
    hit = grid.periods(t, t + _EPSILON)
    return hit[0] if hit and hit[0].start == t else None


def last_complete(grid: TimeGrid, at: datetime, data_lag: timedelta) -> Period:
    """Latest period with ``end + data_lag <= at``.

    Raises:
        ValueError: If ``at`` is naive or no complete period is found.
    """
    at = to_utc(at)
    cutoff = at - data_lag
    # Only the latest period starting before the cutoff can still be running.
    for p in reversed(_before(grid, cutoff, 2)):
        if p.end <= cutoff:
            return p
    raise ValueError(f"no complete period found before {at.isoformat()}")


def next_periods(grid: TimeGrid, after: datetime, n: int) -> tuple[Period, ...]:
    """The ``n`` periods with start strictly greater than ``after``."""
    after = to_utc(after)
    if n < 1:
        raise ValueError("n must be >= 1")
    found = _after(grid, after, n)
    if len(found) < n:
        raise ValueError(f"fewer than {n} periods after {after.isoformat()}")
    return found


def previous_periods(grid: TimeGrid, before: datetime, n: int) -> tuple[Period, ...] | None:
    """The ``n`` periods with start strictly before ``before`` (ordered), or None."""
    before = to_utc(before)
    if n < 1:
        raise ValueError("n must be >= 1")
    found = _before(grid, before, n)
    return found if len(found) >= n else None


def target_periods(
    grid: TimeGrid, origin: datetime, steps: int, gap: int = 0
) -> tuple[Period, ...]:
    """Periods ``gap+1 .. gap+steps`` after ``origin``.

    Raises:
        ValueError: If ``steps < 1`` or ``gap < 0``.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if gap < 0:
        raise ValueError("gap must be >= 0")
    return next_periods(grid, origin, gap + steps)[gap:]


def run_times(
    grid: TimeGrid, data_lag: timedelta, start: datetime, end: datetime
) -> tuple[datetime, ...]:
    """Due instants ``period.end + data_lag`` falling in ``[start, end)``."""
    start, end = to_utc(start), to_utc(end)
    # A period due in [start, end) ends in [start - lag, end - lag) but may begin earlier, so
    # begin the query at the latest period starting before the window.
    lo, hi = start - data_lag, end - data_lag
    prior = _before(grid, lo, 1)
    first = prior[0].start if prior else lo
    due = (p.end + data_lag for p in grid.periods(first, hi))
    return tuple(t for t in due if start <= t < end)


def deadline_for(origin: Period, data_lag: timedelta, deadline: timedelta) -> datetime:
    """Deadline instant: ``origin.end + data_lag + deadline``."""
    return origin.end + data_lag + deadline
