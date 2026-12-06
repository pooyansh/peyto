"""Core time model: periods, the grid protocol and origin/target/run rules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable
from zoneinfo import ZoneInfo

__all__ = [
    "GridError",
    "Period",
    "TimeGrid",
    "deadline_for",
    "last_complete",
    "next_periods",
    "previous_periods",
    "require_aware",
    "run_times",
    "target_periods",
    "to_utc",
]

_MAX_SPAN = timedelta(days=3660)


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


@dataclass(frozen=True, order=True)
class Period:
    """Half-open interval ``[start, end)`` labelled by ``start``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("period bounds must be timezone-aware")
        if self.start >= self.end:
            raise ValueError("period start must be before end")
        # Stored in UTC so that ``end - start`` is the true elapsed time (23/25 h on DST days).
        object.__setattr__(self, "start", self.start.astimezone(UTC))
        object.__setattr__(self, "end", self.end.astimezone(UTC))


@runtime_checkable
class TimeGrid(Protocol):
    """Ordered set of periods in a given time zone."""

    tz: ZoneInfo

    def periods(self, start: datetime, end: datetime) -> tuple[Period, ...]:
        """Periods whose start lies in ``[start, end)``, ordered."""
        ...


def last_complete(grid: TimeGrid, at: datetime, data_lag: timedelta) -> Period:
    """Latest period with ``end + data_lag <= at``.

    Raises:
        ValueError: If ``at`` is naive or no period is found within ~10 years.
    """
    at = to_utc(at)
    cutoff, span = at - data_lag, timedelta(days=1)
    while span <= _MAX_SPAN:
        done = [p for p in grid.periods(cutoff - span, cutoff) if p.end <= cutoff]
        if done:
            return done[-1]
        span *= 2
    raise ValueError(f"no complete period found before {at.isoformat()}")


def next_periods(grid: TimeGrid, after: datetime, n: int) -> tuple[Period, ...]:
    """The ``n`` periods with start strictly greater than ``after``."""
    after = to_utc(after)
    if n < 1:
        raise ValueError("n must be >= 1")
    span = timedelta(days=1)
    while span <= _MAX_SPAN:
        found = [p for p in grid.periods(after, after + span) if p.start > after]
        if len(found) >= n:
            return tuple(found[:n])
        span *= 2
    raise ValueError(f"fewer than {n} periods after {after.isoformat()}")


def previous_periods(grid: TimeGrid, before: datetime, n: int) -> tuple[Period, ...] | None:
    """The ``n`` periods with start strictly before ``before`` (ordered), or None."""
    before = to_utc(before)
    if n < 1:
        raise ValueError("n must be >= 1")
    span = timedelta(days=1)
    while span <= _MAX_SPAN:
        found = [p for p in grid.periods(before - span, before) if p.start < before]
        if len(found) >= n:
            return tuple(found[-n:])
        span *= 2
    return None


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
    # A period due in [start, end) ends in [start - lag, end - lag) but may begin long before,
    # so widen the look-back until some period ends at or before the window (or give up).
    lo, hi = start - data_lag, end - data_lag
    span = timedelta(days=1)
    periods = grid.periods(lo - span, hi)
    while span < _MAX_SPAN and not any(p.end <= lo for p in periods):
        span *= 2
        periods = grid.periods(lo - span, hi)
    due = [p.end + data_lag for p in periods]
    return tuple(t for t in due if start <= t < end)


def deadline_for(origin: Period, data_lag: timedelta, deadline: timedelta) -> datetime:
    """Deadline instant: ``origin.end + data_lag + deadline``."""
    return origin.end + data_lag + deadline
