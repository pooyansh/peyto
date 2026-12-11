"""Match a target time to one forecast period of the served grid."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

from peyto.timegrid import Period, TimeGrid, next_periods, previous_periods, to_utc

__all__ = [
    "AlreadyObserved",
    "BeyondHorizon",
    "InForecastGap",
    "NotAPeriod",
    "TargetError",
    "resolve_target",
]

_EPSILON = timedelta(microseconds=1)


class TargetError(ValueError):
    """A target time that cannot be answered (422).

    Attributes:
        reason: A stable machine-readable code.
        boundary: The time the caller can use to retry, or None when there is none.
    """

    reason = "invalid_target"

    def __init__(self, message: str, boundary: datetime | None) -> None:
        self.boundary = boundary
        super().__init__(message)


class NotAPeriod(TargetError):
    """No period of the grid contains the time (a night, a holiday)."""

    reason = "not_a_period"


class AlreadyObserved(TargetError):
    """The period containing the time starts at or before the origin."""

    reason = "already_observed"


class InForecastGap(TargetError):
    """The period containing the time lies in the forecast gap."""

    reason = "in_forecast_gap"


class BeyondHorizon(TargetError):
    """The period containing the time starts after the last horizon period."""

    reason = "beyond_horizon"


def _containing(grid: TimeGrid, at: datetime) -> Period | None:
    """The period with ``start <= at < end``, or None."""
    latest = previous_periods(grid, at + _EPSILON, 1)
    if latest is not None and latest[0].start <= at < latest[0].end:
        return latest[0]
    return None


def _next_start(grid: TimeGrid, at: datetime) -> datetime | None:
    try:
        return next_periods(grid, at, 1)[0].start
    except ValueError:
        return None


def _iso(t: datetime) -> str:
    return to_utc(t).isoformat()


def resolve_target(
    grid: TimeGrid,
    origin: datetime,
    targets: Sequence[Period],
    at: datetime,
    *,
    gap: int = 0,
) -> tuple[Period, int]:
    """Find the forecast period that contains ``at`` and its lag.

    Args:
        grid: The served grid.
        origin: Start of the origin period the forecast is made at.
        targets: The horizon periods, in order (``gap+1 .. gap+steps`` after the origin).
        at: An aware time.
        gap: Periods skipped between the origin and the first target.

    Returns:
        The period with ``start <= at < end`` and its lag ``h`` (``gap + 1`` for the first).

    Raises:
        NotAPeriod: If no period of the grid contains ``at``.
        AlreadyObserved: If the period starts at or before the origin.
        InForecastGap: If the period lies between the origin and the first target.
        BeyondHorizon: If the period starts after the last target.
    """
    at, origin = to_utc(at), to_utc(origin)
    period = _containing(grid, at)
    if period is None:
        following = _next_start(grid, at)
        if following is None:
            raise NotAPeriod(f"{_iso(at)} is not in any period of the grid", None)
        raise NotAPeriod(
            f"{_iso(at)} is not in any period of the grid; the next period starts at "
            f"{_iso(following)}",
            following,
        )
    if period.start <= origin:
        raise AlreadyObserved(
            f"{_iso(at)} is in a period that starts at or before the origin {_iso(origin)}; "
            "it is already observed",
            origin,
        )
    first, last = targets[0].start, targets[-1].start
    if period.start < first:
        raise InForecastGap(
            f"{_iso(at)} is in the forecast gap; the first forecastable period starts at "
            f"{_iso(first)}",
            first,
        )
    if period.start > last:
        raise BeyondHorizon(
            f"{_iso(at)} is past the horizon; the last forecastable period starts at {_iso(last)}",
            last,
        )
    index = next(i for i, p in enumerate(targets) if p.start == period.start)
    return targets[index], gap + 1 + index
