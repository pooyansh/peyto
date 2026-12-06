"""Lags expressed as a number of grid periods or as a wall-clock duration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from peyto.timegrid.period import TimeGrid, previous_periods, to_utc

__all__ = ["DurationLag", "Lag", "max_resolved_lag", "resolve_lag"]

_SCAN = timedelta(days=60)
_MAX_SAMPLES = 100


@dataclass(frozen=True)
class DurationLag:
    """A wall-clock lag, resolved through the grid."""

    every: timedelta


Lag = int | DurationLag


def resolve_lag(grid: TimeGrid, t: datetime, lag: Lag) -> datetime | None:
    """Resolve ``lag`` relative to the period starting at ``t``.

    An int ``k >= 1`` gives the start of the k-th period before ``t``. A DurationLag gives
    ``t - every`` (wall-clock arithmetic in the grid's zone) if a period starts exactly there,
    else None.

    Raises:
        ValueError: If ``t`` is naive or an int lag is < 1.
    """
    t = to_utc(t)
    if isinstance(lag, DurationLag):
        target = t.astimezone(grid.tz) - lag.every
        hit = grid.periods(target, target + timedelta(microseconds=1))
        return hit[0].start if hit and hit[0].start == target else None
    if lag < 1:
        raise ValueError("integer lag must be >= 1")
    prev = previous_periods(grid, t, lag)
    return prev[0].start if prev else None


def max_resolved_lag(grid: TimeGrid, lags: Sequence[Lag], window: int, at: datetime) -> int:
    """How many periods back the oldest needed value lies, plus ``window``.

    Scans periods starting in the 60 days before ``at`` (subsampled to at most 100), resolves
    each lag, counts the periods between the resolved start and the scanned period, and
    returns the maximum count over lags and samples plus ``window``. Unresolvable lags are
    skipped.
    """
    at = to_utc(at)
    scan = grid.periods(at - _SCAN, at)
    stride = max(1, len(scan) // _MAX_SAMPLES)
    deepest = 0
    for p in scan[::stride]:
        for lag in lags:
            r = resolve_lag(grid, p.start, lag)
            if r is not None:
                deepest = max(deepest, len(grid.periods(r, p.start)))
    return deepest + window
