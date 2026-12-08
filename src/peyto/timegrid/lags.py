"""Lags expressed as a number of grid periods or as a wall-clock duration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Annotated, Any

from pydantic import PlainSerializer, PlainValidator

from peyto.timegrid.durations import format_duration, parse_duration
from peyto.timegrid.period import (
    TimeGrid,
    period_starting,
    previous_periods,
    to_utc,
)

__all__ = ["DurationLag", "Lag", "LagSpec", "max_resolved_lag", "resolve_lag"]

_SCAN = timedelta(days=366)


@dataclass(frozen=True)
class DurationLag:
    """A wall-clock lag, resolved through the grid."""

    every: timedelta


Lag = int | DurationLag


def _validate_lag(value: Any) -> Lag:
    if isinstance(value, DurationLag):
        if value.every <= timedelta(0):
            raise ValueError("lag duration must be positive")
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 1:
            raise ValueError("integer lag must be >= 1")
        return value
    if isinstance(value, Mapping):
        if set(value) != {"every"}:
            raise ValueError("a duration lag must be exactly {'every': '<duration>'}")
        return DurationLag(parse_duration(value["every"]))
    raise ValueError(f"invalid lag {value!r}; expected an int >= 1 or {{'every': '1d'}}")


def _serialize_lag(value: Lag) -> int | dict[str, str]:
    if isinstance(value, DurationLag):
        return {"every": format_duration(value.every)}
    return value


# Usable as a pydantic field type: accepts an int >= 1, ``{"every": "1d"}`` or a DurationLag;
# serialises (JSON mode) back to an int or ``{"every": "1d"}``.
LagSpec = Annotated[
    Lag,
    PlainValidator(_validate_lag),
    PlainSerializer(_serialize_lag, return_type=int | dict[str, str], when_used="json"),
]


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
        hit = period_starting(grid, target)
        return hit.start if hit is not None else None
    if lag < 1:
        raise ValueError("integer lag must be >= 1")
    prev = previous_periods(grid, t, lag)
    return prev[0].start if prev else None


def max_resolved_lag(grid: TimeGrid, lags: Sequence[Lag], window: int, at: datetime) -> int:
    """How many periods back the oldest needed value lies, plus ``window``.

    Computes the depth **exactly** over every period in the 366-day scan window before ``at``.
    For each period and each lag, uses resolve_lag() to find the resolved datetime, then
    counts the number of periods between resolved and original. The result is the deepest
    value over all lags and periods plus ``window``.
    """
    for lag in lags:
        _validate_lag(lag)
    at = to_utc(at)
    scan_start = at - _SCAN
    periods = grid.periods(scan_start, at)
    deepest = 0
    for p in periods:
        for lag in lags:
            r = resolve_lag(grid, p.start, lag)
            if r is not None:
                deepest = max(deepest, len(grid.periods(r, p.start)))
    return deepest + window
