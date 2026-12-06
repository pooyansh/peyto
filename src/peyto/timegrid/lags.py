"""Lags expressed as a number of grid periods or as a wall-clock duration."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Annotated, Any

from pydantic import PlainSerializer, PlainValidator

from peyto.timegrid.durations import format_duration, parse_duration
from peyto.timegrid.period import (
    DAY,
    TimeGrid,
    period_starting,
    previous_periods,
    to_utc,
)

__all__ = ["DurationLag", "Lag", "LagSpec", "max_resolved_lag", "resolve_lag"]

_SCAN = timedelta(days=60)
_MAX_SAMPLES = 100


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

    Samples (at most 100, evenly strided) the periods starting in the 60 days before ``at``.
    An int lag ``k`` is ``k`` periods deep for every sample. A duration lag is resolved to
    the period starting ``every`` earlier (wall-clock, in the grid's zone), and its depth is the
    number of periods between the two, counted by bisecting the starts of one precomputed
    window that reaches back far enough to hold every resolved start. Lags that do not
    resolve are skipped. The result is the deepest value over lags and samples plus ``window``.
    """
    for lag in lags:
        _validate_lag(lag)
    at = to_utc(at)
    scan_start = at - _SCAN
    durations = [lag.every for lag in lags if isinstance(lag, DurationLag)]
    # A resolved start is ``every`` (+- a DST shift) before its sample, so this reaches it.
    reach = max(durations) + DAY if durations else timedelta(0)
    known = grid.periods(scan_start - reach, at)
    starts = [p.start for p in known]
    first = bisect_left(starts, scan_start)
    samples = range(first, len(starts), max(1, (len(starts) - first) // _MAX_SAMPLES))
    deepest = 0
    if samples and any(isinstance(lag, int) for lag in lags):
        deepest = max(lag for lag in lags if isinstance(lag, int))
    for every in durations:
        deepest = max(deepest, _duration_depth(grid, starts, samples, every))
    return deepest + window


def _duration_depth(
    grid: TimeGrid, starts: list[datetime], samples: range, every: timedelta
) -> int:
    deepest = 0
    for i in samples:
        target = starts[i].astimezone(grid.tz) - every
        j = bisect_left(starts, target)
        if j < len(starts) and starts[j] == target:
            deepest = max(deepest, i - j)
    return deepest
