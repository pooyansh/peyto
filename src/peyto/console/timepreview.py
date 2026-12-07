"""Pure time-grid preview: what a grid, lag and horizon mean at a given instant.

Used by the console's ``/time`` page; needs no database. Calendar grids are described by an
explicit weekday range and a holiday list (as typed into the form) rather than a named
calendar.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from peyto.timegrid import (
    InMemoryCalendarSource,
    Period,
    build_grid,
    last_complete,
    parse_duration,
    run_times,
    target_periods,
    validate_tz,
    weekdays,
)

__all__ = ["Preview", "preview"]

_FORM_CALENDAR = "form"
_FORM_KEYS = ("first", "last", "holidays")
MAX_PERIODS_IN_WINDOW = 2000
MAX_CALENDAR_DAYS = 1096  # about three years


@dataclass(frozen=True)
class Preview:
    """Result of :func:`preview`."""

    origin: Period
    targets: tuple[Period, ...]
    run_times: tuple[datetime, ...]


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"invalid date {value!r}; expected YYYY-MM-DD") from exc


def _calendar_days(cfg: Mapping[str, Any]) -> list[date]:
    if "first" not in cfg or "last" not in cfg:
        raise ValueError("calendar grid requires 'first' and 'last' dates")
    first, last = _as_date(cfg["first"]), _as_date(cfg["last"])
    if last < first:
        raise ValueError("calendar 'last' must not be before 'first'")
    if (last - first).days > MAX_CALENDAR_DAYS:
        raise ValueError(f"calendar range must span at most {MAX_CALENDAR_DAYS} days")
    holidays: Collection[Any] = cfg.get("holidays") or ()
    return weekdays(first, last, {_as_date(h) for h in holidays})


def preview(
    grid_cfg: Mapping[str, Any],
    tz: str,
    data_lag: str,
    at: datetime,
    horizon: int,
    gap: int,
    window: timedelta,
) -> Preview:
    """Origin period, target periods and ``on: period`` run times for one grid.

    Args:
        grid_cfg: ``{kind: fixed, every: "10m"}`` or ``{kind: calendar, first, last,
            holidays, [every, session]}`` where days are the weekdays between ``first`` and
            ``last`` minus ``holidays``.
        tz: IANA time zone name.
        data_lag: Duration string such as ``"2m"``.
        at: Aware instant at which the origin is evaluated.
        horizon: Number of target periods.
        gap: Periods skipped between the origin and the first target.
        window: Run times are listed for ``[at, at + window)``.

    Raises:
        ValueError: On bad input (time zone, duration, dates, naive ``at``, no period).
        GridError: If the grid kind is unknown or misconfigured.
    """
    validate_tz(tz)
    lag = parse_duration(data_lag)
    if "every" in grid_cfg and window / parse_duration(str(grid_cfg["every"])) > (
        MAX_PERIODS_IN_WINDOW
    ):
        raise ValueError(f"window spans more than {MAX_PERIODS_IN_WINDOW} periods; shorten it")
    calendars: InMemoryCalendarSource | None = None
    cfg = dict(grid_cfg)
    if cfg.get("kind") == "calendar":
        calendars = InMemoryCalendarSource({_FORM_CALENDAR: _calendar_days(cfg)})
        cfg["calendar"] = _FORM_CALENDAR
        for key in _FORM_KEYS:
            cfg.pop(key, None)
    grid = build_grid(cfg, tz, calendars)
    origin = last_complete(grid, at, lag)
    targets = target_periods(grid, origin.start, horizon, gap)
    return Preview(origin, targets, run_times(grid, lag, at, at + window))
