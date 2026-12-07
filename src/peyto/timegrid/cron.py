"""A minimal 5-field cron expander (``* , - /``), evaluated in a time zone.

Fields: minute, hour, day-of-month, month, day-of-week (0 or 7 = Sunday). As in classic
cron, when both day fields are restricted a day matches if either does. Expansion walks
real UTC minutes and tests the local wall clock, so daylight-saving changes need no special
cases: a local time skipped by spring-forward never occurs (no run), and a repeated hour
on fall-back fires once (its first occurrence).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from peyto.timegrid.period import to_utc, validate_tz

__all__ = ["CronError", "CronSchedule", "cron_times", "parse_cron"]

_MINUTE = timedelta(minutes=1)
# (name, lowest, highest) per field
_FIELDS = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day-of-month", 1, 31),
    ("month", 1, 12),
    ("day-of-week", 0, 7),
)


class CronError(ValueError):
    """The cron expression is not a valid 5-field expression."""


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression."""

    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0 = Sunday .. 6 = Saturday
    days_restricted: bool
    weekdays_restricted: bool

    def matches(self, local: datetime) -> bool:
        """Whether the local wall-clock minute ``local`` matches."""
        if (
            local.minute not in self.minutes
            or local.hour not in self.hours
            or local.month not in self.months
        ):
            return False
        in_dom = local.day in self.days
        in_dow = (local.isoweekday() % 7) in self.weekdays
        if self.days_restricted and self.weekdays_restricted:
            return in_dom or in_dow
        return in_dom and in_dow


def _parse_int(text: str, name: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise CronError(f"invalid {name} value {text!r}")
    return int(text)


def _parse_part(part: str, name: str, low: int, high: int) -> set[int]:
    base, sep, step_text = part.partition("/")
    step = _parse_int(step_text, name) if sep else 1
    if step < 1:
        raise CronError(f"{name} step must be >= 1")
    if base == "*":
        lo, hi = low, high
    elif "-" in base:
        a, _, b = base.partition("-")
        lo, hi = _parse_int(a, name), _parse_int(b, name)
    else:
        lo = _parse_int(base, name)
        hi = high if sep else lo
    if not low <= lo <= high or not low <= hi <= high or lo > hi:
        raise CronError(f"{name} range {part!r} outside {low}-{high}")
    return set(range(lo, hi + 1, step))


def _parse_field(text: str, name: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for part in text.split(","):
        values |= _parse_part(part, name, low, high)
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression.

    Raises:
        CronError: If it does not have exactly five valid fields.
    """
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise CronError(f"cron needs 5 fields, got {len(parts)}: {expression!r}")
    parsed = [_parse_field(p, n, lo, hi) for p, (n, lo, hi) in zip(parts, _FIELDS, strict=True)]
    minutes, hours, days, months, raw_dow = parsed
    return CronSchedule(
        minutes=minutes,
        hours=hours,
        days=days,
        months=months,
        weekdays=frozenset(d % 7 for d in raw_dow),
        days_restricted=not parts[2].startswith("*"),
        weekdays_restricted=not parts[4].startswith("*"),
    )


def cron_times(
    expression: str, timezone: str, start: datetime, end: datetime, *, limit: int | None = None
) -> tuple[datetime, ...]:
    """UTC instants in ``[start, end)`` at which ``expression`` fires in ``timezone``.

    Args:
        expression: 5-field cron expression.
        timezone: IANA zone the expression is written in.
        start: Aware window start.
        end: Aware window end (exclusive).
        limit: Stop after this many instants.

    Raises:
        CronError: On an invalid expression.
        ValueError: On naive datetimes or an unknown zone.
    """
    schedule = parse_cron(expression)
    zone: ZoneInfo = validate_tz(timezone)
    start, end = to_utc(start), to_utc(end)
    cursor = start.replace(second=0, microsecond=0)
    if cursor < start:
        cursor += _MINUTE
    out: list[datetime] = []
    while cursor < end and (limit is None or len(out) < limit):
        local = cursor.astimezone(zone)
        # fold=1 is the repeated hour after a fall-back; fire only on the first pass.
        if local.fold == 0 and schedule.matches(local):
            out.append(cursor)
        cursor += _MINUTE
    return tuple(out)
