"""Parsing of short duration strings such as ``"10m"``."""

from __future__ import annotations

import re
from datetime import timedelta
from typing import Annotated, Any

from pydantic import BeforeValidator, PlainSerializer

__all__ = ["Duration", "format_duration", "parse_duration"]

_PATTERN = re.compile(r"^(\d+)([smhd])$")
_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}


def parse_duration(s: str) -> timedelta:
    """Parse ``"<int><unit>"`` with unit one of s, m, h, d.

    Args:
        s: Duration string, e.g. ``"90s"``, ``"10m"``, ``"2h"``, ``"1d"``.

    Returns:
        The equivalent positive timedelta.

    Raises:
        ValueError: If the string is malformed, has an unknown unit, or is zero.
    """
    match = _PATTERN.match(s.strip()) if isinstance(s, str) else None
    if match is None:
        raise ValueError(f"invalid duration {s!r}; expected '<int><s|m|h|d>' such as '10m'")
    value = timedelta(**{_UNITS[match.group(2)]: int(match.group(1))})
    if value <= timedelta(0):
        raise ValueError(f"duration must be positive, got {s!r}")
    return value


def format_duration(value: timedelta) -> str:
    """Format a whole-second positive timedelta with its largest exact unit (inverse of parse).

    Raises:
        ValueError: If ``value`` is not a positive whole number of seconds.
    """
    seconds = value.total_seconds()
    if seconds <= 0 or seconds != int(seconds):
        raise ValueError(f"cannot format {value!r} as a duration string")
    total = int(seconds)
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if total % size == 0:
            return f"{total // size}{unit}"
    return f"{total}s"


def _to_timedelta(v: Any) -> Any:
    return parse_duration(v) if isinstance(v, str) else v


# Parsed from "10m"-style strings at validation time; stored as a timedelta.
# Serialised back to the same "10m" form so a dumped spec re-validates (content hashing/storage).
Duration = Annotated[
    timedelta,
    BeforeValidator(_to_timedelta),
    PlainSerializer(format_duration, return_type=str),
]
