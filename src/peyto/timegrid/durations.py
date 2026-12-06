"""Parsing of short duration strings such as ``"10m"``."""

from __future__ import annotations

import re
from datetime import timedelta

__all__ = ["parse_duration"]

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
