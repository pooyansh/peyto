"""The ``target_ts`` join key of the Feast feature view: a period start as ISO-8601 UTC.

Kept free of Feast imports so notebooks and tests can format keys without the extra.
"""

from __future__ import annotations

from datetime import datetime

from peyto.timegrid import to_utc

__all__ = ["RECENT_VIEW", "parse_target_key", "target_key"]

# The Feast view that serves a window of recent history online (spec ``history.feature_view``).
RECENT_VIEW = "target_recent"


def target_key(start: datetime) -> str:
    """The join key of a period start: ``start`` in UTC as ``datetime.isoformat()``.

    Raises:
        ValueError: If ``start`` is naive.
    """
    return to_utc(start).isoformat()


def parse_target_key(key: str) -> datetime:
    """The aware UTC datetime a join key encodes (inverse of :func:`target_key`).

    Raises:
        ValueError: If ``key`` is not an ISO-8601 timestamp with an offset.
    """
    return to_utc(datetime.fromisoformat(key))
