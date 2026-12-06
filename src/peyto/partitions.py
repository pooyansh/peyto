"""Partition granularity and rolling-window maintenance (doc: publishing block).

``forecast.forecasts_<spec>`` is range-partitioned on origin: one partition per day for
sub-daily grids, per month for daily and coarser grids, so the partition count stays
bounded at any cadence. Registration is the API's job (``publish.py`` owns it and stores
the granularity in ``forecast.spec_storage``); this module derives that granularity from
the spec's grid and keeps a rolling window of origin partitions around an instant via
``core.ensure_origin_partitions``.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Literal

import psycopg

from peyto.timegrid.period import Period, TimeGrid, to_utc

__all__ = ["Granularity", "ensure_rolling_window", "granularity_from_grid"]

Granularity = Literal["day", "month"]

_DAY = timedelta(days=1)
_MAX_SPAN = timedelta(days=3660)  # same ~10-year cap as the grid navigation helpers


def _is_sub_daily(grid: TimeGrid, period: Period) -> bool:
    """Whether a period is shorter than one local calendar day, in wall-clock terms.

    Period bounds are stored in UTC, so a daily period across a DST transition is 23/25 h
    of elapsed time; comparing local wall clocks keeps every whole-day period at exactly
    24 h while sub-daily bars keep their true (short) length.
    """
    start = period.start.astimezone(grid.tz).replace(tzinfo=None)
    end = period.end.astimezone(grid.tz).replace(tzinfo=None)
    return end - start < _DAY


def granularity_from_grid(grid: TimeGrid, at: datetime) -> Granularity:
    """Decide a spec's partition granularity from its grid: 'day' if any period sampled
    around ``at`` is shorter than a local day, else 'month'. Pure grid logic, no DB.

    The sample starts at ±2 days and widens (doubling, ~10-year cap) for sparse calendars.

    Raises:
        ValueError: If ``at`` is naive or the grid has no periods near ``at``.
    """
    at = to_utc(at)
    span = timedelta(days=2)
    while True:
        sampled = grid.periods(at - span, at + span)
        if sampled:
            return "day" if any(_is_sub_daily(grid, p) for p in sampled) else "month"
        if span >= _MAX_SPAN:
            raise ValueError(f"no grid periods near {at.isoformat()}; cannot decide granularity")
        span = min(span * 2, _MAX_SPAN)


def _partition_count(conn: psycopg.Connection[Any], spec: str) -> int:
    """Existing range partitions under forecast.forecasts_<spec> (catalog read, any role)."""
    row = conn.execute(
        "SELECT count(*) FROM pg_inherits i"
        " JOIN pg_class p ON p.oid = i.inhparent"
        " JOIN pg_namespace n ON n.oid = p.relnamespace"
        " WHERE n.nspname = 'forecast' AND p.relname = %s",
        (f"forecasts_{spec}",),
    ).fetchone()
    assert row is not None  # count(*) always returns a row
    return int(row[0])


def ensure_rolling_window(
    conn: psycopg.Connection[Any],
    spec: str,
    grid: TimeGrid,
    *,
    at: datetime,
    ahead: timedelta,
    behind: timedelta = timedelta(0),
) -> int:
    """Create the origin partitions covering ``[at - behind, at + ahead)`` for ``spec``.

    Runs as ``api_role`` (the only role with EXECUTE on the partition functions). The SQL
    function partitions by the granularity stored at registration; deriving it from the
    grid here validates the grid is classifiable near ``at`` before any DDL runs.
    Idempotent: returns the number of partitions this call created (0 when the window is
    already covered). Does not register the spec — that is the API's job.

    Raises:
        ValueError: If ``at`` is naive, ahead/behind are negative, the grid has no periods
            near ``at``, or the spec is not registered.
    """
    at = to_utc(at)
    if ahead < timedelta(0) or behind < timedelta(0):
        raise ValueError("ahead and behind must be non-negative")
    granularity_from_grid(grid, at)
    # The SQL function is idempotent (CREATE IF NOT EXISTS) but returns the number of
    # ranges covered, not created; diff the catalog count to report actual creations.
    # Under concurrent sweeps the diff may overcount (never undercount: nothing is dropped).
    before = _partition_count(conn, spec)
    try:
        conn.execute(
            "SELECT core.ensure_origin_partitions(%s, %s, %s)", (spec, at - behind, at + ahead)
        ).fetchone()
    except psycopg.errors.RaiseException as exc:
        if "not registered" not in str(exc):
            raise
        raise ValueError(
            f"spec {spec!r} is not registered; register it before ensuring partitions"
        ) from exc
    except psycopg.errors.UndefinedObject as exc:
        raise ValueError(f"spec {spec!r} has no partition table; register it first") from exc
    return _partition_count(conn, spec) - before
