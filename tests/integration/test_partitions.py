"""Rolling-window partition maintenance: bounded counts, idempotence, registration fence.

Spec names are unique per test: the forecast tables persist across tests (the db fixture
only truncates the queue tables), so shared names would leak partitions between tests.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from peyto.partitions import ensure_rolling_window
from peyto.timegrid import FixedGrid

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]

AT = datetime(2026, 12, 6, tzinfo=UTC)
YEAR = timedelta(days=365)


def _child_count(db: Db, spec: str) -> int:
    """Range partitions under forecast.forecasts_<spec>, via pg_class/pg_inherits."""
    row = (
        db["super"]
        .execute(
            "SELECT count(*) FROM pg_inherits i"
            " JOIN pg_class c ON c.oid = i.inhrelid"
            " JOIN pg_class p ON p.oid = i.inhparent"
            " JOIN pg_namespace n ON n.oid = p.relnamespace"
            " WHERE n.nspname = 'forecast' AND p.relname = %s",
            (f"forecasts_{spec}",),
        )
        .fetchone()
    )
    assert row is not None
    return int(row[0])


def test_ten_minute_spec_gets_day_partitions_not_thousands(db: Db) -> None:
    db["api"].execute("SELECT core.register_spec_partition(%s, %s)", ("pw_ten_min", "day"))
    grid = FixedGrid(timedelta(minutes=10), "UTC")
    created = ensure_rolling_window(db["api"], "pw_ten_min", grid, at=AT, ahead=YEAR)
    # One partition per day (~365), not one per 10-minute period (~52k).
    assert 360 <= created <= 370
    assert _child_count(db, "pw_ten_min") == created


def test_daily_spec_gets_month_partitions(db: Db) -> None:
    db["api"].execute("SELECT core.register_spec_partition(%s, %s)", ("pw_daily", "month"))
    grid = FixedGrid(timedelta(days=1), "America/Toronto")
    created = ensure_rolling_window(db["api"], "pw_daily", grid, at=AT, ahead=YEAR)
    assert 12 <= created <= 13
    assert _child_count(db, "pw_daily") == created


def test_second_identical_call_creates_nothing(db: Db) -> None:
    db["api"].execute("SELECT core.register_spec_partition(%s, %s)", ("pw_idem", "day"))
    grid = FixedGrid(timedelta(minutes=10), "UTC")
    first = ensure_rolling_window(db["api"], "pw_idem", grid, at=AT, ahead=timedelta(days=30))
    assert first > 0
    second = ensure_rolling_window(db["api"], "pw_idem", grid, at=AT, ahead=timedelta(days=30))
    assert second == 0
    assert _child_count(db, "pw_idem") == first


def test_unregistered_spec_raises_value_error(db: Db) -> None:
    grid = FixedGrid(timedelta(minutes=10), "UTC")
    with pytest.raises(ValueError, match="not registered"):
        ensure_rolling_window(db["api"], "pw_never_registered", grid, at=AT, ahead=YEAR)


def test_behind_window_covers_the_past(db: Db) -> None:
    db["api"].execute("SELECT core.register_spec_partition(%s, %s)", ("pw_behind", "day"))
    grid = FixedGrid(timedelta(minutes=10), "UTC")
    created = ensure_rolling_window(
        db["api"], "pw_behind", grid, at=AT, ahead=timedelta(0), behind=timedelta(days=3)
    )
    assert 3 <= created <= 4
    assert _child_count(db, "pw_behind") == created
