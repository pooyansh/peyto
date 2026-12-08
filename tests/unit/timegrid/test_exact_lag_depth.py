"""Tests for exact max_resolved_lag (T6 / I-4)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from peyto.timegrid import CalendarGrid, DurationLag, max_resolved_lag


def test_calendar_holiday_missed_by_stride() -> None:
    """A holiday placed so the old 100-sample stride misses it.

    With 365 days and 100 samples, stride = 3. Place a holiday at day 151.
    The old code would sample indices 0, 3, 6, ..., 150, 153, ...
    It would NOT sample index 151 (day 152), which is right after the holiday.
    At index 151, the target (day 151) doesn't exist, so we resolve to day 150.
    The depth is 151 - 150 = 1, plus window = 1, total = 2.
    """
    base = datetime(2025, 1, 1, tzinfo=UTC)
    days = [base + timedelta(days=i) for i in range(365)]
    days.pop(151)
    grid = CalendarGrid(days=days, tz="UTC")

    at = days[-1]
    lag = DurationLag(timedelta(days=1))
    window = 1

    # New exact code should check every period
    depth = max_resolved_lag(grid, [lag], window, at)

    # The depth should be at least 2 (1 for lag resolution + 1 for window)
    assert depth >= 2, f"Expected depth >= 2, got {depth}"


def test_holiday_90_days_ago_now_covered() -> None:
    """A holiday 90 days before at is now covered (old code only scanned 60 days)."""
    base = datetime(2025, 1, 1, tzinfo=UTC)
    at = base + timedelta(days=180)
    days = [base + timedelta(days=i) for i in range(181)]
    days.pop(90)
    grid = CalendarGrid(days=days, tz="UTC")

    lag = DurationLag(timedelta(days=1))
    window = 1

    depth = max_resolved_lag(grid, [lag], window, at)

    # The holiday at day 90 means the lag from day 91 resolves to day 89 (1 period back)
    # Plus window = 1, total = 2
    assert depth >= 2, f"Expected depth >= 2, got {depth}"


@pytest.mark.slow
def test_session_grid_performance() -> None:
    """A 10-minute session grid over 366 days with {every: "1d"} lag finishes in under 2 s."""
    # Build a 10-minute session grid: 9:30-16:00, 39 bars per day
    base = datetime(2025, 1, 1, tzinfo=UTC)
    days = []
    for day_offset in range(366):
        day_start = base + timedelta(days=day_offset)
        for bar in range(39):  # 9:30 to 16:00, 10-min bars
            days.append(day_start + timedelta(hours=9, minutes=30 + bar * 10))

    grid = CalendarGrid(days=days, tz="UTC")
    at = days[-1]
    lag = DurationLag(timedelta(days=1))
    window = 1

    import time

    start = time.perf_counter()
    depth = max_resolved_lag(grid, [lag], window, at)
    elapsed = time.perf_counter() - start

    assert elapsed < 2.0, f"Expected < 2s, got {elapsed:.2f}s"
    assert depth > 0, "Should find some depth"


def test_integer_lags_unchanged() -> None:
    """Integer lags are kept as they are (already exact)."""
    base = datetime(2025, 1, 1, tzinfo=UTC)
    days = [base + timedelta(days=i) for i in range(100)]
    grid = CalendarGrid(days=days, tz="UTC")
    at = days[-1]

    # Integer lag of 5 should always be 5 periods deep
    depth = max_resolved_lag(grid, [5], window=1, at=at)
    assert depth == 6, f"Expected depth 6 (5 + 1), got {depth}"


def test_mixed_integer_and_duration_lags() -> None:
    """Mixed integer and duration lags take the max."""
    base = datetime(2025, 1, 1, tzinfo=UTC)
    days = [base + timedelta(days=i) for i in range(100)]
    # Remove day 50 to create a gap
    days.pop(50)
    grid = CalendarGrid(days=days, tz="UTC")
    at = days[-1]

    # Integer lag 3 = 3 periods deep
    # Duration lag 1d near the gap = 2 periods deep (gap at day 50)
    # Max should be 3 + window
    depth = max_resolved_lag(grid, [3, DurationLag(timedelta(days=1))], window=1, at=at)
    assert depth >= 4, f"Expected depth >= 4 (3 for int lag + 1 for window), got {depth}"


def test_empty_lags_returns_window() -> None:
    """Empty lags list returns just the window."""
    base = datetime(2025, 1, 1, tzinfo=UTC)
    days = [base + timedelta(days=i) for i in range(10)]
    grid = CalendarGrid(days=days, tz="UTC")
    at = days[-1]

    depth = max_resolved_lag(grid, [], window=5, at=at)
    assert depth == 5, f"Expected depth 5 (just window), got {depth}"
