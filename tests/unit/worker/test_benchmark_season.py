"""Season length of the seasonal-naive benchmark in a backtest."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from peyto.testing.synthetic import default_grid
from peyto.timegrid import FixedGrid
from peyto.worker.handlers.backtest import benchmark_season

TORONTO = ZoneInfo("America/Toronto")


def test_explicit_season_length_param_wins() -> None:
    grid = FixedGrid(timedelta(minutes=10), "UTC")
    origin = datetime(2026, 12, 1, tzinfo=UTC)
    assert benchmark_season({"season_length": 3}, grid, origin) == 3


def test_daily_calendar_grid_uses_the_trading_days_of_the_previous_week() -> None:
    origin = datetime(2026, 9, 16, tzinfo=TORONTO)  # a Wednesday
    assert benchmark_season({}, default_grid(), origin) == 5


def test_fixed_ten_minute_grid_uses_the_periods_of_the_previous_week() -> None:
    grid = FixedGrid(timedelta(minutes=10), "UTC")
    origin = datetime(2026, 12, 1, tzinfo=UTC)
    assert benchmark_season({}, grid, origin) == 7 * 24 * 6


def test_season_is_at_least_one() -> None:
    grid = FixedGrid(timedelta(days=30), "UTC")
    assert benchmark_season({}, grid, datetime(2026, 12, 1, tzinfo=UTC)) == 1


@pytest.mark.parametrize("value", ["1d", "7d"])
def test_duration_season_param_is_passed_through(value: str) -> None:
    grid = FixedGrid(timedelta(minutes=10), "UTC")
    assert (
        benchmark_season({"season_length": value}, grid, datetime(2026, 12, 1, tzinfo=UTC)) == value
    )
