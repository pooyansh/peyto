from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from peyto.timegrid import CalendarGrid, DurationLag, max_resolved_lag, resolve_lag

TOR = ZoneInfo("America/Toronto")


def test_int_lag_skips_holidays_and_weekends(daily_grid: CalendarGrid) -> None:
    t = datetime(2026, 12, 29, tzinfo=TOR)
    assert resolve_lag(daily_grid, t, 1) == datetime(2026, 12, 24, tzinfo=TOR)
    assert resolve_lag(daily_grid, t, 3) == datetime(2026, 12, 22, tzinfo=TOR)


def test_duration_lag_on_session_grid(session_grid: CalendarGrid) -> None:
    lag = DurationLag(timedelta(days=1))
    assert resolve_lag(session_grid, datetime(2026, 12, 8, 10, 0, tzinfo=TOR), lag) == datetime(
        2026, 12, 7, 10, 0, tzinfo=TOR
    )
    assert resolve_lag(session_grid, datetime(2026, 12, 29, 10, 0, tzinfo=TOR), lag) is None


def test_max_resolved_lag_daily_market_grid(daily_grid: CalendarGrid) -> None:
    # A 7-day lag spans 5 trading days (more with holidays); plus window 5 => >= 10.
    n = max_resolved_lag(
        daily_grid,
        [1, DurationLag(timedelta(days=7))],
        window=5,
        at=datetime(2026, 12, 31, 12, tzinfo=TOR),
    )
    assert n >= 10
    assert n <= 12


@pytest.mark.parametrize("bad", [0, -3, True])
def test_max_resolved_lag_rejects_invalid_int_lags(daily_grid: CalendarGrid, bad: int) -> None:
    with pytest.raises(ValueError):
        max_resolved_lag(daily_grid, [bad], 5, datetime(2026, 12, 8, tzinfo=TOR))


def test_max_resolved_lag_rejects_non_positive_duration(daily_grid: CalendarGrid) -> None:
    with pytest.raises(ValueError):
        max_resolved_lag(
            daily_grid, [DurationLag(timedelta(0))], 5, datetime(2026, 12, 8, tzinfo=TOR)
        )
