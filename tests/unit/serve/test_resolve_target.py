"""Matching a target time to a forecast period on the served grid."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from peyto.serve.target import (
    AlreadyObserved,
    BeyondHorizon,
    InForecastGap,
    NotAPeriod,
    TargetError,
    resolve_target,
)
from peyto.timegrid import CalendarGrid, FixedGrid, TimeGrid, target_periods

TOR = ZoneInfo("America/Toronto")
STEP = timedelta(minutes=10)
ORIGIN = datetime(2026, 12, 8, 11, 50, tzinfo=UTC)


def _resolve(grid: TimeGrid, origin: datetime, at: datetime, steps: int = 4, gap: int = 0):  # type: ignore[no-untyped-def]
    targets = target_periods(grid, origin, steps, gap)
    return resolve_target(grid, origin, targets, at, gap=gap)


def test_a_time_inside_a_bar_gives_that_bar_and_its_lag() -> None:
    period, h = _resolve(FixedGrid(STEP, "UTC"), ORIGIN, datetime(2026, 12, 8, 12, 14, tzinfo=UTC))

    assert period.start == datetime(2026, 12, 8, 12, 10, tzinfo=UTC)
    assert period.end == datetime(2026, 12, 8, 12, 20, tzinfo=UTC)
    assert h == 2


def test_a_time_exactly_at_a_bar_start_belongs_to_that_bar() -> None:
    period, h = _resolve(FixedGrid(STEP, "UTC"), ORIGIN, datetime(2026, 12, 8, 12, 0, tzinfo=UTC))

    assert period.start == datetime(2026, 12, 8, 12, 0, tzinfo=UTC) and h == 1


def test_a_time_in_the_last_bar_gives_the_last_lag() -> None:
    period, h = _resolve(
        FixedGrid(STEP, "UTC"), ORIGIN, datetime(2026, 12, 8, 12, 39, 59, tzinfo=UTC)
    )

    assert period.start == datetime(2026, 12, 8, 12, 30, tzinfo=UTC) and h == 4


def test_the_time_may_come_in_any_zone() -> None:
    at = datetime(2026, 12, 8, 7, 14, tzinfo=TOR)  # 12:14 UTC
    _, h = _resolve(FixedGrid(STEP, "UTC"), ORIGIN, at)

    assert h == 2


def test_the_end_of_the_last_bar_is_beyond_the_horizon() -> None:
    with pytest.raises(BeyondHorizon) as err:
        _resolve(FixedGrid(STEP, "UTC"), ORIGIN, datetime(2026, 12, 8, 12, 40, tzinfo=UTC))

    assert "2026-12-08T12:30:00+00:00" in str(err.value)
    assert err.value.boundary == datetime(2026, 12, 8, 12, 30, tzinfo=UTC)


@pytest.mark.parametrize("minute", [50, 55, 30])
def test_a_time_at_or_before_the_origin_is_already_observed(minute: int) -> None:
    with pytest.raises(AlreadyObserved) as err:
        _resolve(FixedGrid(STEP, "UTC"), ORIGIN, datetime(2026, 12, 8, 11, minute, tzinfo=UTC))

    assert "2026-12-08T11:50:00+00:00" in str(err.value)
    assert err.value.boundary == datetime(2026, 12, 8, 12, 0, tzinfo=UTC)  # the first forecastable


def test_a_time_inside_the_gap_names_the_first_forecastable_period() -> None:
    grid = FixedGrid(STEP, "UTC")
    with pytest.raises(InForecastGap) as err:
        _resolve(grid, ORIGIN, datetime(2026, 12, 8, 12, 12, tzinfo=UTC), gap=2)

    assert err.value.boundary == datetime(2026, 12, 8, 12, 20, tzinfo=UTC)
    assert "2026-12-08T12:20:00+00:00" in str(err.value)


def test_with_a_gap_h_counts_from_the_gap() -> None:
    _, h = _resolve(
        FixedGrid(STEP, "UTC"), ORIGIN, datetime(2026, 12, 8, 12, 20, tzinfo=UTC), gap=2
    )

    assert h == 3


@pytest.fixture
def market() -> CalendarGrid:
    days = [date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9), date(2026, 12, 11)]
    return CalendarGrid(days, "America/Toronto")  # 12-10 is a holiday


def test_a_holiday_is_not_a_period_and_names_the_next_market_day(market: CalendarGrid) -> None:
    origin = datetime(2026, 12, 8, tzinfo=TOR)
    with pytest.raises(NotAPeriod) as err:
        _resolve(market, origin, datetime(2026, 12, 10, 14, 0, tzinfo=TOR), steps=2)

    assert err.value.boundary == datetime(2026, 12, 11, tzinfo=TOR)
    assert "2026-12-11T05:00:00+00:00" in str(err.value)


def test_a_market_day_is_matched_by_the_local_day(market: CalendarGrid) -> None:
    period, h = _resolve(
        market,
        datetime(2026, 12, 8, tzinfo=TOR),
        datetime(2026, 12, 11, 23, 0, tzinfo=TOR),
        steps=2,
    )

    assert period.start == datetime(2026, 12, 11, tzinfo=TOR) and h == 2


def test_a_session_grid_at_night_names_the_next_open() -> None:
    grid = CalendarGrid(
        [date(2026, 12, 8), date(2026, 12, 9)],
        "America/Toronto",
        STEP * 3,
        (time(9, 30), time(10, 30)),
    )
    origin = datetime(2026, 12, 8, 10, 0, tzinfo=TOR)
    with pytest.raises(NotAPeriod) as err:
        _resolve(grid, origin, datetime(2026, 12, 8, 22, 0, tzinfo=TOR), steps=2)

    assert err.value.boundary == datetime(2026, 12, 9, 9, 30, tzinfo=TOR)
    assert "2026-12-09T14:30:00+00:00" in str(err.value)


def test_a_session_grid_matches_a_bar_inside_the_session() -> None:
    grid = CalendarGrid(
        [date(2026, 12, 8), date(2026, 12, 9)],
        "America/Toronto",
        STEP * 3,
        (time(9, 30), time(10, 30)),
    )
    origin = datetime(2026, 12, 8, 9, 30, tzinfo=TOR)
    period, h = _resolve(grid, origin, datetime(2026, 12, 8, 10, 5, tzinfo=TOR), steps=2)

    assert period.start == datetime(2026, 12, 8, 10, 0, tzinfo=TOR) and h == 1


def test_all_target_errors_share_a_base() -> None:
    for exc in (NotAPeriod, AlreadyObserved, InForecastGap, BeyondHorizon):
        assert issubclass(exc, TargetError)


def test_every_boundary_is_a_time_that_resolves_when_retried() -> None:
    grid = FixedGrid(STEP, "UTC")
    for at in (
        datetime(2026, 12, 8, 11, 55, tzinfo=UTC),  # observed
        datetime(2026, 12, 8, 12, 5, tzinfo=UTC),  # gap
        datetime(2026, 12, 8, 13, 0, tzinfo=UTC),  # beyond
    ):
        with pytest.raises(TargetError) as err:
            _resolve(grid, ORIGIN, at, gap=1)
        assert err.value.boundary is not None
        _resolve(grid, ORIGIN, err.value.boundary, gap=1)  # does not raise


def _night_grid() -> CalendarGrid:
    days = [date(2026, 12, d) for d in range(7, 12)]
    return CalendarGrid(days, "UTC", STEP * 3, (time(9, 30), time(10, 30)))


def test_a_night_before_the_origin_is_already_observed_not_a_missing_period() -> None:
    origin = datetime(2026, 12, 9, 10, 0, tzinfo=UTC)
    with pytest.raises(AlreadyObserved) as err:
        _resolve(_night_grid(), origin, datetime(2026, 12, 8, 22, 0, tzinfo=UTC), steps=2)

    assert err.value.boundary == datetime(2026, 12, 10, 9, 30, tzinfo=UTC)
    _resolve(_night_grid(), origin, err.value.boundary, steps=2)


def test_a_night_past_the_horizon_is_beyond_the_horizon_not_a_missing_period() -> None:
    origin = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)
    with pytest.raises(BeyondHorizon) as err:
        _resolve(_night_grid(), origin, datetime(2026, 12, 10, 22, 0, tzinfo=UTC), steps=2)

    assert err.value.boundary == datetime(2026, 12, 9, 10, 0, tzinfo=UTC)  # the last target
    _resolve(_night_grid(), origin, err.value.boundary, steps=2)


def test_a_night_between_the_origin_and_the_first_target_names_the_next_open() -> None:
    origin = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)
    with pytest.raises(NotAPeriod) as err:
        _resolve(_night_grid(), origin, datetime(2026, 12, 8, 22, 0, tzinfo=UTC), steps=2)

    assert err.value.boundary == datetime(2026, 12, 9, 9, 30, tzinfo=UTC)


def test_a_night_inside_the_gap_is_clamped_to_the_first_forecastable_period() -> None:
    origin = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)
    with pytest.raises(InForecastGap) as err:
        _resolve(_night_grid(), origin, datetime(2026, 12, 8, 22, 0, tzinfo=UTC), steps=2, gap=2)

    assert err.value.boundary == datetime(2026, 12, 10, 9, 30, tzinfo=UTC)
    _resolve(_night_grid(), origin, err.value.boundary, steps=2, gap=2)


def test_a_far_future_time_is_beyond_the_horizon() -> None:
    at = datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
    with pytest.raises(BeyondHorizon):
        _resolve(FixedGrid(STEP, "UTC"), ORIGIN, at)


def test_a_far_past_time_is_already_observed_even_when_its_utc_value_overflows() -> None:
    at = datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=5)))
    with pytest.raises(AlreadyObserved) as err:
        _resolve(FixedGrid(STEP, "UTC"), ORIGIN, at)

    assert err.value.boundary == datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
