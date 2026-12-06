from datetime import UTC, datetime, timedelta

import pytest

from peyto.timegrid import FixedGrid, last_complete, next_periods


def test_ten_minute_origin_and_targets() -> None:
    g = FixedGrid(every=timedelta(minutes=10), tz="UTC")
    o = last_complete(
        g, at=datetime(2026, 12, 8, 10, 23, tzinfo=UTC), data_lag=timedelta(minutes=2)
    )
    assert o.start == datetime(2026, 12, 8, 10, 10, tzinfo=UTC)
    assert [p.start.minute for p in next_periods(g, o.start, 3)] == [20, 30, 40]


def test_daily_fixed_grid_is_local_midnight_and_dst_safe() -> None:
    g = FixedGrid(every=timedelta(days=1), tz="America/Toronto")
    ps = g.periods(datetime(2026, 3, 7, 5, tzinfo=UTC), datetime(2026, 3, 10, 4, tzinfo=UTC))
    assert [p.end - p.start for p in ps] == [
        timedelta(hours=24),
        timedelta(hours=23),
        timedelta(hours=24),
    ]


def test_naive_datetime_rejected() -> None:
    g = FixedGrid(every=timedelta(minutes=10), tz="UTC")
    with pytest.raises(ValueError):
        g.periods(datetime(2026, 1, 1), datetime(2026, 1, 2))
    with pytest.raises(ValueError):
        last_complete(g, datetime(2026, 1, 1), timedelta(0))


@pytest.mark.parametrize("every", [timedelta(0), timedelta(minutes=-5)])
def test_non_positive_every_rejected(every: timedelta) -> None:
    with pytest.raises(ValueError):
        FixedGrid(every=every, tz="UTC")
