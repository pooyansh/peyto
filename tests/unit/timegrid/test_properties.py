import itertools
from datetime import UTC, datetime, time, timedelta

from conftest import TZ, market_days
from hypothesis import given, settings
from hypothesis import strategies as st

from peyto.timegrid import CalendarGrid, FixedGrid, TimeGrid, last_complete, next_periods

GRIDS: list[TimeGrid] = [
    FixedGrid(timedelta(minutes=10), "UTC"),
    FixedGrid(timedelta(days=1), "America/Toronto"),
    CalendarGrid(market_days(), TZ),
    CalendarGrid(
        market_days(), TZ, every=timedelta(minutes=10), session=(time(9, 30), time(16, 0))
    ),
]
START = datetime(2026, 11, 5, tzinfo=UTC)
SPAN_S = int((datetime(2027, 1, 25, tzinfo=UTC) - START).total_seconds())

ats = st.integers(0, SPAN_S).map(lambda s: START + timedelta(seconds=s))
lags = st.integers(0, 12 * 3600).map(lambda s: timedelta(seconds=s))
grids = st.sampled_from(GRIDS)


@settings(max_examples=60, deadline=None)
@given(grids, ats, lags)
def test_last_complete_is_latest_complete(g: TimeGrid, at: datetime, lag: timedelta) -> None:
    p = last_complete(g, at, lag)
    assert p.end + lag <= at
    nxt = next_periods(g, p.start, 1)[0]
    assert not nxt.end + lag <= at


@settings(max_examples=60, deadline=None)
@given(grids, ats)
def test_next_periods_strictly_increasing_and_chained(g: TimeGrid, t: datetime) -> None:
    ps = next_periods(g, t, 5)
    starts = [p.start for p in ps]
    assert all(a < b for a, b in itertools.pairwise(starts))
    assert ps[0].start > t
    for prev, cur in itertools.pairwise(ps):
        assert next_periods(g, prev.start, 1)[0] == cur
