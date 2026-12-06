"""Navigation primitives agree with the generic search; plugin grids keep working."""

from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest
from conftest import TZ, market_days
from hypothesis import given, settings
from hypothesis import strategies as st

from peyto.timegrid import (
    CalendarGrid,
    FixedGrid,
    Period,
    TimeGrid,
    last_complete,
    next_periods,
    previous_periods,
    run_times,
    target_periods,
)
from peyto.timegrid.period import _search_after, _search_before, period_starting

NAVIGABLE: list[CalendarGrid | FixedGrid] = [
    FixedGrid(timedelta(minutes=10), "UTC"),
    FixedGrid(timedelta(days=1), "America/Toronto"),
    FixedGrid(timedelta(days=3), "America/Toronto"),
    FixedGrid(timedelta(hours=7), "America/Toronto", anchor=datetime(2026, 3, 1, 5, tzinfo=UTC)),
    CalendarGrid(market_days(), TZ),
    CalendarGrid(
        market_days(), TZ, every=timedelta(minutes=10), session=(time(9, 30), time(16, 0))
    ),
]
START = datetime(2026, 10, 25, tzinfo=UTC)  # spans both Toronto DST changes' neighbourhood
SPAN_S = int((datetime(2027, 3, 20, tzinfo=UTC) - START).total_seconds())
ats = st.integers(0, SPAN_S).map(lambda s: START + timedelta(seconds=s))
grids = st.sampled_from(NAVIGABLE)


class PluginGrid:
    """Implements only the minimal protocol (``tz`` + ``periods``)."""

    def __init__(self) -> None:
        self.tz = ZoneInfo("UTC")

    def periods(self, start: datetime, end: datetime) -> tuple[Period, ...]:
        hour = timedelta(hours=1)
        s = start.replace(minute=0, second=0, microsecond=0)
        out = []
        while s < end:
            if s >= start:
                out.append(Period(s, s + hour))
            s += hour
        return tuple(out)


@settings(max_examples=80, deadline=None)
@given(grids, ats, st.integers(1, 40))
def test_after_and_before_match_generic_search(
    g: CalendarGrid | FixedGrid, t: datetime, n: int
) -> None:
    assert g.after(t, n) == _search_after(g, t, n)
    assert g.before(t, n) == _search_before(g, t, n)


@settings(max_examples=80, deadline=None)
@given(grids, ats)
def test_period_starting_matches_periods_lookup(g: CalendarGrid | FixedGrid, t: datetime) -> None:
    expected = next(iter(g.periods(t, t + timedelta(microseconds=1))), None)
    assert g.period_starting(t) == (expected if expected and expected.start == t else None)
    for p in g.after(t, 2):
        assert g.period_starting(p.start) == p


@pytest.mark.parametrize("g", NAVIGABLE)
def test_navigation_accepts_non_utc_instants(g: CalendarGrid | FixedGrid) -> None:
    t = datetime(2026, 12, 7, 10, 0, tzinfo=ZoneInfo(TZ))
    assert g.after(t, 3) == g.after(t.astimezone(UTC), 3)
    assert g.before(t, 3) == g.before(t.astimezone(UTC), 3)


def test_fixed_after_and_before_exclude_exact_boundary() -> None:
    g = FixedGrid(timedelta(minutes=10), "UTC")
    t = datetime(2026, 12, 7, 10, 0, tzinfo=UTC)
    assert g.after(t, 1)[0].start == t + timedelta(minutes=10)
    assert g.before(t, 1)[0].start == t - timedelta(minutes=10)


def test_calendar_navigation_runs_out_gracefully(daily_grid: CalendarGrid) -> None:
    far = datetime(2030, 1, 1, tzinfo=UTC)
    assert daily_grid.after(far, 3) == ()
    assert len(daily_grid.before(datetime(2026, 11, 3, tzinfo=ZoneInfo(TZ)), 5)) == 1


def test_calendar_table_is_built_once(session_grid: CalendarGrid) -> None:
    s, e = datetime(2026, 11, 2, tzinfo=UTC), datetime(2026, 12, 2, tzinfo=UTC)
    first = session_grid.periods(s, e)
    assert session_grid.periods(s, e) == first
    assert session_grid._all is not None


@pytest.fixture
def plugin() -> TimeGrid:
    return PluginGrid()


def test_plugin_grid_works_with_every_free_function(plugin: TimeGrid) -> None:
    t = datetime(2026, 12, 7, 10, 30, tzinfo=UTC)
    nxt = next_periods(plugin, t, 3)
    assert [p.start.hour for p in nxt] == [11, 12, 13]
    prev = previous_periods(plugin, t, 2)
    assert prev is not None
    assert [p.start.hour for p in prev] == [9, 10]
    assert last_complete(plugin, t, timedelta(0)).start == datetime(2026, 12, 7, 9, tzinfo=UTC)
    assert target_periods(plugin, t, 2, gap=1)[0].start.hour == 12
    assert period_starting(plugin, datetime(2026, 12, 7, 10, tzinfo=UTC)) is not None
    assert period_starting(plugin, t) is None
    due = run_times(plugin, timedelta(minutes=5), t, t + timedelta(hours=2))
    assert due == (
        datetime(2026, 12, 7, 11, 5, tzinfo=UTC),
        datetime(2026, 12, 7, 12, 5, tzinfo=UTC),
    )


def test_plugin_grid_previous_returns_none_when_unreachable(plugin: TimeGrid) -> None:
    class Empty(PluginGrid):
        def periods(self, start: datetime, end: datetime) -> tuple[Period, ...]:
            return ()

    t = datetime(2026, 12, 7, tzinfo=UTC)
    assert previous_periods(Empty(), t, 1) is None
    with pytest.raises(ValueError):
        next_periods(Empty(), t, 1)
    with pytest.raises(ValueError):
        last_complete(Empty(), t, timedelta(0))
