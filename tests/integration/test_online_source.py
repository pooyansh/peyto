"""FeastOnlineSource: one online lookup that equals the offline history of the same window."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

import psycopg
import pytest
from api_job_support import spec_content
from feast import FeatureStore

from peyto.features.errors import StaleHistory
from peyto.features.feast import FeastFeatureSource
from peyto.features.online import FeastOnlineSource
from peyto.features.port import observation_table
from peyto.features.postgres import load_feast_observations
from peyto.specs.model import ForecastSpec
from peyto.timegrid import CalendarGrid, TimeGrid, build_grid
from peyto.worker.inputs import history_start

Db = dict[str, psycopg.Connection[Any]]
DATASET = "target_values"
WINDOW = 6
SERIES = ("a", "b")


@pytest.fixture(autouse=True)
def _clean(features_conns: Db, feast_store: FeatureStore) -> None:
    features_conns["super"].execute(
        "TRUNCATE features.target_values, features.target_recent, online.peyto_target_recent"
    )


def _spec() -> ForecastSpec:
    content = spec_content("online_parity")
    content["data"]["target"]["feature_view"] = DATASET
    content["data"]["features"]["history_window"] = WINDOW
    return ForecastSpec.model_validate(content)


def _weekdays(start: date, n: int) -> list[date]:
    days = [start + timedelta(days=i) for i in range(n * 2)]
    return [d for d in days if d.weekday() < 5][:n]


def _daily() -> TimeGrid:
    return CalendarGrid(_weekdays(date(2026, 3, 2), 20), "UTC")


def _ten_minutes() -> TimeGrid:
    return build_grid({"kind": "fixed", "every": "10m"}, "UTC")


def _setup(
    grid: TimeGrid,
    first: datetime,
    count: int,
    features_conns: Db,
    feast_source_for: Callable[..., FeastFeatureSource],
) -> tuple[FeastFeatureSource, datetime, datetime]:
    """Load ``count`` periods per series; return source, origin and the materialize as_of."""
    starts = [p.start for p in grid.periods(first, first + timedelta(days=60))][:count]
    for k, sid in enumerate(SERIES):
        ys = [100.0 * k + i for i in range(count)]
        ys[count - 3] = math.nan if k == 0 else ys[count - 3]  # NaN inside the window
        load_feast_observations(
            features_conns["loader"],
            observation_table([sid] * count, starts, ys),
            datetime.now(UTC) - timedelta(minutes=30),
        )
    source = feast_source_for("feast_worker")
    as_of = datetime.now(UTC)
    source.materialize(as_of, windows={DATASET: WINDOW})
    return source, starts[-1], as_of


@pytest.mark.parametrize(
    ("make_grid", "first"),
    [
        pytest.param(_daily, datetime(2026, 3, 2, tzinfo=UTC), id="daily-calendar"),
        pytest.param(_ten_minutes, datetime(2026, 3, 2, tzinfo=UTC), id="ten-minute"),
    ],
)
def test_exploded_window_equals_the_offline_history(
    make_grid: Callable[[], TimeGrid],
    first: datetime,
    features_conns: Db,
    feast_source_for: Callable[..., FeastFeatureSource],
    feast_store: FeatureStore,
) -> None:
    grid = make_grid()
    source, origin, as_of = _setup(grid, first, 12, features_conns, feast_source_for)

    online = FeastOnlineSource(feast_store).latest_history(_spec(), grid, SERIES, origin)

    start = history_start(grid, origin, WINDOW)
    periods = [*(p.start for p in grid.periods(start, origin)), origin]
    offline = source.history(
        DATASET, start=start, end=origin, as_of=as_of, series=SERIES, periods=periods
    )
    # The offline path drops stored NaN (I-21); the online one keeps it. Compare the rest.
    assert online.num_rows == len(SERIES) * WINDOW
    keep = [i for i, y in enumerate(online["y"].to_pylist()) if not math.isnan(y)]
    assert online.take(keep).equals(offline)
    assert sum(math.isnan(y) for y in online["y"].to_pylist()) == 1


@pytest.mark.parametrize(
    ("make_grid", "first"),
    [
        pytest.param(_daily, datetime(2026, 3, 2, tzinfo=UTC), id="daily-calendar"),
        pytest.param(_ten_minutes, datetime(2026, 3, 2, tzinfo=UTC), id="ten-minute"),
    ],
)
def test_a_missing_middle_period_leaves_a_gap_and_does_not_shift_older_values(
    make_grid: Callable[[], TimeGrid],
    first: datetime,
    features_conns: Db,
    feast_source_for: Callable[..., FeastFeatureSource],
    feast_store: FeatureStore,
) -> None:
    grid = make_grid()
    count, missing = 12, 8  # window 6 covers positions 6..11; position 8 was never loaded
    starts = [p.start for p in grid.periods(first, first + timedelta(days=60))][:count]
    keep = [i for i in range(count) if i != missing]
    load_feast_observations(
        features_conns["loader"],
        observation_table(["a"] * len(keep), [starts[i] for i in keep], [float(i) for i in keep]),
        datetime.now(UTC) - timedelta(minutes=30),
    )
    source = feast_source_for("feast_worker")
    as_of = datetime.now(UTC)
    source.materialize(as_of, windows={DATASET: WINDOW})
    origin = starts[-1]

    online = FeastOnlineSource(feast_store).latest_history(_spec(), grid, ("a",), origin)

    start = history_start(grid, origin, WINDOW)
    periods = [*(p.start for p in grid.periods(start, origin)), origin]
    offline = source.history(
        DATASET, start=start, end=origin, as_of=as_of, series=("a",), periods=periods
    )
    assert online.to_pydict()["y"] == [6.0, 7.0, 9.0, 10.0, 11.0]
    assert online.equals(offline)


def test_a_series_not_at_the_origin_or_missing_is_reported(
    features_conns: Db,
    feast_source_for: Callable[..., FeastFeatureSource],
    feast_store: FeatureStore,
) -> None:
    grid = _ten_minutes()
    first = datetime(2026, 3, 2, tzinfo=UTC)
    _, origin, _ = _setup(grid, first, 12, features_conns, feast_source_for)
    reader = FeastOnlineSource(feast_store)

    with pytest.raises(StaleHistory) as caught:
        reader.latest_history(_spec(), grid, ("a", "ghost"), origin + timedelta(minutes=10))
    assert caught.value.stale == ("a", "ghost")

    with pytest.raises(StaleHistory) as caught:
        reader.latest_history(_spec(), grid, ("a", "ghost", "b"), origin)
    assert caught.value.stale == ("ghost",)


def test_no_series_gives_an_empty_table(feast_store: FeatureStore) -> None:
    got = FeastOnlineSource(feast_store).latest_history(
        _spec(), _ten_minutes(), (), datetime(2026, 3, 2, tzinfo=UTC)
    )
    assert got.num_rows == 0
