"""Tests for the worker inputs builder and backtest origins."""

from __future__ import annotations

import itertools
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from peyto.features import InMemoryFeatureSource
from peyto.features.errors import StaleHistory
from peyto.specs.model import ForecastSpec
from peyto.testing.synthetic import default_grid, history_table, make_inputs
from peyto.timegrid import FixedGrid, TimeGrid, next_periods, previous_periods
from peyto.worker.inputs import (
    backtest_origins,
    build_inputs,
    history_start,
    training_window,
)

DATASET = "target_daily"
LOADED = datetime(2026, 12, 1, tzinfo=UTC)
AS_OF = datetime(2026, 12, 9, tzinfo=UTC)


def _spec(*, steps: int = 3, gap: int = 0, n_origins: int = 3, step: int = 2) -> ForecastSpec:
    return ForecastSpec.model_validate(
        {
            "metadata": {"name": "t", "owner": "o"},
            "data": {
                "series_keys": ["entity_id"],
                "target": {"feature_view": DATASET, "column": "y"},
                "features": {
                    "feast_project": "p",
                    "feature_service": "fs",
                    "history_window": 30,
                    "history": {"feature_view": "h", "column": "y"},
                },
            },
            "time": {
                "timezone": "America/Toronto",
                "grid": {"kind": "calendar", "calendar": "tsx"},
                "data_lag": "6h",
                "runs": [{"name": "daily", "on": "period", "steps": ["predict"]}],
            },
            "model": {"plugin": "seasonal_naive", "plugin_version": ">=0.1,<1"},
            "horizon": {"steps": steps, "gap": gap},
            "backtest": {
                "strategy": "expanding",
                "n_origins": n_origins,
                "step": step,
                "metrics": ["wape"],
            },
            "monitoring": {"actuals": {"feature_service": "l"}},
        }
    )


@pytest.fixture
def grid() -> TimeGrid:
    return default_grid()


@pytest.fixture
def source(grid: TimeGrid) -> InMemoryFeatureSource:
    inputs = make_inputs(grid, n_series=2, n_periods=30)
    src = InMemoryFeatureSource()
    src.add(DATASET, inputs.history, LOADED)
    return src


@pytest.fixture
def origin(grid: TimeGrid) -> datetime:
    return make_inputs(grid, n_series=1, n_periods=2).origin


def _build(grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime, **kw: Any) -> Any:
    spec = kw.pop("spec", _spec())
    kw.setdefault("window", 10)
    return build_inputs(spec, grid, source, origin=origin, as_of=AS_OF, **kw)


def test_history_start_window_one_is_origin(grid: TimeGrid, origin: datetime) -> None:
    assert history_start(grid, origin, 1) == origin


def test_build_inputs_window_bounds_history(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime
) -> None:
    inputs = _build(grid, source, origin)
    ds = inputs.history.column("ds").to_pylist()
    assert max(ds) == origin
    assert min(ds) == history_start(grid, origin, 10)
    assert len(ds) == 2 * 10
    assert inputs.tz == "America/Toronto"


def test_build_inputs_window_none_returns_all_history(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime
) -> None:
    inputs = _build(grid, source, origin, window=None)
    assert inputs.history.num_rows == 2 * 30


@pytest.mark.parametrize("gap", [0, 2])
def test_build_inputs_targets_and_steps_ahead(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime, gap: int
) -> None:
    inputs = _build(grid, source, origin, spec=_spec(steps=3, gap=gap))
    expected = [p.start for p in next_periods(grid, origin, gap + 3)][gap:]
    assert list(inputs.targets) == expected
    assert inputs.steps_ahead == tuple(range(gap + 1, gap + 4))


def test_build_inputs_series_filter(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime
) -> None:
    inputs = _build(grid, source, origin, series=["s1"])
    assert set(inputs.history.column("series_id").to_pylist()) == {"s1"}


@pytest.mark.parametrize("window", [None, 10])
@pytest.mark.parametrize("series", [None, ["s1"]])
def test_build_inputs_from_a_pre_read_history_matches_reading_the_source(
    grid: TimeGrid,
    source: InMemoryFeatureSource,
    origin: datetime,
    window: int | None,
    series: list[str] | None,
) -> None:
    wide = source.history(DATASET, start=None, end=AS_OF, as_of=AS_OF)  # newer than the origin
    direct = _build(grid, source, origin, window=window, series=series)
    sliced = _build(grid, source, origin, window=window, series=series, history=wide)
    assert sliced.history.equals(direct.history)
    assert sliced.targets == direct.targets


def _stale_source(grid: TimeGrid, origin: datetime) -> InMemoryFeatureSource:
    prev = previous_periods(grid, origin, 5)
    assert prev is not None
    ds = [p.start for p in prev]
    src = InMemoryFeatureSource()
    src.add(DATASET, history_table(["fresh"] * 5, ds[:5], [1.0] * 5), LOADED)
    src.add(DATASET, history_table(["fresh"], [origin], [1.0]), LOADED)
    src.add(DATASET, history_table(["late"] * 5, ds, [1.0] * 5), LOADED)
    return src


def test_build_inputs_stale_series_named(grid: TimeGrid, origin: datetime) -> None:
    src = _stale_source(grid, origin)
    with pytest.raises(StaleHistory) as exc:
        _build(grid, src, origin)
    assert list(exc.value.stale) == ["late"]
    assert exc.value.origin == origin


def test_build_inputs_missing_series_is_stale(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime
) -> None:
    with pytest.raises(StaleHistory) as exc:
        _build(grid, source, origin, series=["s0", "ghost"])
    assert list(exc.value.stale) == ["ghost"]


def _with_gone_series(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime
) -> InMemoryFeatureSource:
    """``source`` plus a series whose loads stopped before the window starts."""
    old = previous_periods(grid, origin, 25)
    assert old is not None
    ds = [p.start for p in old[:3]]
    source.add(DATASET, history_table(["gone"] * 3, ds, [1.0] * 3), LOADED)
    return source


def test_build_inputs_expected_series_come_from_the_source_so_a_vanished_one_is_stale(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime
) -> None:
    src = _with_gone_series(grid, source, origin)
    with pytest.raises(StaleHistory) as exc:
        _build(grid, src, origin)  # series=None, require_fresh=True (the predict path)
    assert list(exc.value.stale) == ["gone"]


def test_build_inputs_explicit_series_overrides_the_source_set(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime
) -> None:
    src = _with_gone_series(grid, source, origin)
    inputs = _build(grid, src, origin, series=["s0", "s1"])
    assert set(inputs.history.column("series_id").to_pylist()) == {"s0", "s1"}


def test_build_inputs_without_require_fresh_ignores_vanished_series(
    grid: TimeGrid, source: InMemoryFeatureSource, origin: datetime
) -> None:
    src = _with_gone_series(grid, source, origin)
    inputs = _build(grid, src, origin, require_fresh=False)
    assert set(inputs.history.column("series_id").to_pylist()) == {"s0", "s1"}


def test_build_inputs_require_fresh_false_passes_stale(grid: TimeGrid, origin: datetime) -> None:
    src = _stale_source(grid, origin)
    inputs = _build(grid, src, origin, require_fresh=False)
    assert set(inputs.history.column("series_id").to_pylist()) == {"fresh", "late"}


def test_backtest_origins_daily_newest_has_full_targets(grid: TimeGrid) -> None:
    last = make_inputs(grid, n_series=1, n_periods=2).origin
    spec = _spec(steps=3, gap=1, n_origins=3, step=2)
    origins = backtest_origins(spec, grid, last)
    assert len(origins) == 3
    assert list(origins) == sorted(origins)
    newest_targets = next_periods(grid, origins[-1], 4)
    assert newest_targets[-1].start == last


def test_backtest_origins_fixed_grid_spacing() -> None:
    grid = FixedGrid(timedelta(minutes=10), "UTC")
    last = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
    spec = _spec(steps=6, gap=0, n_origins=4, step=3)
    origins = backtest_origins(spec, grid, last)
    assert origins[-1] == last - timedelta(minutes=60)
    gaps = {b - a for a, b in itertools.pairwise(origins)}
    assert gaps == {timedelta(minutes=30)}


def test_backtest_origins_single_origin() -> None:
    grid = FixedGrid(timedelta(minutes=10), "UTC")
    last = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
    origins = backtest_origins(_spec(steps=2, gap=1, n_origins=1), grid, last)
    assert origins == (last - timedelta(minutes=30),)


def test_backtest_origins_too_little_history_raises() -> None:
    grid = default_grid()
    last = make_inputs(grid, n_series=1, n_periods=2).origin
    with pytest.raises(ValueError, match="history"):
        backtest_origins(_spec(n_origins=500, step=50), grid, last)


@pytest.mark.parametrize(("strategy", "expected"), [("rolling", 30), ("expanding", None)])
def test_training_window_is_the_history_window_only_for_rolling(
    strategy: str, expected: int | None
) -> None:
    base = _spec()
    spec = base.model_copy(
        update={"backtest": base.backtest.model_copy(update={"strategy": strategy})}
    )
    assert training_window(spec) == expected


class _SpySource(InMemoryFeatureSource):
    """Records the ``periods`` each read was given."""

    def __init__(self) -> None:
        super().__init__()
        self.periods_seen: list[Any] = []

    def history(self, dataset: str, **kw: Any) -> Any:
        self.periods_seen.append(kw.get("periods"))
        return super().history(dataset, **kw)


def test_build_inputs_passes_the_windows_grid_periods_including_the_origin(
    grid: TimeGrid, origin: datetime
) -> None:
    spy = _SpySource()
    spy.add(DATASET, make_inputs(grid, n_series=2, n_periods=30).history, LOADED)
    _build(grid, spy, origin)
    first = history_start(grid, origin, 10)
    expected = [p.start for p in grid.periods(first, origin)] + [origin]
    assert spy.periods_seen == [expected]
    assert len(expected) == 10


def test_build_inputs_without_a_window_passes_no_periods(grid: TimeGrid, origin: datetime) -> None:
    spy = _SpySource()
    spy.add(DATASET, make_inputs(grid, n_series=2, n_periods=30).history, LOADED)
    _build(grid, spy, origin, window=None)
    assert spy.periods_seen == [None]
