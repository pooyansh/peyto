"""The pure backtest core runs without a database or queue."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from peyto.features import InMemoryFeatureSource
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.specs.model import ForecastSpec
from peyto.testing.synthetic import default_grid, make_inputs
from peyto.timegrid import TimeGrid
from peyto.worker.backtest_core import BacktestResult, Champion, run_backtest

DATASET = "target_daily"
LOADED = datetime(2026, 12, 1, tzinfo=UTC)
AS_OF = datetime(2026, 12, 9, tzinfo=UTC)
N_SERIES = 2
STEPS = 3
N_ORIGINS = 3


def _spec() -> ForecastSpec:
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
            "horizon": {"steps": STEPS, "gap": 0},
            "backtest": {
                "strategy": "expanding",
                "n_origins": N_ORIGINS,
                "step": 2,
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
    src = InMemoryFeatureSource()
    src.add(DATASET, make_inputs(grid, n_series=N_SERIES, n_periods=40).history, LOADED)
    return src


def _run(grid: TimeGrid, source: InMemoryFeatureSource, **kw: Any) -> BacktestResult:
    return run_backtest(_spec(), grid, source, SeasonalNaive, AS_OF, **kw)


def test_run_backtest_scores_every_origin_and_series(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    result = _run(grid, source)
    assert len(result.origins) == N_ORIGINS
    assert list(result.origins) == sorted(result.origins)
    assert result.cells.num_rows > 0
    assert result.bench_cells.num_rows == result.cells.num_rows
    assert result.champion_cells is None
    assert result.champion_metrics is None
    assert result.champion_skipped is None


def test_run_backtest_metrics_are_finite_floats(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    metrics = _run(grid, source).metrics
    assert metrics
    assert "wape" in metrics
    assert all(isinstance(v, float) for v in metrics.values())


def test_run_backtest_with_champion_scores_its_cells(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    champion = Champion(version=3, cls=SeasonalNaive, params={})
    result = _run(grid, source, champion=champion)
    assert result.champion_cells is not None
    assert result.champion_cells.num_rows == result.cells.num_rows
    assert result.champion_metrics
    assert result.champion_skipped is None


def test_run_backtest_drops_a_failing_champion(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    bad = Champion(version=1, cls=SeasonalNaive, params={"season_length": -1})
    result = _run(grid, source, champion=bad)
    assert result.champion_cells is None
    assert result.champion_skipped is not None
    assert result.cells.num_rows > 0


def test_run_backtest_calls_check_before_each_origin(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    calls: list[int] = []
    _run(grid, source, check=lambda: calls.append(1))
    assert len(calls) == N_ORIGINS


def test_run_backtest_propagates_an_exception_from_check(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    def lost() -> None:
        raise RuntimeError("lease lost")

    with pytest.raises(RuntimeError, match="lease lost"):
        _run(grid, source, check=lost)


def test_run_backtest_without_history_raises(grid: TimeGrid) -> None:
    with pytest.raises(ValueError, match="no observations"):
        _run(grid, InMemoryFeatureSource())
