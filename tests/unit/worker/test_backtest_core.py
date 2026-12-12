"""The pure backtest core runs without a database or queue."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pyarrow as pa
import pytest

from peyto.executor.port import ExecutorUnavailable, RunFailed
from peyto.features import InMemoryFeatureSource
from peyto.jobqueue.client import LeaseLost
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.runner.contract import Fold, Role, RunRequest
from peyto.runner.ops import OpError, Workspace, execute
from peyto.specs.model import ForecastSpec
from peyto.testing.synthetic import default_grid, make_inputs
from peyto.timegrid import TimeGrid
from peyto.worker.backtest_core import BacktestResult, Champion, FoldRunner, run_backtest
from peyto.worker.modelops import ModelRef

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


# -- through a fold runner (the worker's executor) ---------------------------------------------


def _in_process_runner(calls: list[str] | None = None) -> FoldRunner:
    """A fold runner that executes the folds with the pure operations, as the executor would."""
    spec = _spec()

    def run(
        ref: ModelRef, history: pa.Table, folds: tuple[Fold, ...], role: Role
    ) -> list[pa.Table]:
        if calls is not None:
            calls.append(role)
        request = RunRequest(
            op="folds",
            role=role,
            run_key="k" * 32,
            model_identity=f"inproc:{ref.plugin}",
            plugin=ref.plugin,
            plugin_version=ref.plugin_version,
            params=dict(ref.params),
            seed=spec.model.seed,
            quantiles=spec.model.quantiles,
            tz=spec.time.timezone,
            folds=folds,
        )
        assert ref.cls is not None
        try:
            outcome = execute(Workspace(request, history), plugins={ref.plugin: ref.cls})
        except OpError as err:  # what the in-process executor does
            raise err.exc from None
        return [outcome.folds[key] for key in outcome.fold_order]

    return run


def test_backtest_with_fold_runner_equals_inline(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    champion = Champion(version=3, cls=SeasonalNaive, params={"season_length": 3})
    inline = _run(grid, source, champion=champion)
    runner = _run(grid, source, champion=champion, fold_runner=_in_process_runner())
    assert runner.cells.equals(inline.cells)
    assert runner.bench_cells.equals(inline.bench_cells)
    assert runner.champion_cells is not None and inline.champion_cells is not None
    assert runner.champion_cells.equals(inline.champion_cells)
    assert runner.metrics == inline.metrics
    assert runner.champion_metrics == inline.champion_metrics
    assert (runner.origins, runner.champion_version) == (inline.origins, inline.champion_version)


def test_backtest_with_fold_runner_honours_a_window(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    inline = _run(grid, source, window=10)
    runner = _run(grid, source, window=10, fold_runner=_in_process_runner())
    assert runner.cells.equals(inline.cells)


def test_fold_runner_called_once_per_role(grid: TimeGrid, source: InMemoryFeatureSource) -> None:
    calls: list[str] = []
    champion = Champion(version=3, cls=SeasonalNaive, params={})
    _run(grid, source, champion=champion, fold_runner=_in_process_runner(calls))
    assert calls == ["candidate", "champion"]
    calls.clear()
    _run(grid, source, fold_runner=_in_process_runner(calls))
    assert calls == ["candidate"]


def test_fold_runner_gets_every_origin_with_its_window_start(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    seen: list[tuple[Fold, ...]] = []
    inner = _in_process_runner()

    def spy(
        ref: ModelRef, history: pa.Table, folds: tuple[Fold, ...], role: Role
    ) -> list[pa.Table]:
        seen.append(folds)
        return inner(ref, history, folds, role)

    result = _run(grid, source, window=10, fold_runner=spy)
    assert [f.origin for f in seen[0]] == list(result.origins)
    assert all(f.history_start is not None and f.history_start <= f.origin for f in seen[0])
    assert all(f.targets and f.steps_ahead for f in seen[0])


def test_champion_run_failure_is_skipped_with_reason(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    inner = _in_process_runner()

    def failing(
        ref: ModelRef, history: pa.Table, folds: tuple[Fold, ...], role: Role
    ) -> list[pa.Table]:
        if role == "champion":
            raise RunFailed("ValueError: champion cannot fit")
        return inner(ref, history, folds, role)

    champion = Champion(version=3, cls=SeasonalNaive, params={})
    result = _run(grid, source, champion=champion, fold_runner=failing)
    assert result.champion_cells is None and result.champion_version is None
    assert result.champion_skipped == "ValueError: champion cannot fit"
    assert result.cells.num_rows > 0


def test_champion_plugin_error_is_skipped_like_the_inline_walk(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    bad = Champion(version=1, cls=SeasonalNaive, params={"season_length": -1})
    result = _run(grid, source, champion=bad, fold_runner=_in_process_runner())
    assert result.champion_skipped is not None
    assert result.champion_skipped.startswith("ValidationError: ")


@pytest.mark.parametrize("error", [LeaseLost("lost"), ExecutorUnavailable("down")])
def test_job_level_errors_are_not_a_champion_failure(
    grid: TimeGrid, source: InMemoryFeatureSource, error: Exception
) -> None:
    inner = _in_process_runner()

    def failing(
        ref: ModelRef, history: pa.Table, folds: tuple[Fold, ...], role: Role
    ) -> list[pa.Table]:
        if role == "champion":
            raise error
        return inner(ref, history, folds, role)

    champion = Champion(version=3, cls=SeasonalNaive, params={})
    with pytest.raises(type(error)):
        _run(grid, source, champion=champion, fold_runner=failing)


def test_fold_runner_walk_calls_check_before_each_origin(
    grid: TimeGrid, source: InMemoryFeatureSource
) -> None:
    calls: list[int] = []
    _run(grid, source, check=lambda: calls.append(1), fold_runner=_in_process_runner())
    assert len(calls) == N_ORIGINS
