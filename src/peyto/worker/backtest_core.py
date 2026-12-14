"""Pure walk-forward backtest: no database, no queue, no registry."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc

from peyto.contracts import TS_UTC, Forecaster, ForecastInputs
from peyto.executor.port import Detached, ExecutorUnavailable, ImageUnavailable, RunFailed
from peyto.features import FeatureSource
from peyto.jobqueue.client import LeaseLost
from peyto.metrics import score_forecasts, summarize
from peyto.plugins.discovery import discover_plugins
from peyto.runner.contract import Fold, Role
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, to_utc
from peyto.worker.errors import clean_error
from peyto.worker.inputs import backtest_origins, build_inputs, history_start, training_window
from peyto.worker.modelops import ModelRef
from peyto.worker.numeric import finite_metrics
from peyto.worker.specs import build_plugin, fit_model

__all__ = [
    "BENCHMARK_PLUGIN",
    "PASS_THROUGH",
    "BacktestResult",
    "Champion",
    "FoldRunner",
    "benchmark_season",
    "predict_benchmark",
    "run_backtest",
    "shortest_series",
]

log = logging.getLogger(__name__)

BENCHMARK_PLUGIN = "seasonal_naive"
WEEK = timedelta(days=7)


FoldRunner = Callable[[ModelRef, pa.Table, tuple[Fold, ...], Role], list[pa.Table]]
"""Runs one model over every fold of a backtest and returns one forecast table per fold."""

# Not a champion's own failure: the job has to know (lease lost, detached, executor trouble).
PASS_THROUGH = (LeaseLost, Detached, ExecutorUnavailable, ImageUnavailable)


@dataclass(frozen=True)
class Champion:
    """The champion's registered version, plugin class and the params it was saved with.

    ``ref`` names the same model for a fold runner; without it one is built from the class.
    A champion that lives in a model image has a ``ref`` and no class: only a fold runner can
    score it.
    """

    version: int
    cls: type[Forecaster] | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    ref: ModelRef | None = None


@dataclass(frozen=True)
class BacktestResult:
    """Scored backtest cells and summaries.

    Attributes:
        cells: Scored cells of the candidate model.
        bench_cells: Scored cells of the seasonal-naive benchmark.
        champion_cells: Scored cells of the champion, or ``None`` when none was scored.
        metrics: Finite candidate summary metrics (relative to the benchmark).
        origins: Backtest origins, ascending.
        champion_metrics: Finite champion summary metrics, or ``None`` with no champion cells.
        champion_skipped: Why the champion was dropped mid-walk, if it was.
        champion_version: Version of the champion that was scored, ``None`` when there was none
            or it was dropped.
    """

    cells: pa.Table
    bench_cells: pa.Table
    champion_cells: pa.Table | None
    metrics: dict[str, float]
    origins: tuple[datetime, ...]
    champion_metrics: dict[str, float] | None = None
    champion_skipped: str | None = None
    champion_version: int | None = None


@dataclass
class _Walk:
    forecasts: dict[str, list[pa.Table]]
    first: datetime
    last: datetime
    champion_skipped: str | None = None


def benchmark_season(params: Mapping[str, Any], grid: TimeGrid, first_origin: datetime) -> Any:
    """Season of the seasonal-naive benchmark.

    The model's ``season_length`` param when it has one; otherwise weekly seasonality, i.e. the
    number of grid periods that start in the 7 days before ``first_origin`` (5 for a daily
    weekday calendar, 1008 for a 10-minute grid), at least 1.
    """
    if "season_length" in params:
        return params["season_length"]
    return max(1, len(grid.periods(to_utc(first_origin) - WEEK, to_utc(first_origin))))


def shortest_series(history: pa.Table, origin: datetime) -> int:
    """Rows of the shortest series up to ``origin`` (a season cannot exceed it); 1 when empty."""
    known = history.filter(pc.less_equal(history["ds"], pa.scalar(origin, TS_UTC)))
    counts = known.group_by("series_id").aggregate([("ds", "count")])["ds_count"]
    return int(pc.min(counts).as_py() or 1)


def _predict_candidate(
    cls: type[Forecaster], spec: ForecastSpec, inputs: ForecastInputs
) -> pa.Table:
    return fit_model(cls, spec, inputs).predict(inputs, quantiles=spec.model.quantiles).table


def predict_benchmark(
    benchmark: type[Forecaster], spec: ForecastSpec, inputs: ForecastInputs, season: Any
) -> pa.Table:
    """The seasonal-naive benchmark's forecast table for ``inputs`` (no fit needed)."""
    model = build_plugin(benchmark, {"season_length": season})
    return model.predict(inputs, quantiles=spec.model.quantiles).table


def _predict_champion(champion: Champion, spec: ForecastSpec, inputs: ForecastInputs) -> pa.Table:
    """Refit the champion's plugin with its saved params on this origin's inputs, then predict."""
    if champion.cls is None:
        raise ValueError(f"champion v{champion.version} can only be scored through a fold runner")
    model = fit_model(champion.cls, spec, inputs, params=champion.params)
    return model.predict(inputs, quantiles=spec.model.quantiles).table


def _read_history(
    spec: ForecastSpec, source: FeatureSource, as_of: datetime, end: datetime
) -> pa.Table:
    """The one feature read: all history known at ``as_of`` up to ``end``.

    Not given the grid's ``periods``: the read starts at the first observation, which only the
    source knows, so the adapter derives its own candidates.
    """
    history = source.history(spec.data.target.feature_view, start=None, end=end, as_of=as_of)
    if history.num_rows == 0:
        raise ValueError("no observations known at the job's as_of")
    return history


def _between(table: pa.Table, first: datetime, last: datetime) -> pa.Table:
    """Rows with ``first <= ds <= last``."""
    ds = table["ds"]
    keep = pc.and_(
        pc.greater_equal(ds, pa.scalar(first, TS_UTC)), pc.less_equal(ds, pa.scalar(last, TS_UTC))
    )
    return table.filter(keep)


def _walk_origins(
    spec: ForecastSpec,
    grid: TimeGrid,
    source: FeatureSource,
    as_of: datetime,
    check: Callable[[], None] | None,
    *,
    history: pa.Table,
    origins: tuple[datetime, ...],
    cls: type[Forecaster],
    benchmark: type[Forecaster],
    season: Any,
    champion: Champion | None,
    window: int | None,
) -> _Walk:
    forecasts: dict[str, list[pa.Table]] = {"candidate": [], "benchmark": [], "champion": []}
    first = last = None
    skipped: str | None = None
    for origin in origins:
        if check is not None:
            check()
        inputs = build_inputs(
            spec,
            grid,
            source,
            origin=origin,
            as_of=as_of,
            window=window,
            require_fresh=False,
            history=history,
        )
        forecasts["candidate"].append(_predict_candidate(cls, spec, inputs))
        forecasts["benchmark"].append(predict_benchmark(benchmark, spec, inputs, season))
        if champion is not None:
            try:
                forecasts["champion"].append(_predict_champion(champion, spec, inputs))
            except Exception as exc:
                # An incompatible champion must not block the candidate's backtest.
                skipped = f"{type(exc).__name__}: {exc}"
                log.warning("champion v%s skipped: %s", champion.version, skipped, exc_info=True)
                champion = None
                forecasts["champion"] = []
        first = inputs.targets[0] if first is None else min(first, inputs.targets[0])
        last = inputs.targets[-1] if last is None else max(last, inputs.targets[-1])
    assert first is not None and last is not None
    return _Walk(forecasts, first, last, skipped)


def _champion_ref(champion: Champion) -> ModelRef:
    if champion.cls is None:
        raise ValueError(f"champion v{champion.version} has neither a class nor a reference")
    return ModelRef(champion.cls.name, champion.cls.version, champion.params, cls=champion.cls)


def _candidate_ref(cls: type[Forecaster] | None, spec: ForecastSpec) -> ModelRef:
    assert cls is not None  # run_backtest checked it
    return ModelRef(cls.name, cls.version, spec.model.params, cls=cls)


def _failure_text(exc: Exception) -> str:
    """Why a champion was dropped: a failed run already says ``Type: message``."""
    text = str(exc) if isinstance(exc, RunFailed) else f"{type(exc).__name__}: {exc}"
    return clean_error(text)


def _walk_with_runner(
    spec: ForecastSpec,
    grid: TimeGrid,
    source: FeatureSource,
    as_of: datetime,
    check: Callable[[], None] | None,
    fold_runner: FoldRunner,
    *,
    history: pa.Table,
    origins: tuple[datetime, ...],
    candidate: ModelRef,
    benchmark: type[Forecaster],
    season: Any,
    champion: Champion | None,
    window: int | None,
) -> _Walk:
    """Score through ``fold_runner``: one call for the candidate and one for the champion.

    The benchmark needs no fit and stays inline. Each fold's history is the same slice
    ``build_inputs`` would cut (``history_start <= ds <= origin``).
    """
    folds: list[Fold] = []
    benchmarks: list[pa.Table] = []
    for origin in origins:
        if check is not None:
            check()
        inputs = build_inputs(
            spec,
            grid,
            source,
            origin=origin,
            as_of=as_of,
            window=window,
            require_fresh=False,
            history=history,
        )
        start = None if window is None else history_start(grid, origin, window)
        folds.append(Fold(origin, inputs.targets, inputs.steps_ahead, start))
        benchmarks.append(predict_benchmark(benchmark, spec, inputs, season))
    forecasts: dict[str, list[pa.Table]] = {
        "candidate": fold_runner(candidate, history, tuple(folds), "candidate"),
        "benchmark": benchmarks,
        "champion": [],
    }
    skipped: str | None = None
    if champion is not None:
        ref = champion.ref or _champion_ref(champion)
        try:
            forecasts["champion"] = fold_runner(ref, history, tuple(folds), "champion")
        except PASS_THROUGH:
            raise
        except Exception as exc:
            # An incompatible champion must not block the candidate's backtest.
            skipped = _failure_text(exc)
            log.warning("champion v%s skipped: %s", champion.version, skipped, exc_info=True)
    first = min(f.targets[0] for f in folds)
    last = max(f.targets[-1] for f in folds)
    return _Walk(forecasts, first, last, skipped)


def run_backtest(
    spec: ForecastSpec,
    grid: TimeGrid,
    source: FeatureSource,
    plugin_cls: type[Forecaster] | None,
    as_of: datetime,
    champion: Champion | None = None,
    *,
    candidate: ModelRef | None = None,
    check: Callable[[], None] | None = None,
    history_end: datetime | None = None,
    benchmark_cls: type[Forecaster] | None = None,
    window: int | Literal["spec"] | None = "spec",
    fold_runner: FoldRunner | None = None,
) -> BacktestResult:
    """Walk-forward score ``plugin_cls`` (and the champion) against a seasonal-naive benchmark.

    Features are read once (history known at ``as_of`` up to ``history_end``, default
    ``as_of``); each origin's window and the actuals are slices of that table. The champion is
    refitted with its saved params at every origin; if it fails it is dropped and the reason
    is reported in ``champion_skipped``.

    Args:
        spec: The forecast spec.
        grid: Its time grid.
        source: Feature source to read history from.
        plugin_cls: The candidate plugin; ``None`` when the candidate is only a ``candidate``
            reference (a plugin that lives in a model image), which needs a ``fold_runner``.
        as_of: Knowledge time of the read.
        champion: Current champion to score alongside, if any.
        check: Called before each origin; an exception it raises aborts the backtest.
        history_end: Newest ``ds`` to read; defaults to ``as_of``.
        benchmark_cls: Benchmark plugin; defaults to the installed seasonal naive.
        window: Periods of history each fit sees; ``None`` is all history and ``"spec"`` (the
            default) the spec's own rule (``training_window``).
        candidate: The candidate's reference for the fold runner (its image and resource
            profile); built from ``plugin_cls`` when omitted.
        fold_runner: Runs a model over all folds at once (the worker's executor); without it
            every fold is fitted and scored here, in this process, one origin at a time.

    Raises:
        ValueError: If there is no history or nothing matured to score against, or the
            candidate is not a class and there is no fold runner.
    """
    if plugin_cls is None and (candidate is None or fold_runner is None):
        raise ValueError("a candidate without a plugin class needs a fold runner")
    benchmark = benchmark_cls or discover_plugins()[BENCHMARK_PLUGIN]
    fit_window = training_window(spec) if window == "spec" else window
    history = _read_history(spec, source, as_of, history_end or as_of)
    last_observed: datetime = pc.max(history["ds"]).as_py()
    origins = backtest_origins(spec, grid, last_observed)

    season = benchmark_season(spec.model.params, grid, origins[0])
    if isinstance(season, int):  # a season longer than the shortest series cannot be fitted
        season = min(season, shortest_series(history, origins[0]))
    if fold_runner is None:
        assert plugin_cls is not None  # checked above
        walk = _walk_origins(
            spec,
            grid,
            source,
            as_of,
            check,
            history=history,
            origins=origins,
            cls=plugin_cls,
            benchmark=benchmark,
            season=season,
            champion=champion,
            window=fit_window,
        )
    else:
        ref = candidate or _candidate_ref(plugin_cls, spec)
        walk = _walk_with_runner(
            spec,
            grid,
            source,
            as_of,
            check,
            fold_runner,
            history=history,
            origins=origins,
            candidate=ref,
            benchmark=benchmark,
            season=season,
            champion=champion,
            window=fit_window,
        )
    actuals = _between(history, walk.first, walk.last)
    scored = {
        label: score_forecasts(pa.concat_tables(tables), actuals)
        for label, tables in walk.forecasts.items()
        if tables
    }
    if scored["candidate"].num_rows == 0:
        raise ValueError("no matured actuals to score the backtest against")
    champion_cells = scored.get("champion")
    return BacktestResult(
        cells=scored["candidate"],
        bench_cells=scored["benchmark"],
        champion_cells=champion_cells,
        metrics=finite_metrics(summarize(scored["candidate"], scored["benchmark"])),
        origins=origins,
        champion_metrics=(
            None if champion_cells is None else finite_metrics(summarize(champion_cells, None))
        ),
        champion_skipped=walk.champion_skipped,
        champion_version=(
            champion.version if champion is not None and walk.champion_skipped is None else None
        ),
    )
