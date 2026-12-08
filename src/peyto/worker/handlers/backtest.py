"""backtest handler: walk-forward scoring of the spec's model against a benchmark."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import psycopg
import pyarrow as pa
import pyarrow.compute as pc
from psycopg.types.json import Jsonb

from peyto.contracts import TS_UTC, Forecaster, ForecastInputs
from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.metrics import score_forecasts, summarize
from peyto.plugins.discovery import discover_plugins
from peyto.registry import ALIAS_CHAMPION, PluginNotInstalled, VersionNotFound
from peyto.specs.model import ForecastSpec
from peyto.specs.store import config_hash
from peyto.timegrid import TimeGrid, to_utc
from peyto.worker.context import WorkerContext
from peyto.worker.handlers._util import finite_metrics
from peyto.worker.inputs import backtest_origins, build_inputs, training_window
from peyto.worker.specs import build_plugin, fit_model, load_job_spec, plugin_class

__all__ = ["benchmark_season", "handle_backtest"]

log = logging.getLogger(__name__)

BENCHMARK_PLUGIN = "seasonal_naive"
WEEK = timedelta(days=7)

_CELL_COPY = (
    "COPY forecast.backtest_cells"
    " (job_id, attempt, scored, origin, series_id, ds, h, y, yhat, abs_err) FROM STDIN"
)
_BACKTEST_SQL = (
    "INSERT INTO forecast.backtests (job_id, attempt, spec, spec_version, config_hash, plugin,"
    " plugin_version, origins, metrics, champion_version, champion_metrics)"
    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
)


@dataclass(frozen=True)
class _Champion:
    """The champion's registered version, plugin class and the params it was saved with."""

    version: int
    cls: type[Forecaster]
    params: Mapping[str, Any]


@dataclass
class _Walk:
    """Forecasts per scored label, the target span, and why the champion was dropped (if so)."""

    forecasts: dict[str, list[pa.Table]]
    first: datetime
    last: datetime
    champion_skipped: str | None = field(default=None)


def _predict_candidate(
    cls: type[Forecaster], spec: ForecastSpec, inputs: ForecastInputs
) -> pa.Table:
    return fit_model(cls, spec, inputs).predict(inputs, quantiles=spec.model.quantiles).table


def benchmark_season(params: Mapping[str, Any], grid: TimeGrid, first_origin: datetime) -> Any:
    """Season of the seasonal-naive benchmark.

    The model's ``season_length`` param when it has one; otherwise weekly seasonality, i.e. the
    number of grid periods that start in the 7 days before ``first_origin`` (5 for a daily
    weekday calendar, 1008 for a 10-minute grid), at least 1.
    """
    if "season_length" in params:
        return params["season_length"]
    return max(1, len(grid.periods(to_utc(first_origin) - WEEK, to_utc(first_origin))))


def _shortest_series(history: pa.Table, origin: datetime) -> int:
    """Rows of the shortest series up to ``origin`` (a season cannot exceed it)."""
    known = history.filter(pc.less_equal(history["ds"], pa.scalar(origin, TS_UTC)))
    counts = known.group_by("series_id").aggregate([("ds", "count")])["ds_count"]
    return int(pc.min(counts).as_py() or 1)


def _predict_benchmark(
    benchmark: type[Forecaster], spec: ForecastSpec, inputs: ForecastInputs, season: Any
) -> pa.Table:
    model = build_plugin(benchmark, {"season_length": season})
    return model.predict(inputs, quantiles=spec.model.quantiles).table


def _predict_champion(champion: _Champion, spec: ForecastSpec, inputs: ForecastInputs) -> pa.Table:
    """Refit the champion's plugin with its saved params on this origin's inputs, then predict."""
    model = fit_model(champion.cls, spec, inputs, params=champion.params)
    return model.predict(inputs, quantiles=spec.model.quantiles).table


def _read_history(ctx: WorkerContext, spec: ForecastSpec, lease: Lease) -> pa.Table:
    """The job's one feature read: all history known at ``as_of`` up to the job's origin."""
    history = ctx.features.history(
        spec.data.target.feature_view,
        start=None,
        end=lease.job.origin or lease.as_of,
        as_of=lease.as_of,
    )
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


def _cell_rows(lease: Lease, scored: str, cells: pa.Table) -> Iterator[tuple[Any, ...]]:
    columns = [cells[c].to_pylist() for c in ("series_id", "origin", "ds", "h", "y", "mean")]
    errors = cells["abs_err"].to_pylist()
    for sid, origin, ds, h, y, mean, err in zip(*columns, errors, strict=True):
        yield (lease.job.id, lease.attempt, scored, origin, sid, ds, h, y, mean, err)


def _store(
    conn: psycopg.Connection[Any],
    lease: Lease,
    *,
    spec: ForecastSpec,
    spec_version: int,
    cls: type[Forecaster],
    origins: tuple[datetime, ...],
    scored: dict[str, pa.Table],
    metrics: dict[str, float],
    champion_version: int | None,
    champion_metrics: dict[str, float] | None,
    manifest: Mapping[str, Any],
) -> None:
    """Write the cells and summary and the run manifest in one transaction.

    The fenced manifest write goes first: a lost lease raises ``LeaseLost`` and rolls the whole
    transaction back, so a worker that no longer holds the job stores nothing.
    """
    with conn.transaction(), conn.cursor() as cur:
        QueueClient(conn).record_manifest(lease, manifest, strict=True)
        for label, cells in scored.items():
            with cur.copy(_CELL_COPY) as copy:
                for row in _cell_rows(lease, label, cells):
                    copy.write_row(row)
        cur.execute(
            _BACKTEST_SQL,
            (
                lease.job.id,
                lease.attempt,
                spec.metadata.name,
                spec_version,
                config_hash(spec),
                cls.name,
                cls.version,
                list(origins),
                Jsonb(metrics),
                champion_version,
                None if champion_metrics is None else Jsonb(champion_metrics),
            ),
        )


def _run_origins(
    ctx: WorkerContext,
    spec: ForecastSpec,
    grid: TimeGrid,
    lease: Lease,
    keeper: LeaseKeeper,
    *,
    history: pa.Table,
    origins: tuple[datetime, ...],
    cls: type[Forecaster],
    benchmark: type[Forecaster],
    season: Any,
    champion: _Champion | None,
) -> _Walk:
    forecasts: dict[str, list[pa.Table]] = {"candidate": [], "benchmark": [], "champion": []}
    first = last = None
    skipped: str | None = None
    for origin in origins:
        keeper.check()
        inputs = build_inputs(
            spec,
            grid,
            ctx.features,
            origin=origin,
            as_of=lease.as_of,
            window=training_window(spec),
            require_fresh=False,
            history=history,
        )
        forecasts["candidate"].append(_predict_candidate(cls, spec, inputs))
        forecasts["benchmark"].append(_predict_benchmark(benchmark, spec, inputs, season))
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


def _load_champion(
    ctx: WorkerContext, name: str, plugins: Mapping[str, type[Forecaster]]
) -> tuple[_Champion | None, str | None]:
    """The champion to score, or ``None`` with the reason when it cannot be loaded here."""
    version = ctx.registry.resolve(name, ALIAS_CHAMPION)
    if version is None:
        return None, None
    try:
        artifact = ctx.registry.load(name, version, plugins=plugins).artifact
    except (PluginNotInstalled, VersionNotFound) as exc:
        log.warning("champion v%s skipped: %s", version, exc)
        return None, str(exc)
    return _Champion(version, plugins[artifact.plugin], artifact.params), None


def handle_backtest(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Score the model on walk-forward origins, store the cells and summary, finish SUCCEEDED.

    The benchmark is seasonal naive. The current champion (if any) is scored like the
    candidate: at every origin its plugin is refitted with its saved params on that origin's
    inputs, so it is never scored on data it trained on. A champion that cannot be loaded or run
    here is skipped (no champion metrics) and the reason goes to the run manifest. Features are
    read once: the full history known at the job's ``as_of`` (the origins depend on the last
    observation, so the read cannot be bounded sooner); each origin's window and the actuals
    are slices of that one table.
    """
    spec, grid, spec_version = load_job_spec(conn, lease.job)
    plugins = discover_plugins()
    cls = plugin_class(spec, plugins)
    benchmark = plugins[BENCHMARK_PLUGIN]
    name = spec.metadata.name
    history = _read_history(ctx, spec, lease)
    last_observed: datetime = pc.max(history["ds"]).as_py()
    origins = backtest_origins(spec, grid, last_observed)

    season = benchmark_season(spec.model.params, grid, origins[0])
    if isinstance(season, int):  # a season longer than the shortest series cannot be fitted
        season = min(season, _shortest_series(history, origins[0]))
    champion, skipped = _load_champion(ctx, name, plugins)
    walk = _run_origins(
        ctx,
        spec,
        grid,
        lease,
        keeper,
        history=history,
        origins=origins,
        cls=cls,
        benchmark=benchmark,
        season=season,
        champion=champion,
    )

    skipped = walk.champion_skipped or skipped
    champion_version = champion.version if champion and not walk.champion_skipped else None
    actuals = _between(history, walk.first, walk.last)
    scored = {
        label: score_forecasts(pa.concat_tables(tables), actuals)
        for label, tables in walk.forecasts.items()
        if tables
    }
    if scored["candidate"].num_rows == 0:
        raise ValueError("no matured actuals to score the backtest against")
    metrics = finite_metrics(summarize(scored["candidate"], scored["benchmark"]))
    champion_metrics = (
        finite_metrics(summarize(scored["champion"], None)) if "champion" in scored else None
    )
    keeper.check()
    _store(
        conn,
        lease,
        spec=spec,
        spec_version=spec_version,
        cls=cls,
        origins=origins,
        scored=scored,
        metrics=metrics,
        champion_version=champion_version,
        champion_metrics=champion_metrics,
        manifest={
            "backtest": {
                "origins": len(origins),
                "cells": scored["candidate"].num_rows,
                "spec_version": spec_version,
                "config_hash": config_hash(spec),
                "champion_version": champion_version,
            },
            **({"champion_skipped": skipped} if skipped else {}),
        },
    )
    QueueClient(conn).finish(lease, "SUCCEEDED", strict=True)
