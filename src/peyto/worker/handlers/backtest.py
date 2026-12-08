"""backtest handler: walk-forward scoring of the spec's model against a benchmark."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import psycopg
import pyarrow as pa
import pyarrow.compute as pc
from psycopg.types.json import Jsonb

from peyto.contracts import Forecaster
from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.metrics import score_forecasts, summarize
from peyto.plugins.discovery import discover_plugins
from peyto.registry import ALIAS_CHAMPION
from peyto.specs.model import ForecastSpec
from peyto.specs.store import config_hash
from peyto.timegrid import TimeGrid
from peyto.worker.context import WorkerContext
from peyto.worker.handlers._util import finite_metrics
from peyto.worker.inputs import backtest_origins, build_inputs
from peyto.worker.specs import build_plugin, load_job_spec, plugin_class

__all__ = ["handle_backtest"]

log = logging.getLogger(__name__)

BENCHMARK_PLUGIN = "seasonal_naive"
DEFAULT_SEASON = 1
CELL_BATCH = 5000

_CELL_SQL = (
    "INSERT INTO forecast.backtest_cells"
    " (job_id, attempt, scored, origin, series_id, ds, h, y, yhat, abs_err)"
    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
)
_BACKTEST_SQL = (
    "INSERT INTO forecast.backtests (job_id, attempt, spec, spec_version, config_hash, plugin,"
    " plugin_version, origins, metrics, champion_version, champion_metrics)"
    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
)


def _predict_candidate(cls: type[Forecaster], spec: ForecastSpec, inputs: Any) -> pa.Table:
    model = build_plugin(cls, spec.model.params)
    if cls.capabilities.requires_fit:
        model = model.fit(inputs, seed=spec.model.seed)
    return model.predict(inputs, quantiles=spec.model.quantiles).table


def _predict_benchmark(spec: ForecastSpec, inputs: Any) -> pa.Table:
    cls = discover_plugins()[BENCHMARK_PLUGIN]
    season = spec.model.params.get("season_length", DEFAULT_SEASON)
    model = build_plugin(cls, {"season_length": season})
    return model.predict(inputs, quantiles=spec.model.quantiles).table


def _last_observed(ctx: WorkerContext, spec: ForecastSpec, lease: Lease) -> datetime:
    history = ctx.features.history(
        spec.data.target.feature_view,
        start=None,
        end=lease.job.origin or lease.as_of,
        as_of=lease.as_of,
    )
    if history.num_rows == 0:
        raise ValueError("no observations known at the job's as_of")
    last: datetime = pc.max(history["ds"]).as_py()
    return last


def _cell_rows(lease: Lease, scored: str, cells: pa.Table) -> list[tuple[Any, ...]]:
    data = cells.to_pydict()
    return [
        (lease.job.id, lease.attempt, scored, o, sid, ds, h, y, mean, err)
        for sid, o, ds, h, y, mean, err in zip(
            data["series_id"],
            data["origin"],
            data["ds"],
            data["h"],
            data["y"],
            data["mean"],
            data["abs_err"],
            strict=True,
        )
    ]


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
) -> None:
    with conn.transaction(), conn.cursor() as cur:
        for label, cells in scored.items():
            rows = _cell_rows(lease, label, cells)
            for i in range(0, len(rows), CELL_BATCH):
                cur.executemany(_CELL_SQL, rows[i : i + CELL_BATCH])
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
    cls: type[Forecaster],
    lease: Lease,
    keeper: LeaseKeeper,
    origins: tuple[datetime, ...],
    champion: Forecaster | None,
) -> tuple[dict[str, list[pa.Table]], datetime, datetime]:
    window = spec.data.features.history_window if spec.backtest.strategy == "rolling" else None
    forecasts: dict[str, list[pa.Table]] = {"candidate": [], "benchmark": [], "champion": []}
    first = last = None
    for origin in origins:
        keeper.check()
        inputs = build_inputs(
            spec,
            grid,
            ctx.features,
            origin=origin,
            as_of=lease.as_of,
            window=window,
            require_fresh=False,
        )
        forecasts["candidate"].append(_predict_candidate(cls, spec, inputs))
        forecasts["benchmark"].append(_predict_benchmark(spec, inputs))
        if champion is not None:
            table = champion.predict(inputs, quantiles=spec.model.quantiles).table
            forecasts["champion"].append(table)
        first = inputs.targets[0] if first is None else min(first, inputs.targets[0])
        last = inputs.targets[-1] if last is None else max(last, inputs.targets[-1])
    assert first is not None and last is not None
    return forecasts, first, last


def handle_backtest(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Score the model on walk-forward origins, store the cells and summary, finish SUCCEEDED.

    The benchmark is seasonal naive. The current champion (if any) is loaded and scored on
    the same origins without refitting.
    """
    spec, grid, spec_version = load_job_spec(conn, lease.job)
    cls = plugin_class(spec)
    name = spec.metadata.name
    origins = backtest_origins(spec, grid, _last_observed(ctx, spec, lease))

    champion_version = ctx.registry.resolve(name, ALIAS_CHAMPION)
    champion = ctx.registry.load(name, champion_version).forecaster if champion_version else None
    forecasts, first, last = _run_origins(ctx, spec, grid, cls, lease, keeper, origins, champion)

    actuals = ctx.features.history(
        spec.data.target.feature_view, start=first, end=last, as_of=lease.as_of
    )
    scored = {
        label: score_forecasts(pa.concat_tables(tables), actuals)
        for label, tables in forecasts.items()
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
        champion_version=champion_version if champion is not None else None,
        champion_metrics=champion_metrics,
    )
    queue = QueueClient(conn)
    queue.record_manifest(
        lease,
        {
            "backtest": {
                "origins": len(origins),
                "cells": scored["candidate"].num_rows,
                "spec_version": spec_version,
                "config_hash": config_hash(spec),
                "champion_version": champion_version,
            }
        },
        strict=True,
    )
    queue.finish(lease, "SUCCEEDED", strict=True)
