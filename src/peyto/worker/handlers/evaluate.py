"""evaluate handler: score matured official forecasts against actuals (MON-3, TIME-5).

A target cell has matured at ``as_of`` when its period satisfies
``period.end + data_lag <= as_of``. Actuals are read from the feature source at ``as_of``.
v0 reads the spec's target dataset (``data.target.feature_view``); the labels feature service
named in ``monitoring.actuals`` is not consulted yet. Every query runs as ``monitor_role``
(see ``db/migrations/080_monitoring.sql``).

Work is bounded by what is left to do: only origins that are not yet *fully* scored (no
``monitoring.origin_skill`` row with ``fully_matured`` for their model version) are loaded and
scored, actuals are read from the season window before the first such origin, and the
seasonal-naive benchmark runs for those origins only. Rows are built column-wise with Arrow.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any, cast

import psycopg
import pyarrow as pa
import pyarrow.compute as pc

from peyto.contracts import TS_UTC
from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.metrics import score_forecasts, summarize
from peyto.monitor import ACCURACY_COLUMNS, OriginSkill
from peyto.plugins.discovery import discover_plugins
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, to_utc
from peyto.worker.backtest_core import (
    BENCHMARK_PLUGIN,
    benchmark_season,
    predict_benchmark,
    shortest_series,
)
from peyto.worker.context import WorkerContext
from peyto.worker.inputs import build_inputs, history_start
from peyto.worker.specs import load_job_spec

__all__ = ["handle_evaluate"]

log = logging.getLogger(__name__)

# Published origins (up to the job's origin) whose model version has no fully matured skill row.
_UNFINISHED_SQL = """
SELECT p.origin, p.model_version FROM forecast.published p
 WHERE p.spec = %s AND (%s::timestamptz IS NULL OR p.origin <= %s)
   AND NOT EXISTS (SELECT 1 FROM monitoring.origin_skill s
                    WHERE s.spec = p.spec AND s.origin = p.origin
                      AND s.model_version = p.model_version AND s.fully_matured)
 ORDER BY p.origin
"""
_FORECAST_SQL = """
SELECT f.series_id, f.origin, f.ds, f.h, f.yhat
  FROM forecast.forecasts f
  JOIN forecast.published p
    ON p.spec = f.spec AND p.origin = f.origin AND p.job_id = f.job_id AND p.attempt = f.attempt
 WHERE f.spec = %s AND f.origin = ANY(%s) AND f.yhat IS NOT NULL
"""
_SCORED_SQL = """
SELECT DISTINCT ON (series_id, origin, model_version, ds) series_id, origin, model_version, ds, y
  FROM monitoring.accuracy
 WHERE spec = %s AND origin = ANY(%s) AND as_of <= %s
 ORDER BY series_id, origin, model_version, ds, as_of DESC
"""
_FORECAST_FIELDS: list[tuple[str, pa.DataType]] = [
    ("series_id", pa.string()),
    ("origin", TS_UTC),
    ("ds", TS_UTC),
    ("h", pa.int32()),
    ("mean", pa.float64()),
]
_PREVIOUS_FIELDS: list[tuple[str, pa.DataType]] = [
    ("series_id", pa.string()),
    ("origin", TS_UTC),
    ("model_version", pa.int64()),
    ("ds", TS_UTC),
    ("y_prev", pa.float64()),
]
_FORECAST_SCHEMA = pa.schema(_FORECAST_FIELDS)
_PREVIOUS_SCHEMA = pa.schema(_PREVIOUS_FIELDS)
_EPSILON = timedelta(microseconds=1)


def _columns(rows: Sequence[Sequence[Any]], schema: pa.Schema) -> pa.Table:
    """A table from fetched rows, built column by column."""
    if not rows:
        return schema.empty_table()
    columns = list(zip(*rows, strict=True))
    return pa.table(
        [pa.array(col, type=field.type) for col, field in zip(columns, schema, strict=True)],
        schema=schema,
    )


def _matured_mask(
    forecast: pa.Table, grid: TimeGrid, as_of: datetime, data_lag: timedelta
) -> pa.ChunkedArray[Any]:
    """Whether each cell's target period ended at least ``data_lag`` before ``as_of``.

    Maturity depends on the target period only, so it is decided once per distinct ``ds``.
    """
    distinct = sorted(cast("list[datetime]", pc.unique(forecast["ds"]).to_pylist()))
    end_of = {p.start: p.end for p in grid.periods(distinct[0], distinct[-1] + _EPSILON)}
    matured = [d for d in distinct if d in end_of and end_of[d] + data_lag <= as_of]
    return cast(
        "pa.ChunkedArray[Any]",
        pc.is_in(forecast["ds"], value_set=pa.array(matured, TS_UTC)),
    )


def _per_origin(table: pa.Table) -> Counter[datetime]:
    grouped = table.group_by("origin").aggregate([("ds", "count")])
    origins = cast("list[datetime]", grouped["origin"].to_pylist())
    counts = cast("list[int]", grouped["ds_count"].to_pylist())
    return Counter(dict(zip(origins, counts, strict=True)))


def _benchmark_table(
    spec: ForecastSpec,
    grid: TimeGrid,
    ctx: WorkerContext,
    history: pa.Table,
    origins: Sequence[datetime],
    as_of: datetime,
) -> pa.Table:
    """Seasonal-naive forecasts at ``origins``, with the backtest's benchmark-season rule."""
    benchmark = discover_plugins()[BENCHMARK_PLUGIN]
    season = benchmark_season(spec.model.params, grid, origins[0])
    if isinstance(season, int):  # a season longer than the shortest series cannot be fitted
        season = min(season, shortest_series(history, origins[0]))
    tables = []
    for origin in origins:
        inputs = build_inputs(
            spec,
            grid,
            ctx.features,
            origin=origin,
            as_of=as_of,
            window=None,
            require_fresh=False,
            history=history,
        )
        tables.append(predict_benchmark(benchmark, spec, inputs, season))
    return pa.concat_tables(tables)


def _read_actuals(
    ctx: WorkerContext,
    spec: ForecastSpec,
    grid: TimeGrid,
    origins: Sequence[datetime],
    last_ds: datetime,
    as_of: datetime,
) -> pa.Table:
    """Observations from the benchmark's season window before the first origin to ``last_ds``."""
    season = benchmark_season(spec.model.params, grid, origins[0])
    try:
        start = history_start(grid, origins[0], season if isinstance(season, int) else 1)
    except ValueError:  # the grid has fewer periods before the origin: read from the start
        return ctx.features.history(
            spec.data.target.feature_view, start=None, end=last_ds, as_of=as_of
        )
    periods = [p.start for p in grid.periods(start, last_ds + _EPSILON)]
    return ctx.features.history(
        spec.data.target.feature_view, start=start, end=last_ds, as_of=as_of, periods=periods
    )


def _skill_by_origin(
    scored: pa.Table, bench_scored: pa.Table | None, origins: Sequence[datetime]
) -> dict[datetime, float | None]:
    out: dict[datetime, float | None] = {}
    for origin in origins:
        out[origin] = None
        if bench_scored is None:
            continue
        value = summarize(
            scored.filter(pc.equal(scored["origin"], pa.scalar(origin, TS_UTC))),
            bench_scored.filter(pc.equal(bench_scored["origin"], pa.scalar(origin, TS_UTC))),
        )["skill_vs_snaive"]
        out[origin] = None if math.isnan(value) else value
    return out


def _accuracy_rows(
    scored: pa.Table,
    versions: Mapping[datetime, int],
    previous: pa.Table,
    spec_name: str,
    lease: Lease,
) -> pa.Table:
    """Accuracy rows for scored cells not yet written with the same actual (any earlier as_of)."""
    origins = list(versions)
    position = pc.index_in(scored["origin"], value_set=pa.array(origins, TS_UTC))
    version = pc.take(pa.array([versions[o] for o in origins], pa.int64()), position)
    cells = scored.append_column("model_version", version)
    cells = cells.join(
        previous, keys=["series_id", "origin", "model_version", "ds"], join_type="left outer"
    )
    changed = pc.or_kleene(pc.is_null(cells["y_prev"]), pc.not_equal(cells["y"], cells["y_prev"]))
    cells = cells.filter(changed)
    n = cells.num_rows
    return pa.table(
        {
            "spec": pa.repeat(spec_name, n),
            "origin": cells["origin"],
            "model_version": cells["model_version"],
            "series_id": cells["series_id"],
            "ds": cells["ds"],
            "h": cells["h"],
            "y": cells["y"],
            "yhat": cells["mean"],
            "abs_err": cells["abs_err"],
            "as_of": pa.repeat(pa.scalar(lease.as_of, TS_UTC), n),
            "job_id": pa.repeat(str(lease.job.id), n),
        }
    ).select(list(ACCURACY_COLUMNS))


def _origin_skills(
    spec: str,
    lease: Lease,
    versions: Mapping[datetime, int],
    matured: Mapping[datetime, int],
    total: Mapping[datetime, int],
    skills: Mapping[datetime, float | None],
) -> list[OriginSkill]:
    """One row per origin with matured cells: its skill and how much of it has matured."""
    return [
        OriginSkill(
            spec=spec,
            origin=origin,
            model_version=versions[origin],
            as_of=lease.as_of,
            skill=skills.get(origin),
            matured_cells=matured[origin],
            total_cells=total[origin],
            fully_matured=matured[origin] == total[origin],
            job_id=str(lease.job.id),
        )
        for origin in sorted(matured)
    ]


def _finish(
    conn: psycopg.Connection[Any],
    lease: Lease,
    scored_cells: int,
    skills: Mapping[datetime, float | None],
) -> None:
    client = QueueClient(conn)
    client.record_manifest(
        lease,
        {
            "scored_cells": scored_cells,
            "as_of": lease.as_of.isoformat(),
            "origins": [to_utc(o).isoformat() for o in skills],
            "skill_vs_snaive_by_origin": {to_utc(o).isoformat(): v for o, v in skills.items()},
        },
        strict=True,
    )
    client.finish(lease, "SUCCEEDED", strict=True)


def handle_evaluate(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Score the matured cells of the spec's official forecasts at the job's ``as_of``.

    Considers official origins up to the job's origin (all when it has none) that are not yet
    fully scored. Cells already scored with the same actual are not written again; a corrected
    actual at a later as_of becomes a new row (until the origin is fully matured, after which
    it is no longer revisited). Every origin with matured cells also gets a
    ``monitoring.origin_skill`` row. Nothing matured finishes SUCCEEDED with ``scored_cells`` 0.
    """
    if ctx.sink is None:
        QueueClient(conn).finish(lease, "FAILED", "no metrics sink configured", strict=True)
        return
    job = lease.job
    spec, grid, _ = load_job_spec(conn, job, ctx.spec_cache)
    name, data_lag = spec.metadata.name, spec.time.data_lag
    candidates = dict(conn.execute(_UNFINISHED_SQL, (name, job.origin, job.origin)).fetchall())
    if not candidates:
        _finish(conn, lease, 0, {})
        return
    forecast = _columns(
        conn.execute(_FORECAST_SQL, (name, list(candidates))).fetchall(), _FORECAST_SCHEMA
    )
    if forecast.num_rows == 0:
        _finish(conn, lease, 0, {})
        return
    matured = forecast.filter(_matured_mask(forecast, grid, lease.as_of, data_lag))
    done = _per_origin(matured)
    if not done:
        _finish(conn, lease, 0, {})
        return
    keeper.check()
    origins = sorted(done)
    history = _read_actuals(ctx, spec, grid, origins, pc.max(matured["ds"]).as_py(), lease.as_of)
    scored = score_forecasts(matured, history)
    bench_scored = None
    if scored.num_rows:
        try:
            bench = _benchmark_table(spec, grid, ctx, history, origins, lease.as_of)
            bench_scored = score_forecasts(bench, history)
        except ValueError:
            log.warning("seasonal-naive benchmark failed: job=%s", job.id, exc_info=True)
    previous = _columns(
        conn.execute(_SCORED_SQL, (name, origins, lease.as_of)).fetchall(), _PREVIOUS_SCHEMA
    )
    out = _accuracy_rows(scored, {o: candidates[o] for o in origins}, previous, name, lease)
    keeper.check()
    written = ctx.sink.write_accuracy(out) if out.num_rows else 0
    scored_origins = [o for o in origins if o in set(scored["origin"].to_pylist())]
    skills = _skill_by_origin(scored, bench_scored, scored_origins)
    keeper.check()
    ctx.sink.write_origin_skills(
        _origin_skills(name, lease, candidates, done, _per_origin(forecast), skills)
    )
    _finish(conn, lease, written, skills)
