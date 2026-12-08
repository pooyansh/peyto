"""evaluate handler: score matured official forecasts against actuals (MON-3, TIME-5).

A target cell has matured at ``as_of`` when its period satisfies
``period.end + data_lag <= as_of``. Actuals are read from the feature source at ``as_of``.
v0 reads the spec's target dataset (``data.target.feature_view``); the labels feature service
named in ``monitoring.actuals`` is not consulted yet. Every query runs as ``monitor_role``
(see ``db/migrations/080_monitoring.sql``).
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any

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
from peyto.worker.backtest_core import BENCHMARK_PLUGIN, benchmark_season
from peyto.worker.context import WorkerContext
from peyto.worker.inputs import build_inputs
from peyto.worker.specs import build_plugin, load_job_spec

__all__ = ["handle_evaluate"]

log = logging.getLogger(__name__)

_FORECAST_SQL = """
SELECT f.series_id, f.origin, f.ds, f.h, f.model_version, f.yhat
  FROM forecast.forecasts f
  JOIN forecast.published p
    ON p.spec = f.spec AND p.origin = f.origin AND p.job_id = f.job_id AND p.attempt = f.attempt
 WHERE f.spec = %s AND (%s::timestamptz IS NULL OR f.origin <= %s) AND f.yhat IS NOT NULL
"""
_SCORED_SQL = """
SELECT DISTINCT ON (series_id, origin, model_version, ds) series_id, origin, model_version, ds, y
  FROM monitoring.accuracy
 WHERE spec = %s AND as_of <= %s
 ORDER BY series_id, origin, model_version, ds, as_of DESC
"""
_FIELDS: list[tuple[str, pa.DataType]] = [
    ("series_id", pa.string()),
    ("origin", TS_UTC),
    ("ds", TS_UTC),
    ("h", pa.int32()),
    ("mean", pa.float64()),
]
_FORECAST_SCHEMA = pa.schema(_FIELDS)
_Cell = tuple[str, datetime, int, datetime]  # series_id, origin, model_version, ds


def _published_cells(
    conn: psycopg.Connection[Any], spec: str, origin: datetime | None
) -> list[tuple[Any, ...]]:
    return conn.execute(_FORECAST_SQL, (spec, origin, origin)).fetchall()


def _matured(
    rows: list[tuple[Any, ...]], grid: TimeGrid, as_of: datetime, data_lag: timedelta
) -> list[tuple[Any, ...]]:
    """Rows whose target period ended at least ``data_lag`` before ``as_of``."""
    if not rows:
        return []
    first: datetime = min(r[2] for r in rows)
    last: datetime = max(r[2] for r in rows)
    end_of = {p.start: p.end for p in grid.periods(first, last + timedelta(microseconds=1))}
    return [r for r in rows if r[2] in end_of and end_of[r[2]] + data_lag <= as_of]


def _forecast_table(rows: list[tuple[Any, ...]]) -> pa.Table:
    columns = {name: [r[i] for r in rows] for i, name in enumerate(_FORECAST_SCHEMA.names)}
    columns["mean"] = [r[5] for r in rows]
    return pa.table(columns, schema=_FORECAST_SCHEMA)


def _benchmark_table(
    ctx: WorkerContext,
    spec: ForecastSpec,
    grid: TimeGrid,
    history: pa.Table,
    origins: list[datetime],
    as_of: datetime,
) -> pa.Table:
    """Seasonal-naive forecasts at the same origins, with the backtest benchmark-season rule."""
    benchmark = discover_plugins()[BENCHMARK_PLUGIN]
    season = benchmark_season(spec.model.params, grid, origins[0])
    tables: list[pa.Table] = []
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
        model = build_plugin(benchmark, {"season_length": _fit_season(season, inputs.history)})
        tables.append(model.predict(inputs, quantiles=spec.model.quantiles).table)
    return pa.concat_tables(tables)


def _fit_season(season: Any, history: pa.Table) -> Any:
    """A season longer than the shortest series' history cannot be fitted: cap it."""
    if not isinstance(season, int) or history.num_rows == 0:
        return season
    counts = history.group_by("series_id").aggregate([("ds", "count")])["ds_count"]
    return max(1, min(season, int(pc.min(counts).as_py() or 1)))


def _skill_by_origin(
    scored: pa.Table, bench_scored: pa.Table | None, origins: list[datetime]
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for origin in origins:
        key = to_utc(origin).isoformat()
        out[key] = None
        if bench_scored is None:
            continue
        mask = pc.equal(scored["origin"], pa.scalar(origin, TS_UTC))
        bench_mask = pc.equal(bench_scored["origin"], pa.scalar(origin, TS_UTC))
        value = summarize(scored.filter(mask), bench_scored.filter(bench_mask))["skill_vs_snaive"]
        out[key] = None if math.isnan(value) else value
    return out


def _origin_skills(
    rows: list[tuple[Any, ...]],
    matured: list[tuple[Any, ...]],
    skills: Mapping[str, float | None],
    spec: str,
    lease: Lease,
) -> list[OriginSkill]:
    """One row per origin with matured cells: its skill and how much of it has matured."""
    total = Counter(r[1] for r in rows)
    done = Counter(r[1] for r in matured)
    version = {r[1]: r[4] for r in matured}
    return [
        OriginSkill(
            spec=spec,
            origin=origin,
            model_version=version[origin],
            as_of=lease.as_of,
            skill=skills.get(to_utc(origin).isoformat()),
            matured_cells=done[origin],
            total_cells=total[origin],
            fully_matured=done[origin] == total[origin],
            job_id=str(lease.job.id),
        )
        for origin in sorted(done)
    ]


def _accuracy_rows(
    scored: pa.Table,
    versions: Mapping[datetime, int],
    already: Mapping[_Cell, float],
    spec_name: str,
    lease: Lease,
) -> pa.Table:
    """Accuracy rows for cells not yet scored with the same actual (earlier as_of included)."""
    records: dict[str, list[Any]] = {c: [] for c in ACCURACY_COLUMNS}
    for r in scored.to_pylist():
        version = versions[r["origin"]]
        if already.get((r["series_id"], r["origin"], version, r["ds"])) == r["y"]:
            continue
        values = {
            "spec": spec_name,
            "origin": r["origin"],
            "model_version": version,
            "series_id": r["series_id"],
            "ds": r["ds"],
            "h": r["h"],
            "y": r["y"],
            "yhat": r["mean"],
            "abs_err": r["abs_err"],
            "as_of": lease.as_of,
            "job_id": str(lease.job.id),
        }
        for column, value in values.items():
            records[column].append(value)
    return pa.table(records)


def _already_scored(
    conn: psycopg.Connection[Any], spec: str, as_of: datetime
) -> dict[_Cell, float]:
    return {(sid, o, v, ds): y for sid, o, v, ds, y in conn.execute(_SCORED_SQL, (spec, as_of))}


def _finish(
    conn: psycopg.Connection[Any],
    lease: Lease,
    scored_cells: int,
    origins: list[datetime],
    skills: dict[str, float | None],
) -> None:
    client = QueueClient(conn)
    client.record_manifest(
        lease,
        {
            "scored_cells": scored_cells,
            "as_of": lease.as_of.isoformat(),
            "origins": [to_utc(o).isoformat() for o in origins],
            "skill_vs_snaive_by_origin": skills,
        },
        strict=True,
    )
    client.finish(lease, "SUCCEEDED", strict=True)


def handle_evaluate(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Score the matured cells of the spec's official forecasts at the job's ``as_of``.

    Considers official origins up to the job's origin (all when it has none). Cells already
    scored with the same actual are not written again; a corrected actual at a later as_of
    becomes a new row. Nothing matured finishes SUCCEEDED with ``scored_cells`` 0.
    """
    if ctx.sink is None:
        QueueClient(conn).finish(lease, "FAILED", "no metrics sink configured", strict=True)
        return
    job = lease.job
    spec, grid, _ = load_job_spec(conn, job)
    name = spec.metadata.name
    data_lag = spec.time.data_lag
    rows = _published_cells(conn, name, job.origin)
    matured = _matured(rows, grid, lease.as_of, data_lag)
    if not matured:
        _finish(conn, lease, 0, [], {})
        return
    keeper.check()
    origins: list[datetime] = sorted({r[1] for r in matured})
    last_ds: datetime = max(r[2] for r in matured)
    history = ctx.features.history(
        spec.data.target.feature_view, start=None, end=last_ds, as_of=lease.as_of
    )
    forecast = _forecast_table(matured)
    scored = score_forecasts(forecast, history)
    bench_scored = None
    if scored.num_rows:
        try:
            bench = _benchmark_table(ctx, spec, grid, history, origins, lease.as_of)
            bench_scored = score_forecasts(bench, history)
        except ValueError:
            log.warning("seasonal-naive benchmark failed: job=%s", job.id, exc_info=True)
    versions = {r[1]: r[4] for r in matured}
    out = _accuracy_rows(scored, versions, _already_scored(conn, name, lease.as_of), name, lease)
    keeper.check()
    written = ctx.sink.write_accuracy(out) if out.num_rows else 0
    present = set(scored["origin"].to_pylist())
    scored_origins = [o for o in origins if o in present]
    skills = _skill_by_origin(scored, bench_scored, scored_origins)
    ctx.sink.write_origin_skills(_origin_skills(rows, matured, skills, name, lease))
    _finish(conn, lease, written, scored_origins, skills)
