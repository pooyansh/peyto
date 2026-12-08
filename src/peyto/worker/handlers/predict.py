"""predict handler: load the pinned version, forecast, and publish (official) or store."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import psycopg
import pyarrow.compute as pc

from peyto.contracts import ForecastInputs, ForecastOutput
from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper, LeaseLost
from peyto.plugins.discovery import discover_plugins
from peyto.publish import create_staging, discard_staging, insert_staged, publish
from peyto.registry import PluginNotInstalled, VersionNotFound, runnable
from peyto.specs.model import ForecastSpec
from peyto.timegrid import Period, TimeGrid, deadline_for, period_starting
from peyto.worker.context import WorkerContext
from peyto.worker.inputs import StaleHistory, build_inputs
from peyto.worker.output import sanity_check, to_rows
from peyto.worker.specs import load_job_spec

__all__ = ["defer_backoff", "handle_predict"]

log = logging.getLogger(__name__)

MIN_BACKOFF = timedelta(seconds=5)
MAX_BACKOFF = timedelta(seconds=300)
BACKOFF_FRACTION = 10  # backoff = period length / 10, clamped
INSERT_BATCH = 2000  # 12 columns per row stays well below the 65535 bind-parameter limit
OFFICIAL = "official"

_ADHOC_SQL = (
    "INSERT INTO forecast.adhoc_forecasts (spec, origin, job_id, attempt, purpose, model_version,"
    " series_id, ds, h, yhat, q10, q50, q90)"
    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
)


def defer_backoff(period_length: timedelta) -> int:
    """Seconds to wait before retrying stale history: a tenth of a period, within 5 s..300 s."""
    return int(max(MIN_BACKOFF, min(MAX_BACKOFF, period_length / BACKOFF_FRACTION)).total_seconds())


def _stale_deadline(spec: ForecastSpec, period: Period) -> datetime:
    rule = next((r for r in spec.time.runs if "predict" in r.steps), None)
    allowed = rule.deadline if rule is not None and rule.deadline is not None else None
    return deadline_for(period, spec.time.data_lag, allowed or (period.end - period.start))


def _defer_or_fail(
    conn: psycopg.Connection[Any],
    lease: Lease,
    spec: ForecastSpec,
    grid: TimeGrid,
    stale: StaleHistory,
) -> None:
    """Hand the job back with a backoff while the deadline allows; otherwise FAILED."""
    period = period_starting(grid, stale.origin)
    if not lease.job.pin_as_of and period is not None:
        deferred = QueueClient(conn).defer(
            lease,
            delay_seconds=defer_backoff(period.end - period.start),
            reason="stale history",
            deadline=_stale_deadline(spec, period),
        )
        if deferred:
            return
    QueueClient(conn).finish(
        lease, "FAILED", f"stale history: {', '.join(stale.stale)}", strict=True
    )


def _n_series(inputs: ForecastInputs) -> int:
    return len(pc.unique(inputs.history["series_id"]))


def _adhoc_rows(rows: Sequence[dict[str, Any]], purpose: str) -> list[tuple[Any, ...]]:
    return [
        (
            r["spec"],
            r["origin"],
            r["job_id"],
            r["attempt"],
            purpose,
            r["model_version"],
            r["series_id"],
            r["ds"],
            r["h"],
            r["yhat"],
            r["q10"],
            r["q50"],
            r["q90"],
        )
        for r in rows
    ]


def _discard_quietly(conn: psycopg.Connection[Any], lease: Lease) -> None:
    """Best-effort cleanup of this attempt's staging table; never masks the original error."""
    try:
        discard_staging(conn, lease)
    except psycopg.Error:
        log.exception("discard_staging failed: job=%s", lease.job.id)


def _publish_official(
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    rows: list[dict[str, Any]],
) -> None:
    """Stage, then publish. Staging is dropped on any failure before publish starts.

    Once ``publish`` has been called its outcome is unknown until it returns, so a failure
    there never discards: the table may already be spent or belong to a live publish.
    """
    table = create_staging(conn, lease)
    if table is None:
        raise LeaseLost(f"staging refused: job={lease.job.id} attempt={lease.attempt}")
    publish_started = False
    try:
        for i in range(0, len(rows), INSERT_BATCH):
            keeper.check()
            insert_staged(conn, table, rows[i : i + INSERT_BATCH])
        keeper.check()
        keeper.stop()  # heartbeats must have ceased before publish
        publish_started = True
        result = publish(conn, lease, strict=True)
    finally:
        if not publish_started:
            _discard_quietly(conn, lease)
    if result != "published":
        # already_published / spec_not_registered: publish returned and finished the job FAILED.
        log.warning("publish refused (%s): job=%s", result, lease.job.id)
        _discard_quietly(conn, lease)


def _store_adhoc(conn: psycopg.Connection[Any], lease: Lease, rows: list[dict[str, Any]]) -> None:
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(_ADHOC_SQL, _adhoc_rows(rows, lease.job.purpose))
    QueueClient(conn).finish(lease, "SUCCEEDED", strict=True)


def _forecast(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    spec: ForecastSpec,
    inputs: ForecastInputs,
    version: int,
) -> ForecastOutput | str:
    """The forecast, or the reason this version cannot serve the request."""
    name = spec.metadata.name
    try:
        loaded = ctx.registry.load(name, version)
    except (VersionNotFound, PluginNotInstalled) as exc:
        return str(exc)
    problems = runnable(
        ctx.registry.get_version(name, version),
        loaded.artifact,
        installed=discover_plugins(),
        horizon_requested=spec.horizon.gap + spec.horizon.steps,
    )
    if problems:
        return "; ".join(problems)
    output = loaded.forecaster.predict(inputs, quantiles=spec.model.quantiles)
    sanity = sanity_check(output, n_series=_n_series(inputs), horizon=spec.horizon.steps)
    return output if not sanity else "sanity check failed: " + "; ".join(sanity)


def handle_predict(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Forecast one origin with the pinned model version.

    Official runs publish through the fenced staging path (keeper stopped before publish);
    other purposes write ``forecast.adhoc_forecasts``. Stale history is deferred while the
    run's deadline allows, unless the job pins its as_of.
    """
    job = lease.job
    if job.model_version is None:
        QueueClient(conn).finish(lease, "FAILED", "no model version pinned", strict=True)
        return
    if job.origin is None:
        QueueClient(conn).finish(lease, "FAILED", "predict job has no origin", strict=True)
        return
    spec, grid, _ = load_job_spec(conn, job)
    try:
        inputs = build_inputs(
            spec,
            grid,
            ctx.features,
            origin=job.origin,
            as_of=lease.as_of,
            window=spec.data.features.history_window,
            require_fresh=True,
        )
    except StaleHistory as stale:
        _defer_or_fail(conn, lease, spec, grid, stale)
        return
    keeper.check()
    result = _forecast(ctx, conn, lease, spec, inputs, job.model_version)
    if isinstance(result, str):
        QueueClient(conn).finish(lease, "FAILED", result, strict=True)
        return
    rows = to_rows(
        result,
        spec=spec.metadata.name,
        origin=job.origin,
        job_id=job.id,
        attempt=lease.attempt,
        model_version=job.model_version,
    )
    QueueClient(conn).record_manifest(
        lease, {"predict": {"model_version": job.model_version, "rows": len(rows)}}, strict=True
    )
    if job.purpose == OFFICIAL:
        _publish_official(conn, lease, keeper, rows)
    else:
        _store_adhoc(conn, lease, rows)
