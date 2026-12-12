"""predict handler: load the pinned version, forecast, and publish (official) or store."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import psycopg
import pyarrow.compute as pc

from peyto.contracts import Forecaster, ForecastInputs, ForecastOutput
from peyto.features.errors import StaleHistory
from peyto.jobqueue.client import Lease, LeaseLost, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.placement import Placement, resolve_version
from peyto.publish import (
    create_staging,
    discard_staging,
    insert_adhoc,
    insert_staged,
    publish,
)
from peyto.registry import (
    ALIAS_CHAMPION,
    DependencyCheckFailed,
    DependencyMismatch,
    ModelVersion,
    PluginNotInstalled,
    VersionNotFound,
    load_checked,
    runnable,
)
from peyto.specs.model import ForecastSpec
from peyto.timegrid import Period, TimeGrid, deadline_for, period_starting
from peyto.worker import modelops
from peyto.worker.context import WorkerContext
from peyto.worker.inputs import build_inputs
from peyto.worker.output import sanity_check, to_rows
from peyto.worker.specs import load_job_spec

__all__ = ["defer_backoff", "handle_predict"]

log = logging.getLogger(__name__)

MIN_BACKOFF = timedelta(seconds=5)
MAX_BACKOFF = timedelta(seconds=300)
BACKOFF_FRACTION = 10  # backoff = period length / 10, clamped
INSERT_BATCH = 2000  # 12 columns per row stays well below the 65535 bind-parameter limit
OFFICIAL = "official"


def defer_backoff(period_length: timedelta) -> int:
    """Seconds to wait before retrying stale history: a tenth of a period, within 5 s..300 s."""
    return int(max(MIN_BACKOFF, min(MAX_BACKOFF, period_length / BACKOFF_FRACTION)).total_seconds())


def _stale_deadline(spec: ForecastSpec, period: Period) -> datetime:
    rule = next((r for r in spec.time.runs if "predict" in r.steps), None)
    allowed = rule.deadline if rule is not None else None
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


def _store_adhoc(
    conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper, rows: list[dict[str, Any]]
) -> None:
    keeper.check()  # the adhoc insert is not fenced by the lease token
    insert_adhoc(conn, lease.job.purpose, rows)
    QueueClient(conn).finish(lease, "SUCCEEDED", strict=True)


def _forecast(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    spec: ForecastSpec,
    inputs: ForecastInputs,
    version: int,
    plugins: Mapping[str, type[Forecaster]] | None = None,
) -> ForecastOutput | str:
    """The forecast, or the reason this version cannot serve the request.

    The version runs where it was trained: in its recorded model image, else in-process.
    """
    name = spec.metadata.name
    try:
        number = ctx.registry.get_version(name, version)
        installed = ctx.plugins.classes() if plugins is None else plugins
        placement = resolve_version(number, installed)
        if placement.image is not None:
            ref, problems = _image_ref(ctx, spec, number, placement)
        else:
            ref, problems = _local_ref(ctx, spec, number, version, installed)
    except (VersionNotFound, PluginNotInstalled, DependencyMismatch, DependencyCheckFailed) as exc:
        return str(exc)
    if problems:
        return "; ".join(problems)
    output = modelops.predict(ctx, conn, lease, keeper, ref, inputs, quantiles=spec.model.quantiles)
    sanity = sanity_check(output, n_series=_n_series(inputs), horizon=spec.horizon.steps)
    return output if not sanity else "sanity check failed: " + "; ".join(sanity)


def _local_ref(
    ctx: WorkerContext,
    spec: ForecastSpec,
    number: ModelVersion,
    version: int,
    plugins: Mapping[str, type[Forecaster]],
) -> tuple[modelops.ModelRef, list[str]]:
    """The reference of a version that runs in this environment, with why it cannot, if so."""
    name = spec.metadata.name
    loaded = load_checked(ctx.registry, name, version, ctx.deps_policy, plugins=plugins)
    problems = runnable(
        number,
        loaded.artifact,
        installed=plugins,
        horizon_requested=spec.horizon.gap + spec.horizon.steps,
    )
    artifact = loaded.artifact
    ref = modelops.version_ref(
        ctx,
        name,
        version,
        plugin=artifact.plugin,
        plugin_version=artifact.plugin_version,
        params=artifact.params,
        loaded=loaded.forecaster,
        cls=plugins[artifact.plugin],
    )
    return replace(ref, profile=modelops.profile_of(ctx, spec)), problems


def _image_ref(
    ctx: WorkerContext, spec: ForecastSpec, number: ModelVersion, placement: Placement
) -> tuple[modelops.ModelRef, list[str]]:
    """The reference of a version that runs in its model image, with why it cannot, if so.

    Nothing is loaded here: the plugin lives in the image. A retired image still runs the
    versions trained in it.
    """
    ref = modelops.placed_ref(
        ctx, spec.metadata.name, number.number, placement, profile=modelops.profile_of(ctx, spec)
    )
    assert placement.image is not None
    info = ctx.plugins.image(placement.image, include_retired=True)
    horizon = spec.horizon.gap + spec.horizon.steps
    limit = None if info is None else info.capabilities.max_horizon
    problems = (
        [f"horizon {horizon} exceeds model max_horizon {limit}"]
        if limit is not None and horizon > limit
        else []
    )
    return ref, problems


def _resolve_version(
    ctx: WorkerContext, lease: Lease, spec: ForecastSpec
) -> tuple[int, bool] | str:
    """The version to run and whether it came from ``@champion``, or why there is none.

    An explicit pin always wins. Only an unpinned official predict (what a chain creates)
    falls back to the champion; other purposes must name their version.
    """
    job = lease.job
    if job.model_version is not None:
        return job.model_version, False
    if job.purpose != OFFICIAL:
        return "no model version pinned"
    champion = ctx.registry.resolve(spec.metadata.name, ALIAS_CHAMPION)
    if champion is None:
        return f"no model version pinned and {spec.metadata.name} has no champion"
    return champion, True


def handle_predict(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Forecast one origin with the pinned model version.

    An official predict without a pin (the chain's predict step) resolves ``@champion`` here,
    pins the number on the job (so the publish ledger names it) and records it in the manifest.
    Official runs publish through the fenced staging path (keeper stopped before publish);
    other purposes write ``forecast.adhoc_forecasts``. Stale history is deferred while the
    run's deadline allows, unless the job pins its as_of.
    """
    job = lease.job
    if job.origin is None:
        QueueClient(conn).finish(lease, "FAILED", "predict job has no origin", strict=True)
        return
    spec, grid, _ = load_job_spec(conn, job, ctx.spec_cache)
    resolved = _resolve_version(ctx, lease, spec)
    if isinstance(resolved, str):
        QueueClient(conn).finish(lease, "FAILED", resolved, strict=True)
        return
    version, from_champion = resolved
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
    if from_champion:
        QueueClient(conn).pin_model_version(lease, version, strict=True)
    result = _forecast(ctx, conn, lease, keeper, spec, inputs, version)
    if isinstance(result, str):
        QueueClient(conn).finish(lease, "FAILED", result, strict=True)
        return
    rows = to_rows(
        result,
        spec=spec.metadata.name,
        origin=job.origin,
        job_id=job.id,
        attempt=lease.attempt,
        model_version=version,
    )
    manifest: dict[str, Any] = {"model_version": version, "rows": len(rows)}
    if from_champion:
        manifest["resolved_from"] = ALIAS_CHAMPION
    QueueClient(conn).record_manifest(lease, {"predict": manifest}, strict=True)
    if job.purpose == OFFICIAL:
        _publish_official(conn, lease, keeper, rows)
    else:
        _store_adhoc(conn, lease, keeper, rows)
