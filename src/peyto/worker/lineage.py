"""Lineage of one claimed attempt: START on claim, a terminal event when the job ends.

The generic worker loop drives this, so no handler knows about lineage. ``emit_start`` and
``emit_end`` never raise: a lineage problem is logged and the job carries on.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg

from peyto.jobqueue.client import Job, Lease
from peyto.lineage import DatasetRef, EventType, FailureHook, ForecastManifest, RunEvent
from peyto.lineage.datasets import Namespaces, job_datasets, model_dataset
from peyto.monitor.sink import DataCheck, MetricsSink
from peyto.worker.context import WorkerContext
from peyto.worker.specs import load_cached_spec

__all__ = ["emit_end", "emit_start", "end_event", "sink_failure_hook", "start_event"]

log = logging.getLogger(__name__)

CHECK_NAME = "lineage_emit_failed"
DEFAULT_FAILURE_INTERVAL = timedelta(minutes=1)
_OUTCOME_EVENT = {"SUCCEEDED": EventType.COMPLETE, "FAILED": EventType.FAIL}
_RUN_ID_SQL = "SELECT id FROM core.runs WHERE job_id = %s AND attempt = %s"
_RUN_SQL = (
    "SELECT r.outcome, r.manifest, j.error, j.model_version, j.purpose FROM core.runs r"
    " JOIN core.jobs j ON j.id = r.job_id WHERE r.job_id = %s AND r.attempt = %s"
)


def sink_failure_hook(
    sink: MetricsSink,
    interval: timedelta = DEFAULT_FAILURE_INTERVAL,
    clock: Callable[[], float] = time.monotonic,
) -> FailureHook:
    """Count failed deliveries and write them to ``sink`` as ``lineage_emit_failed`` data checks.

    One data check per ``interval``, not one per event: its value is the number of failures
    since the previous write and its details describe the latest one. The first failure is
    written at once; failures after it are written with the next failure once ``interval`` has
    passed.
    """
    pending = 0
    last_write: float | None = None

    def record(event: RunEvent, exc: Exception) -> None:
        nonlocal pending, last_write
        pending += 1
        now = clock()
        if last_write is not None and now - last_write < interval.total_seconds():
            return
        count, pending, last_write = pending, 0, now
        sink.write_data_checks(
            [
                DataCheck(
                    spec=event.job_name.rsplit(".", 1)[0],
                    check=CHECK_NAME,
                    as_of=datetime.now(UTC),
                    value=float(count),
                    details={
                        "event": str(event.event_type),
                        "job": event.job_name,
                        "run_id": event.run_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
            ]
        )

    return record


def _model_selection(purpose: str, model_version: int | None) -> str | None:
    if model_version is None:
        return None
    if purpose == "rerun":
        return "rerun"
    return "champion" if purpose == "official" else "explicit"


def start_event(ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease) -> RunEvent | None:
    """The START event of the claimed attempt, or None when it has no run row."""
    job = lease.job
    row = conn.execute(_RUN_ID_SQL, (job.id, lease.attempt)).fetchone()
    if row is None:
        log.warning("lineage: no run row for job %s attempt %s", job.id, lease.attempt)
        return None
    spec, version, spec_hash = _spec(ctx, conn, job)
    ns = Namespaces.from_env()
    inputs, outputs = job_datasets(
        ns,
        kind=job.kind,
        spec_name=job.spec_name,
        spec=spec,
        purpose=job.purpose,
        model_version=job.model_version,
    )
    return RunEvent(
        event_type=EventType.START,
        event_time=datetime.now(UTC),
        run_id=str(row[0]),
        job_name=f"{job.spec_name or 'platform'}.{job.kind}",
        job_type=job.kind,
        nominal_time=job.origin,
        inputs=inputs,
        outputs=outputs,
        manifest=ForecastManifest(
            spec_name=job.spec_name,
            spec_version=version,
            spec_hash=spec_hash,
            plugin=spec.model.plugin if spec else None,
            plugin_version=spec.model.plugin_version if spec else None,
            image_tag=ctx.image_tag,
            model_version=job.model_version,
            seed=spec.model.seed if spec else None,
            attempt=lease.attempt,
        ),
        model_selection=_model_selection(job.purpose, job.model_version),
    )


def _spec(
    ctx: WorkerContext, conn: psycopg.Connection[Any], job: Job
) -> tuple[Any, int | None, str | None]:
    if job.spec_name is None:
        return None, None, None
    try:
        stored, spec = load_cached_spec(conn, job, ctx.spec_cache)
    except Exception:  # missing spec: lineage without feature views
        log.warning("lineage: cannot load spec %s", job.spec_name, exc_info=True)
        return None, None, None
    return spec, stored.version, stored.content_hash.hex()


def end_event(conn: psycopg.Connection[Any], lease: Lease, start: RunEvent) -> RunEvent:
    """The terminal event of the attempt ``start`` began, from its recorded outcome.

    The model version comes from ``core.jobs.model_version`` (an unpinned official predict
    pins the champion it resolved, I-25) and a train's from its manifest, together with the
    backtest it took its evidence from, which is an input dataset.
    """
    row = conn.execute(_RUN_SQL, (lease.job.id, lease.attempt)).fetchone()
    outcome, manifest, error, pinned, purpose = row if row else (None, None, None, None, None)
    event_type = _OUTCOME_EVENT.get(outcome or "", EventType.ABORT)
    message = None
    if event_type is EventType.FAIL:
        message = error or "failed"
    elif event_type is EventType.ABORT:
        message = f"attempt ended without finishing: {outcome or 'lease lost'}"
    return _terminal(start, event_type, manifest or {}, message, pinned, purpose)


def _terminal(
    start: RunEvent,
    event_type: EventType,
    run_manifest: Mapping[str, Any],
    error: str | None,
    pinned: int | None,
    purpose: str | None,
) -> RunEvent:
    ns = Namespaces.from_env()
    inputs, outputs, facet = start.inputs, start.outputs, start.manifest
    selection = start.model_selection
    spec_name = facet.spec_name if facet else None
    if pinned is not None and facet is not None and facet.model_version is None and spec_name:
        inputs = (*inputs, model_dataset(ns, spec_name, pinned))
        facet = replace(facet, model_version=pinned)
        selection = _model_selection(purpose or "", pinned)
    train = run_manifest.get("train") or {}
    if event_type is EventType.COMPLETE and spec_name and train:
        if train.get("backtest_job_id"):
            inputs = (*inputs, ns.table("forecast", "backtests"))
        if isinstance(train.get("model_version"), int) and facet is not None:
            outputs = (*outputs, model_dataset(ns, spec_name, train["model_version"]))
            facet = replace(facet, model_version=train["model_version"])
    return replace(
        start,
        event_type=event_type,
        event_time=datetime.now(UTC),
        inputs=_dedupe(inputs),
        outputs=_dedupe(outputs),
        manifest=facet,
        model_selection=selection,
        error=error,
    )


def emit_start(ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease) -> RunEvent | None:
    """Emit START for the claimed attempt and return it (None when nothing was emitted)."""
    try:
        event = start_event(ctx, conn, lease)
        if event is not None:
            ctx.lineage.emit(event)
        return event
    except Exception:  # lineage must never fail a job
        log.exception("lineage START failed: job=%s", lease.job.id)
        return None


def emit_end(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, start: RunEvent | None
) -> None:
    """Emit the terminal event of the attempt ``start`` began.

    ``conn`` may be closed (the job's connection died); a fresh one is opened then.
    """
    if start is None:
        return
    try:
        if conn.closed:
            with contextlib.closing(ctx.connect()) as fresh:
                ctx.lineage.emit(end_event(fresh, lease, start))
        else:
            ctx.lineage.emit(end_event(conn, lease, start))
    except Exception:
        log.exception("lineage end failed: job=%s", lease.job.id)


def _dedupe(refs: tuple[DatasetRef, ...]) -> tuple[DatasetRef, ...]:
    return tuple(dict.fromkeys(refs))
