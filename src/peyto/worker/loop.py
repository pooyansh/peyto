"""Worker loop: claim, keep the lease, dispatch, map errors to job states."""

from __future__ import annotations

import contextlib
import logging
import threading
from typing import Any

import psycopg

from peyto.jobqueue.client import Lease, LeaseLost, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.worker import handlers
from peyto.worker.context import WorkerContext
from peyto.worker.drain import Drain
from peyto.worker.lineage import emit_end, emit_start

__all__ = ["run", "run_once"]

log = logging.getLogger(__name__)

MAX_ERROR_CHARS = 2000


def _fail(conn: psycopg.Connection[Any], lease: Lease, message: str) -> None:
    if not QueueClient(conn).finish(lease, "FAILED", message[:MAX_ERROR_CHARS]):
        log.warning("finish(FAILED) refused, lease lost: job=%s", lease.job.id)


def _fail_job(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, message: str
) -> None:
    """Record FAILED; through a fresh connection when ``conn`` died (``run`` reopens its own)."""
    if not conn.closed:
        _fail(conn, lease, message)
        return
    with contextlib.closing(ctx.connect()) as fresh:
        _fail(fresh, lease, message)


def _dispatch(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    lineage_failed: int = 0,
) -> None:
    manifest: dict[str, Any] = {
        "worker": ctx.worker_id,
        "image_tag": ctx.image_tag,
        "kind": lease.job.kind,
    }
    if lineage_failed:
        manifest["lineage_emit_failed"] = lineage_failed  # failures while starting this attempt
    QueueClient(conn).record_manifest(lease, manifest, strict=True)
    handler = handlers.HANDLERS.get(lease.job.kind)
    if handler is None:
        _fail(conn, lease, f"no handler for kind {lease.job.kind}")
        return
    handler(ctx, conn, lease, keeper)


def _process(
    ctx: WorkerContext, queue: str, conn: psycopg.Connection[Any], drain: Drain | None = None
) -> bool:
    lease = QueueClient(conn).claim(queue, ctx.worker_id, image=ctx.image_tag)
    if lease is None:
        return False
    keeper = LeaseKeeper(ctx.connect, lease)
    keeper.start()
    failed_before = ctx.lineage.failures
    started = emit_start(ctx, conn, lease)
    if drain is not None:
        drain.job_started(lease, keeper, started)
    try:
        _dispatch(ctx, conn, lease, keeper, ctx.lineage.failures - failed_before)
    except LeaseLost:
        log.warning("lease lost: job=%s attempt=%s", lease.job.id, lease.attempt)
    except Exception as exc:
        # Broad on purpose: any handler failure becomes a FAILED job, never a dead worker.
        log.exception("job failed: job=%s kind=%s", lease.job.id, lease.job.kind)
        _fail_job(ctx, conn, lease, f"{type(exc).__name__}: {exc}")
    finally:
        keeper.stop()
        if drain is not None:
            drain.job_finished()  # before the terminal event: a release then emits it instead
        emit_end(ctx, conn, lease, started)
    return True


def run_once(
    ctx: WorkerContext,
    queue: str,
    conn: psycopg.Connection[Any] | None = None,
    drain: Drain | None = None,
) -> bool:
    """Claim and run at most one job from ``queue``.

    Args:
        ctx: Worker context.
        queue: Queue to claim from.
        conn: App connection to use (left open); when omitted one is opened and closed here.
        drain: Told when the job starts and ends, so a stop can hand it back after the window.

    Returns:
        False if nothing was claimable, True if a job was processed (whatever its outcome).
    """
    if conn is not None:
        return _process(ctx, queue, conn, drain)
    with contextlib.closing(ctx.connect()) as own:
        return _process(ctx, queue, own, drain)


def run(
    ctx: WorkerContext,
    queue: str,
    *,
    stop: threading.Event,
    poll: float = 2.0,
    exit_when_idle: bool = False,
    drain: Drain | None = None,
) -> None:
    """Loop ``run_once`` until ``stop`` is set (or the queue is empty with ``exit_when_idle``).

    One app connection is reused across iterations; after a database connection error it is
    dropped and reopened on the next iteration (after ``poll`` seconds).
    """
    conn: psycopg.Connection[Any] | None = None
    try:
        while not stop.is_set():
            try:
                if conn is None or conn.closed:
                    conn = ctx.connect()
                if run_once(ctx, queue, conn, drain):
                    continue
            except psycopg.OperationalError:
                log.exception("database connection failed, reconnecting")
                if conn is not None:
                    conn.close()
                conn = None
            else:
                if exit_when_idle:
                    return
            stop.wait(poll)
    finally:
        if conn is not None:
            conn.close()
