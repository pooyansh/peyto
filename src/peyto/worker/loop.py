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
from peyto.worker.lineage import AttemptLineage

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
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    manifest: dict[str, Any] = {
        "worker": ctx.worker_id,
        "image_tag": ctx.image_tag,
        "kind": lease.job.kind,
    }
    if ctx.lineage.failures:
        manifest["lineage_emit_failed"] = ctx.lineage.failures  # this worker's count so far
    QueueClient(conn).record_manifest(lease, manifest, strict=True)
    handler = handlers.HANDLERS.get(lease.job.kind)
    if handler is None:
        _fail(conn, lease, f"no handler for kind {lease.job.kind}")
        return
    handler(ctx, conn, lease, keeper)


def _process(ctx: WorkerContext, queue: str, conn: psycopg.Connection[Any]) -> bool:
    lease = QueueClient(conn).claim(queue, ctx.worker_id, image=ctx.image_tag)
    if lease is None:
        return False
    keeper = LeaseKeeper(ctx.connect, lease)
    keeper.start()
    lineage = AttemptLineage.begin(ctx, conn, lease)
    try:
        _dispatch(ctx, conn, lease, keeper)
    except LeaseLost:
        log.warning("lease lost: job=%s attempt=%s", lease.job.id, lease.attempt)
    except Exception as exc:
        # Broad on purpose: any handler failure becomes a FAILED job, never a dead worker.
        log.exception("job failed: job=%s kind=%s", lease.job.id, lease.job.kind)
        _fail_job(ctx, conn, lease, f"{type(exc).__name__}: {exc}")
    finally:
        keeper.stop()
        lineage.end(conn)
    return True


def run_once(ctx: WorkerContext, queue: str, conn: psycopg.Connection[Any] | None = None) -> bool:
    """Claim and run at most one job from ``queue``.

    Args:
        ctx: Worker context.
        queue: Queue to claim from.
        conn: App connection to use (left open); when omitted one is opened and closed here.

    Returns:
        False if nothing was claimable, True if a job was processed (whatever its outcome).
    """
    if conn is not None:
        return _process(ctx, queue, conn)
    with contextlib.closing(ctx.connect()) as own:
        return _process(ctx, queue, own)


def run(
    ctx: WorkerContext,
    queue: str,
    *,
    stop: threading.Event,
    poll: float = 2.0,
    exit_when_idle: bool = False,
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
                if run_once(ctx, queue, conn):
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
