"""Worker loop: claim, keep the lease, dispatch, map errors to job states."""

from __future__ import annotations

import logging
import threading
from typing import Any

import psycopg

from peyto.jobqueue.client import Lease, LeaseLost, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.publish import discard_staging
from peyto.worker import handlers
from peyto.worker.context import WorkerContext

__all__ = ["run", "run_once"]

log = logging.getLogger(__name__)

MAX_ERROR_CHARS = 2000
INFERENCE_QUEUE = "inference"  # only inf_role may call discard_staging


def _discard(conn: psycopg.Connection[Any], lease: Lease) -> None:
    """Best-effort staging cleanup for a spent attempt; only the inference queue stages."""
    if lease.job.queue != INFERENCE_QUEUE:
        return
    try:
        discard_staging(conn, lease)
    except psycopg.Error:
        log.exception("discard_staging failed: job=%s", lease.job.id)


def _fail(conn: psycopg.Connection[Any], lease: Lease, message: str) -> None:
    if not QueueClient(conn).finish(lease, "FAILED", message[:MAX_ERROR_CHARS]):
        log.warning("finish(FAILED) refused, lease lost: job=%s", lease.job.id)


def _dispatch(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    QueueClient(conn).record_manifest(
        lease,
        {"worker": ctx.worker_id, "image_tag": ctx.image_tag, "kind": lease.job.kind},
        strict=True,
    )
    handler = handlers.HANDLERS.get(lease.job.kind)
    if handler is None:
        _fail(conn, lease, f"no handler for kind {lease.job.kind}")
        return
    handler(ctx, conn, lease, keeper)


def run_once(ctx: WorkerContext, queue: str) -> bool:
    """Claim and run at most one job from ``queue``.

    Returns:
        False if nothing was claimable, True if a job was processed (whatever its outcome).
    """
    conn = ctx.connect()
    try:
        lease = QueueClient(conn).claim(queue, ctx.worker_id, image=ctx.image_tag)
        if lease is None:
            return False
        keeper = LeaseKeeper(ctx.connect, lease)
        keeper.start()
        try:
            _dispatch(ctx, conn, lease, keeper)
        except LeaseLost:
            log.warning("lease lost: job=%s attempt=%s", lease.job.id, lease.attempt)
            _discard(conn, lease)
        except Exception as exc:
            # Broad on purpose: any handler failure becomes a FAILED job, never a dead worker.
            log.exception("job failed: job=%s kind=%s", lease.job.id, lease.job.kind)
            _fail(conn, lease, f"{type(exc).__name__}: {exc}")
            _discard(conn, lease)
        finally:
            keeper.stop()
        return True
    finally:
        conn.close()


def run(
    ctx: WorkerContext,
    queue: str,
    *,
    stop: threading.Event,
    poll: float = 2.0,
    exit_when_idle: bool = False,
) -> None:
    """Loop ``run_once`` until ``stop`` is set (or the queue is empty with ``exit_when_idle``)."""
    while not stop.is_set():
        if run_once(ctx, queue):
            continue
        if exit_when_idle:
            return
        stop.wait(poll)
