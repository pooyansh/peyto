"""materialize handler: incremental Feast materialize, a no-op for a plain Postgres source."""

from __future__ import annotations

from typing import Any

import psycopg

from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.worker.context import WorkerContext

__all__ = ["handle_materialize"]


def handle_materialize(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Materialize the online store up to the lease's ``as_of`` and finish SUCCEEDED.

    The feature source decides what that means (Feast loads the online store, a plain source
    does nothing) and returns the manifest to record. An error from Feast propagates so the
    loop fails the job.
    """
    keeper.check()
    queue = QueueClient(conn)
    manifest = ctx.features.materialize(lease.as_of)
    queue.record_manifest(lease, manifest, strict=True)
    queue.finish(lease, "SUCCEEDED", strict=True)
