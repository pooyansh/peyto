"""materialize handler: a no-op while features come from a plain Postgres source."""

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
    """Record a no-op manifest and finish SUCCEEDED (M7 replaces this with Feast)."""
    keeper.check()
    queue = QueueClient(conn)
    queue.record_manifest(lease, {"materialize": "noop: plain feature source"}, strict=True)
    queue.finish(lease, "SUCCEEDED", strict=True)
