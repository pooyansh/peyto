"""materialize handler: a no-op while features come from a plain Postgres source."""

from __future__ import annotations

from typing import Any

import psycopg

from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper, LeaseLost
from peyto.worker.context import WorkerContext, record_manifest

__all__ = ["handle_materialize"]


def handle_materialize(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Record a no-op manifest and finish SUCCEEDED (M7 replaces this with Feast)."""
    keeper.check()
    record_manifest(conn, lease, {"materialize": "noop: plain feature source"})
    if not QueueClient(conn).finish(lease, "SUCCEEDED"):
        raise LeaseLost(f"finish refused: job={lease.job.id}")
