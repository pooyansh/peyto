"""materialize handler: incremental Feast materialize, a no-op for a plain Postgres source."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol, runtime_checkable

import psycopg

from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.worker.context import WorkerContext

__all__ = ["handle_materialize"]


@runtime_checkable
class _Materializable(Protocol):
    def materialize(self, end: datetime) -> None: ...


def handle_materialize(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Materialize the online store up to the lease's ``as_of`` and finish SUCCEEDED.

    Only a feature source that can materialize (Feast) does any work; otherwise a no-op
    manifest is recorded. An error from Feast propagates so the loop fails the job.
    """
    keeper.check()
    queue = QueueClient(conn)
    features = ctx.features
    if isinstance(features, _Materializable):
        features.materialize(lease.as_of)
        manifest: dict[str, Any] = {"materialized_to": lease.as_of.isoformat()}
    else:
        manifest = {"materialize": "noop: plain feature source"}
    queue.record_manifest(lease, manifest, strict=True)
    queue.finish(lease, "SUCCEEDED", strict=True)
