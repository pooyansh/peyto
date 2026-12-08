"""materialize handler: incremental Feast materialize, a no-op for a plain Postgres source."""

from __future__ import annotations

from typing import Any

import psycopg

from peyto.features.keys import RECENT_VIEW
from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.specs.store import SpecStore
from peyto.worker.context import WorkerContext

__all__ = ["handle_materialize", "online_windows"]


def online_windows(conn: psycopg.Connection[Any]) -> dict[str, int]:
    """History length per dataset for the specs that read ``target_recent`` online.

    A materialize job is cross-spec, so ``L`` is the largest ``history_window`` among the latest
    spec versions that name the view and share a target dataset.
    """
    windows: dict[str, int] = {}
    for stored in SpecStore().list(conn):
        spec = stored.to_spec()
        features = spec.data.features
        if features.history.feature_view != RECENT_VIEW:
            continue
        dataset = spec.data.target.feature_view
        windows[dataset] = max(windows.get(dataset, 0), features.history_window)
    return windows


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
    manifest = ctx.features.materialize(lease.as_of, windows=online_windows(conn))
    queue.record_manifest(lease, manifest, strict=True)
    queue.finish(lease, "SUCCEEDED", strict=True)
