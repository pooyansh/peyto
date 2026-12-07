"""Worker context shared by every handler, and the handler signature."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from peyto.features import FeatureSource
from peyto.jobqueue.client import Lease
from peyto.jobqueue.lease import LeaseKeeper, LeaseLost
from peyto.registry import ModelRegistry

__all__ = ["Handler", "WorkerContext", "record_manifest"]


@dataclass(frozen=True)
class WorkerContext:
    """Everything a handler needs besides the claimed job.

    Attributes:
        connect: Opens a connection on the app DSN (queue, keeper and publish).
        features: Point-in-time feature source.
        registry: Model registry (read-only on the inference queue).
        image_tag: Container image tag, recorded in manifests.
        workdir: Scratch directory for model artifacts.
        worker_id: Identity used in the lease token.
    """

    connect: Callable[[], psycopg.Connection[Any]]
    features: FeatureSource
    registry: ModelRegistry
    image_tag: str | None
    workdir: Path
    worker_id: str


Handler = Callable[[WorkerContext, psycopg.Connection[Any], Lease, LeaseKeeper], None]
"""A handler must end the job itself: finish, defer, or publish."""


def record_manifest(conn: psycopg.Connection[Any], lease: Lease, manifest: dict[str, Any]) -> None:
    """Merge ``manifest`` into this attempt's run row (fenced).

    Raises:
        LeaseLost: If the fence refuses the write.
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT core.record_run_manifest(%s::uuid, %s, %s::int, %s)",
            (lease.job.id, lease.worker_id, lease.attempt, Jsonb(manifest)),
        )
        row = cur.fetchone()
    if not (row and row[0]):
        raise LeaseLost(f"manifest refused: job={lease.job.id} attempt={lease.attempt}")
