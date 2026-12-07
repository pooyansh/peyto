"""Small helpers shared by the job handlers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

import psycopg

from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseLost

__all__ = ["end_job", "finite_metrics"]


def end_job(
    conn: psycopg.Connection[Any],
    lease: Lease,
    state: Literal["SUCCEEDED", "FAILED"],
    error: str | None = None,
) -> None:
    """Fenced finish.

    Raises:
        LeaseLost: If the queue refuses the finish.
    """
    if not QueueClient(conn).finish(lease, state, error):
        raise LeaseLost(f"finish refused: job={lease.job.id} attempt={lease.attempt}")


def finite_metrics(metrics: Mapping[str, float]) -> dict[str, float]:
    """Drop NaN and infinite values (not representable as JSON)."""
    return {k: float(v) for k, v in metrics.items() if math.isfinite(v)}
