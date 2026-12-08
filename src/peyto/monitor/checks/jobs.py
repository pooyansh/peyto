"""Job-health checks: failed jobs, stale heartbeats, queue backlog (MON-1)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import psycopg

from peyto.monitor.checks.base import Observation

__all__ = [
    "DEFAULT_HEARTBEAT_THRESHOLD_S",
    "DEFAULT_QUEUE_THRESHOLD_S",
    "HeartbeatAgeCheck",
    "JobFailedCheck",
    "QueueAgeCheck",
]

QUEUES = ("experiment", "inference", "monitoring")
# The lease is 120 s and the reaper requeues at 120 s; alert once it is clearly overdue.
DEFAULT_HEARTBEAT_THRESHOLD_S = 180.0
DEFAULT_QUEUE_THRESHOLD_S = 600.0
DEFAULT_LOOKBACK = timedelta(hours=1)

_FAILED_SQL = (
    "SELECT coalesce(spec_name, '-'), kind, count(*), max(error) FROM core.jobs"
    " WHERE state = 'FAILED' AND purpose = 'official'"
    " AND finished_at > %s AND finished_at <= %s GROUP BY 1, 2"
)
_HEARTBEAT_SQL = (
    "SELECT count(*), min(coalesce(heartbeat_at, started_at)) FROM core.jobs"
    " WHERE state = 'RUNNING'"
)
_QUEUE_SQL = (
    "SELECT queue, min(created_at) FROM core.jobs j"
    " WHERE state = 'PENDING' AND (not_before IS NULL OR not_before <= %s)"
    " AND NOT EXISTS (SELECT 1 FROM core.jobs d WHERE d.id = ANY (j.depends_on)"
    " AND d.state <> 'SUCCEEDED') GROUP BY queue"
)


def _seconds(now: datetime, since: datetime | None) -> float:
    return 0.0 if since is None else max((now - since).total_seconds(), 0.0)


class JobFailedCheck:
    """``job_failed``: official jobs that FAILED since the previous run, per spec and kind.

    Args:
        lookback: How far back the first run looks (later runs start at the previous run).
    """

    names: tuple[str, ...] = ("job_failed",)

    def __init__(self, lookback: timedelta = DEFAULT_LOOKBACK) -> None:
        self._lookback = lookback
        self._last_run: datetime | None = None

    def run(self, conn: psycopg.Connection[Any], now: datetime) -> list[Observation]:
        since = self._last_run if self._last_run is not None else now - self._lookback
        rows = conn.execute(_FAILED_SQL, (since, now)).fetchall()
        self._last_run = now
        return [
            Observation(
                "job_failed",
                f"{spec}/{kind}",
                float(count),
                breached=count > 0,
                details={"kind": kind, "last_error": error, "since": since.isoformat()},
                spec="" if spec == "-" else spec,
            )
            for spec, kind, count, error in rows
        ]


class HeartbeatAgeCheck:
    """``heartbeat_age_s``: age of the stalest RUNNING job's heartbeat (0 when none run)."""

    names: tuple[str, ...] = ("heartbeat_age_s",)

    def __init__(self, threshold_s: float = DEFAULT_HEARTBEAT_THRESHOLD_S) -> None:
        self._threshold = threshold_s

    def run(self, conn: psycopg.Connection[Any], now: datetime) -> list[Observation]:
        row = conn.execute(_HEARTBEAT_SQL).fetchone()
        assert row is not None
        running, oldest = row
        age = _seconds(now, oldest)
        return [
            Observation(
                "heartbeat_age_s",
                "running",
                age,
                breached=age > self._threshold,
                details={"running_jobs": running, "threshold_s": self._threshold},
            )
        ]


class QueueAgeCheck:
    """``queue_oldest_pending_s``: age of the oldest runnable PENDING job, per queue."""

    names: tuple[str, ...] = ("queue_oldest_pending_s",)

    def __init__(self, threshold_s: float = DEFAULT_QUEUE_THRESHOLD_S) -> None:
        self._threshold = threshold_s

    def run(self, conn: psycopg.Connection[Any], now: datetime) -> list[Observation]:
        oldest = dict(conn.execute(_QUEUE_SQL, (now,)).fetchall())
        out: list[Observation] = []
        for queue in QUEUES:
            age = _seconds(now, oldest.get(queue))
            out.append(
                Observation(
                    "queue_oldest_pending_s",
                    queue,
                    age,
                    breached=age > self._threshold,
                    details={"threshold_s": self._threshold},
                )
            )
        return out
