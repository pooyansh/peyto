"""Job-health checks: failed jobs, stale heartbeats, queue backlog (MON-1)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import psycopg

from peyto.monitor.checks.base import LoadedSpec, Observation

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
_WATERMARK_SQL = "SELECT max(as_of) FROM monitoring.data_checks WHERE check_name = 'job_failed'"
_HEARTBEAT_SQL = (
    "SELECT count(*), min(coalesce(heartbeat_at, started_at)) FROM core.jobs"
    " WHERE state = 'RUNNING'"
)
_QUEUE_SQL = (
    "SELECT queue, min(runnable_at) FROM ("
    " SELECT j.queue, greatest(j.created_at, j.not_before,"  # greatest() skips NULLs
    " (SELECT max(d.finished_at) FROM core.jobs d WHERE d.id = ANY (j.depends_on))) AS runnable_at"
    " FROM core.jobs j WHERE j.state = 'PENDING' AND (j.not_before IS NULL OR j.not_before <= %s)"
    " AND NOT EXISTS (SELECT 1 FROM core.jobs d WHERE d.id = ANY (j.depends_on)"
    " AND d.state <> 'SUCCEEDED')) runnable GROUP BY queue"
)


def _seconds(now: datetime, since: datetime | None) -> float:
    return 0.0 if since is None else max((now - since).total_seconds(), 0.0)


class JobFailedCheck:
    """``job_failed``: official jobs that FAILED since the previous run, per spec and kind.

    "Previous run" survives a restart: it is the newest ``job_failed`` row in
    ``monitoring.data_checks`` (written, with the cycle's time as ``as_of``, by the rule engine
    for every observation), else this process's own last run. A restarted monitor therefore
    does not report, and re-alert, failures it already reported.

    Args:
        lookback: How far back the very first run looks when nothing was ever reported.
    """

    names: tuple[str, ...] = ("job_failed",)

    def __init__(self, lookback: timedelta = DEFAULT_LOOKBACK) -> None:
        self._lookback = lookback
        self._last_run: datetime | None = None

    def run(
        self, conn: psycopg.Connection[Any], now: datetime, specs: Sequence[LoadedSpec]
    ) -> list[Observation]:
        since = self._since(conn, now)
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

    def _since(self, conn: psycopg.Connection[Any], now: datetime) -> datetime:
        row = conn.execute(_WATERMARK_SQL).fetchone()
        seen = [t for t in (self._last_run, None if row is None else row[0]) if t is not None]
        return max(seen) if seen else now - self._lookback


class HeartbeatAgeCheck:
    """``heartbeat_age_s``: age of the stalest RUNNING job's heartbeat (0 when none run)."""

    names: tuple[str, ...] = ("heartbeat_age_s",)

    def __init__(self, threshold_s: float = DEFAULT_HEARTBEAT_THRESHOLD_S) -> None:
        self._threshold = threshold_s

    def run(
        self, conn: psycopg.Connection[Any], now: datetime, specs: Sequence[LoadedSpec]
    ) -> list[Observation]:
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
    """``queue_oldest_pending_s``: how long the oldest runnable PENDING job has been runnable.

    A job is runnable once it exists, its ``not_before`` has passed and every upstream job
    succeeded, so the age counts from ``greatest(created_at, not_before, newest upstream
    finished_at)``: a train that waited hours on its backtest is not a backlog.
    """

    names: tuple[str, ...] = ("queue_oldest_pending_s",)

    def __init__(self, threshold_s: float = DEFAULT_QUEUE_THRESHOLD_S) -> None:
        self._threshold = threshold_s

    def run(
        self, conn: psycopg.Connection[Any], now: datetime, specs: Sequence[LoadedSpec]
    ) -> list[Observation]:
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
