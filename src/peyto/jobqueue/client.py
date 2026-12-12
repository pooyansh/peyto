"""Queue client: claim leases and drive the fenced state-change functions.

Every worker state change goes through the SECURITY DEFINER functions in
``020_queue_functions.sql``; this module is a thin typed wrapper. The lease token
is ``(worker_id, attempts)`` — a False return means the token no longer matches
(lease lost) and the caller must stop. Methods a worker drives take ``strict=True`` to raise
``LeaseLost`` instead of returning False.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

__all__ = [
    "DEFAULT_LEASE_SECONDS",
    "DEFAULT_MAX_PREEMPTIONS",
    "Job",
    "Lease",
    "LeaseLost",
    "QueueClient",
]

DEFAULT_LEASE_SECONDS = 120  # a RUNNING job whose heartbeat is older than this is reaped
DEFAULT_MAX_PREEMPTIONS = 10  # releases a job may take before it is failed


class LeaseLost(Exception):
    """The lease token no longer matches: stop working, do not publish."""


@dataclass(frozen=True)
class Job:
    """A ``core.jobs`` row, as returned by claim."""

    id: UUID
    queue: str
    kind: str
    spec_name: str | None
    origin: datetime | None
    as_of: datetime | None
    attempts: int
    state: str
    worker_id: str | None
    payload: dict[str, Any]
    depends_on: tuple[UUID, ...]
    purpose: str
    model_version: int | None
    pin_as_of: bool
    not_before: datetime | None
    spec_version: int | None
    submitted_by: str | None
    created_at: datetime | None = None
    deferrals: int = 0

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Job:
        """Map a dict row (``psycopg.rows.dict_row``) onto the job fields we expose."""
        return cls(
            id=row["id"],
            queue=row["queue"],
            kind=row["kind"],
            spec_name=row["spec_name"],
            origin=row["origin"],
            as_of=row["as_of"],
            attempts=row["attempts"],
            state=row["state"],
            worker_id=row["worker_id"],
            payload=row["payload"],
            depends_on=tuple(row["depends_on"]),
            purpose=row["purpose"],
            model_version=row["model_version"],
            pin_as_of=row["pin_as_of"],
            not_before=row["not_before"],
            spec_version=row["spec_version"],
            submitted_by=row["submitted_by"],
            created_at=row.get("created_at"),
            deferrals=row.get("deferrals") or 0,
        )


@dataclass(frozen=True)
class Lease:
    """A claimed attempt: the fencing token is ``(worker_id, attempt)``."""

    job: Job
    worker_id: str
    attempt: int
    as_of: datetime


def _fenced(accepted: bool, strict: bool, action: str, lease: Lease) -> bool:
    if strict and not accepted:
        raise LeaseLost(f"{action} refused: job={lease.job.id} attempt={lease.attempt}")
    return accepted


class QueueClient:
    """Typed wrapper over the queue's fenced functions, on one connection.

    The connection may use any row factory; this client reads dict rows itself.
    Connections are not thread-safe: one client (and connection) per worker thread.
    """

    def __init__(self, conn: psycopg.Connection[Any]) -> None:
        self._conn = conn

    def _scalar(self, sql: str, params: tuple[Any, ...]) -> Any:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
        assert row is not None
        return next(iter(row.values()))

    def claim(
        self,
        queue: str,
        worker_id: str,
        *,
        image: str | None = None,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        max_attempts: int = 3,
    ) -> Lease | None:
        """Reap expired leases, then take the next runnable job on ``queue``.

        Returns None when nothing is claimable. The returned lease fixes this
        attempt's ``as_of`` (now, unless the job pins it for a rerun).
        """
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT * FROM core.claim_job(%s, %s, %s, %s, %s)",
                (worker_id, queue, image, lease_seconds, max_attempts),
            )
            row = cur.fetchone()
        if row is None:
            return None
        job = Job.from_row(row)
        assert job.as_of is not None  # claim always fixes as_of
        return Lease(job=job, worker_id=worker_id, attempt=job.attempts, as_of=job.as_of)

    def heartbeat(self, lease: Lease) -> bool:
        """Refresh the lease. False = lease lost: stop working, do not publish."""
        return bool(
            self._scalar(
                "SELECT core.heartbeat_job(%s, %s, %s)",
                (lease.job.id, lease.worker_id, lease.attempt),
            )
        )

    def finish(
        self,
        lease: Lease,
        state: Literal["SUCCEEDED", "FAILED", "CANCELLED"],
        error: str | None = None,
        *,
        strict: bool = False,
    ) -> bool:
        """Fenced finish. FAILED/CANCELLED propagates UPSTREAM_FAILED downstream.

        Raises:
            LeaseLost: If the fence refuses and ``strict`` is set (otherwise returns False).
        """
        done = bool(
            self._scalar(
                "SELECT core.finish_job(%s, %s, %s, %s, %s)",
                (lease.job.id, state, error, lease.worker_id, lease.attempt),
            )
        )
        return _fenced(done, strict, "finish", lease)

    def defer(self, lease: Lease, *, delay_seconds: int, reason: str, deadline: datetime) -> bool:
        """Give the job back with a backoff (e.g. stale history); doesn't cost an attempt.

        Refused (False) once ``deadline`` has passed or when the job pins its as_of;
        the caller then finishes the job FAILED. The backoff is clamped to the deadline.

        A lost lease is also a refusal; the queue cannot tell the two apart, so there is no
        ``strict`` mode here: the strict ``finish`` that follows a refusal raises ``LeaseLost``.
        """
        return bool(
            self._scalar(
                "SELECT core.defer_job(%s, %s, %s, %s, %s, %s)",
                (lease.job.id, lease.worker_id, lease.attempt, delay_seconds, reason, deadline),
            )
        )

    def release(
        self,
        lease: Lease,
        reason: str,
        *,
        max_preemptions: int = DEFAULT_MAX_PREEMPTIONS,
    ) -> Literal["released", "failed", "lease_lost"]:
        """Hand a running job back at once (fenced); the attempt does not count.

        Used when the worker is stopping. ``released``: the job is PENDING again.
        ``failed``: it was preempted ``max_preemptions`` times already and is now FAILED.
        ``lease_lost``: the fence no longer matches, nothing changed.
        """
        answer = str(
            self._scalar(
                "SELECT core.release_job(%s, %s, %s, %s, %s)",
                (lease.job.id, lease.worker_id, lease.attempt, reason, max_preemptions),
            )
        )
        if answer not in ("released", "failed", "lease_lost"):
            raise ValueError(f"unexpected release_job answer: {answer!r}")
        return answer  # type: ignore[return-value]

    def record_manifest(
        self, lease: Lease, manifest: Mapping[str, Any], *, strict: bool = False
    ) -> bool:
        """Merge ``manifest`` into this attempt's run row (fenced).

        Raises:
            LeaseLost: If the fence refuses and ``strict`` is set (otherwise returns False).
        """
        done = bool(
            self._scalar(
                "SELECT core.record_run_manifest(%s::uuid, %s, %s::int, %s)",
                (lease.job.id, lease.worker_id, lease.attempt, Jsonb(dict(manifest))),
            )
        )
        return _fenced(done, strict, "manifest", lease)

    def pin_model_version(self, lease: Lease, version: int, *, strict: bool = False) -> bool:
        """Record the model version an official predict resolved at run time (fenced).

        Publishing reads the version from the job row, so an unpinned official predict must
        pin before it publishes. Refused for other kinds and purposes, and when the job already
        names a different version.

        Raises:
            LeaseLost: If the fence refuses and ``strict`` is set (otherwise returns False).
        """
        done = bool(
            self._scalar(
                "SELECT core.pin_job_model_version(%s::uuid, %s, %s::int, %s::int)",
                (lease.job.id, lease.worker_id, lease.attempt, version),
            )
        )
        return _fenced(done, strict, "model pin", lease)

    def cancel(self, job_id: UUID) -> bool:
        """Cancel a PENDING job (api_role only); dependents become UPSTREAM_FAILED."""
        return bool(self._scalar("SELECT core.cancel_job(%s)", (job_id,)))
