"""Read-only queries behind the console pages.

Every function takes an open psycopg connection (any row factory), runs parameterised SQL
and returns frozen dataclasses. Ages are computed by the database (``now()``) so they are
consistent regardless of clock skew between the console host and Postgres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from peyto.jobqueue.chains import derive_chain_status
from peyto.jobqueue.client import DEFAULT_LEASE_SECONDS

__all__ = [
    "MAX_LIMIT",
    "STATES",
    "ActiveLease",
    "ChainJob",
    "ChainView",
    "Champion",
    "ForecastRow",
    "Promotion",
    "Publication",
    "QueueRow",
    "QueueSummary",
    "Run",
    "active_leases",
    "chain",
    "champions",
    "forecast_preview",
    "promotions",
    "publications",
    "queue_summary",
    "recent_chains",
    "recent_runs",
]

MAX_LIMIT = 500
STATES = ("PENDING", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED", "UPSTREAM_FAILED")
QUEUES = ("experiment", "inference", "monitoring")


def _cap(limit: int) -> int:
    return max(1, min(int(limit), MAX_LIMIT))


def _rows(conn: psycopg.Connection[Any], sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return cur.fetchall()


@dataclass(frozen=True)
class QueueRow:
    """Job counts per state for one queue."""

    queue: str
    counts: dict[str, int] = field(default_factory=dict)
    oldest_pending_age_s: float | None = None
    deferred: int = 0

    def count(self, state: str) -> int:
        """Number of jobs in ``state`` (0 when none)."""
        return self.counts.get(state, 0)


@dataclass(frozen=True)
class QueueSummary:
    """Queue depth overview: one row per queue plus totals."""

    queues: tuple[QueueRow, ...]
    oldest_pending_age_s: float | None
    deferred: int


def queue_summary(conn: psycopg.Connection[Any]) -> QueueSummary:
    """Counts by queue x state, oldest PENDING age and the deferred (not_before) count."""
    counts: dict[str, dict[str, int]] = {q: {} for q in QUEUES}
    for r in _rows(conn, "SELECT queue, state, count(*) AS n FROM core.jobs GROUP BY 1, 2"):
        counts.setdefault(r["queue"], {})[r["state"]] = r["n"]
    extra = {
        r["queue"]: r
        for r in _rows(
            conn,
            "SELECT queue,"
            " extract(epoch FROM now() - min(created_at)) AS oldest,"
            " count(*) FILTER (WHERE not_before > now()) AS deferred"
            " FROM core.jobs WHERE state = 'PENDING' GROUP BY queue",
        )
    }
    rows = tuple(
        QueueRow(
            queue=q,
            counts=c,
            oldest_pending_age_s=_opt_float(extra[q]["oldest"]) if q in extra else None,
            deferred=extra[q]["deferred"] if q in extra else 0,
        )
        for q, c in counts.items()
    )
    ages = [r.oldest_pending_age_s for r in rows if r.oldest_pending_age_s is not None]
    return QueueSummary(rows, max(ages) if ages else None, sum(r.deferred for r in rows))


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True)
class ActiveLease:
    """A RUNNING job and how close its lease is to expiring."""

    job_id: UUID
    kind: str
    queue: str
    spec_name: str | None
    origin: datetime | None
    worker_id: str | None
    attempt: int
    heartbeat_age_s: float | None
    expires_in_s: float | None  # negative: overdue, the next claim reaps it


def active_leases(conn: psycopg.Connection[Any]) -> tuple[ActiveLease, ...]:
    """RUNNING jobs with heartbeat age and seconds until the lease expires."""
    rows = _rows(
        conn,
        "SELECT id, kind, queue, spec_name, origin, worker_id, attempts,"
        " extract(epoch FROM now() - heartbeat_at) AS age"
        " FROM core.jobs WHERE state = 'RUNNING' ORDER BY heartbeat_at NULLS FIRST, id",
    )
    out = []
    for r in rows:
        age = _opt_float(r["age"])
        out.append(
            ActiveLease(
                job_id=r["id"],
                kind=r["kind"],
                queue=r["queue"],
                spec_name=r["spec_name"],
                origin=r["origin"],
                worker_id=r["worker_id"],
                attempt=r["attempts"],
                heartbeat_age_s=age,
                expires_in_s=None if age is None else DEFAULT_LEASE_SECONDS - age,
            )
        )
    return tuple(out)


@dataclass(frozen=True)
class ChainJob:
    """One step of a chain."""

    id: UUID
    step: int
    kind: str
    queue: str
    state: str
    attempts: int
    deferrals: int
    worker_id: str | None
    error: str | None
    started_at: datetime | None
    finished_at: datetime | None


@dataclass(frozen=True)
class ChainView:
    """A chain with its jobs in step order and the derived status."""

    id: UUID
    spec_name: str
    origin: datetime
    scheduled_at: datetime | None
    purpose: str
    created_at: datetime
    submitted_by: str | None
    status: str
    jobs: tuple[ChainJob, ...]


_CHAIN_COLUMNS = "id, spec_name, origin, scheduled_at, purpose, created_at, submitted_by, job_ids"


def _chain_views(conn: psycopg.Connection[Any], chains: list[Any]) -> tuple[ChainView, ...]:
    ids = [j for c in chains for j in c["job_ids"]]
    jobs = {
        r["id"]: r
        for r in _rows(
            conn,
            "SELECT id, kind, queue, state, attempts, deferrals, worker_id, error,"
            " started_at, finished_at FROM core.jobs WHERE id = ANY(%s)",
            (ids,),
        )
    }
    views = []
    for c in chains:
        steps = tuple(
            ChainJob(
                id=j["id"],
                step=i,
                kind=j["kind"],
                queue=j["queue"],
                state=j["state"],
                attempts=j["attempts"],
                deferrals=j["deferrals"],
                worker_id=j["worker_id"],
                error=j["error"],
                started_at=j["started_at"],
                finished_at=j["finished_at"],
            )
            for i, job_id in enumerate(c["job_ids"], start=1)
            if (j := jobs.get(job_id)) is not None
        )
        status = derive_chain_status([s.state for s in steps]) if steps else "PENDING"
        views.append(
            ChainView(
                id=c["id"],
                spec_name=c["spec_name"],
                origin=c["origin"],
                scheduled_at=c["scheduled_at"],
                purpose=c["purpose"],
                created_at=c["created_at"],
                submitted_by=c["submitted_by"],
                status=status,
                jobs=steps,
            )
        )
    return tuple(views)


def recent_chains(
    conn: psycopg.Connection[Any], limit: int = 50, spec: str | None = None
) -> tuple[ChainView, ...]:
    """Newest chains first, each with its jobs in step order; optionally for one spec."""
    chains = _rows(
        conn,
        f"SELECT {_CHAIN_COLUMNS} FROM core.chains WHERE (%s::text IS NULL OR spec_name = %s)"
        " ORDER BY created_at DESC, id LIMIT %s",
        (spec, spec, _cap(limit)),
    )
    return _chain_views(conn, chains)


def chain(conn: psycopg.Connection[Any], chain_id: UUID) -> ChainView | None:
    """One chain by id, or None."""
    chains = _rows(conn, f"SELECT {_CHAIN_COLUMNS} FROM core.chains WHERE id = %s", (chain_id,))
    return _chain_views(conn, chains)[0] if chains else None


@dataclass(frozen=True)
class Run:
    """One attempt of a job (``core.runs``)."""

    id: UUID
    job_id: UUID
    attempt: int
    worker_id: str
    kind: str | None
    spec_name: str | None
    as_of: datetime
    started_at: datetime
    finished_at: datetime | None
    outcome: str | None
    duration_s: float | None


def recent_runs(
    conn: psycopg.Connection[Any], limit: int = 100, job_id: UUID | None = None
) -> tuple[Run, ...]:
    """Newest attempts first; ``duration_s`` is None while an attempt is still running."""
    rows = _rows(
        conn,
        "SELECT r.id, r.job_id, r.attempt, r.worker_id, j.kind, j.spec_name, r.as_of,"
        " r.started_at, r.finished_at, r.outcome,"
        " extract(epoch FROM r.finished_at - r.started_at) AS duration"
        " FROM core.runs r JOIN core.jobs j ON j.id = r.job_id"
        " WHERE (%s::uuid IS NULL OR r.job_id = %s)"
        " ORDER BY r.started_at DESC, r.attempt DESC LIMIT %s",
        (job_id, job_id, _cap(limit)),
    )
    return tuple(
        Run(
            id=r["id"],
            job_id=r["job_id"],
            attempt=r["attempt"],
            worker_id=r["worker_id"],
            kind=r["kind"],
            spec_name=r["spec_name"],
            as_of=r["as_of"],
            started_at=r["started_at"],
            finished_at=r["finished_at"],
            outcome=r["outcome"],
            duration_s=_opt_float(r["duration"]),
        )
        for r in rows
    )


@dataclass(frozen=True)
class Publication:
    """A row of the publishing ledger (``forecast.published``)."""

    spec: str
    origin: datetime
    job_id: UUID
    attempt: int
    model_version: int
    n_rows: int
    published_at: datetime


def publications(
    conn: psycopg.Connection[Any], limit: int = 100, spec: str | None = None
) -> tuple[Publication, ...]:
    """Newest ledger rows first; optionally for one spec."""
    rows = _rows(
        conn,
        "SELECT spec, origin, job_id, attempt, model_version, n_rows, published_at"
        " FROM forecast.published WHERE (%s::text IS NULL OR spec = %s)"
        " ORDER BY published_at DESC, spec, origin LIMIT %s",
        (spec, spec, _cap(limit)),
    )
    return tuple(Publication(**r) for r in rows)


@dataclass(frozen=True)
class ForecastRow:
    """One published forecast value."""

    series_id: str
    ds: datetime
    h: int
    model_version: int
    yhat: float | None
    q10: float | None
    q50: float | None
    q90: float | None


def forecast_preview(
    conn: psycopg.Connection[Any], spec: str, origin: datetime, limit: int = 50
) -> tuple[ForecastRow, ...]:
    """A few forecast rows of one (spec, origin), ordered by series and horizon."""
    rows = _rows(
        conn,
        "SELECT series_id, ds, h, model_version, yhat, q10, q50, q90 FROM forecast.forecasts"
        " WHERE spec = %s AND origin = %s ORDER BY series_id, h LIMIT %s",
        (spec, origin, _cap(limit)),
    )
    return tuple(ForecastRow(**r) for r in rows)


@dataclass(frozen=True)
class Promotion:
    """A row of ``core.promotions``."""

    id: UUID
    model_name: str
    from_version: int | None
    to_version: int
    kind: str
    actor: str
    reason: str
    state: str
    created_at: datetime
    finished_at: datetime | None
    gate_passed: bool | None


_PROMOTION_COLUMNS = (
    "id, model_name, from_version, to_version, kind, actor, reason, state, created_at,"
    " finished_at, (gate ->> 'passed')::boolean AS gate_passed"
)


def promotions(
    conn: psycopg.Connection[Any], model: str | None = None, limit: int = 100
) -> tuple[Promotion, ...]:
    """Newest promotion/rollback audit rows first; optionally for one model."""
    rows = _rows(
        conn,
        f"SELECT {_PROMOTION_COLUMNS} FROM core.promotions"
        " WHERE (%s::text IS NULL OR model_name = %s)"
        " ORDER BY created_at DESC, id LIMIT %s",
        (model, model, _cap(limit)),
    )
    return tuple(Promotion(**r) for r in rows)


@dataclass(frozen=True)
class Champion:
    """The champion and previous champion of a model, derived from the audit trail.

    The model registry is the source of truth; this is a replay of DONE rows.
    """

    model_name: str
    champion: int
    previous: int | None
    since: datetime | None


def _replay(rows: list[Any]) -> list[int]:
    """Champion stack from DONE rows in order (same rules as the promotion service)."""
    stack: list[int] = []
    for r in rows:
        to, frm = r["to_version"], r["from_version"]
        if r["kind"] == "promote":
            if not stack and frm is not None:
                stack.append(frm)
            if not stack or stack[-1] != to:
                stack.append(to)
        elif to in stack:
            del stack[len(stack) - stack[::-1].index(to) :]
        else:
            stack.append(to)
    return stack


def champions(conn: psycopg.Connection[Any]) -> tuple[Champion, ...]:
    """Current champion and previous champion per model from DONE promotion rows."""
    rows = _rows(
        conn,
        "SELECT model_name, kind, from_version, to_version, finished_at FROM core.promotions"
        " WHERE state = 'DONE' ORDER BY model_name, created_at, finished_at",
    )
    by_model: dict[str, list[Any]] = {}
    for r in rows:
        by_model.setdefault(r["model_name"], []).append(r)
    out = []
    for name, model_rows in by_model.items():
        stack = _replay(model_rows)
        if stack:
            out.append(
                Champion(
                    model_name=name,
                    champion=stack[-1],
                    previous=stack[-2] if len(stack) > 1 else None,
                    since=model_rows[-1]["finished_at"],
                )
            )
    return tuple(out)
