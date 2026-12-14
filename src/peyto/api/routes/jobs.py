"""Job reads and cancellation."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query
from psycopg.rows import dict_row
from pydantic import BaseModel

from peyto.api._specs_access import decode_jobs_cursor, encode_cursor, require_any
from peyto.api.deps import (
    ADMIN,
    MODELER,
    SERVICE,
    VIEWER,
    Principal,
    get_conn,
    get_principal,
    require_role,
)
from peyto.api.schemas import Page
from peyto.jobqueue import QueueClient

__all__ = ["router"]

router = APIRouter()

DEFAULT_LIMIT = 50
MAX_LIMIT = 200
STATES = ("PENDING", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED", "UPSTREAM_FAILED")
_COLUMNS = (
    "id, queue, kind, spec_name, spec_version, origin, as_of, pin_as_of, purpose,"
    " model_version, state, attempts, error, chain_id, submitted_by, created_at, started_at,"
    " finished_at,"
    # The newest core.runs row of the job (UNIQUE (job_id, attempt) indexes this): what
    # GET /v1/runs/{id}/metrics and /manifest take. NULL before the first claim. A job that
    # was reset to PENDING still shows its earlier attempt's run; read `state` with it.
    " (SELECT r.id FROM core.runs r WHERE r.job_id = core.jobs.id"
    " ORDER BY r.attempt DESC LIMIT 1) AS run_id"
)


class JobView(BaseModel):
    """A ``core.jobs`` row as exposed by the API."""

    id: UUID
    queue: str
    kind: str
    spec_name: str | None
    spec_version: int | None
    origin: datetime | None
    as_of: datetime | None
    pin_as_of: bool
    purpose: str
    model_version: int | None
    state: str
    attempts: int
    error: str | None
    chain_id: UUID | None
    submitted_by: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    run_id: UUID | None = None


class JobState(BaseModel):
    """Result of a cancel."""

    job_id: UUID
    state: str


@router.get("/jobs/{job_id}", response_model=JobView)
def get_job(
    job_id: UUID,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> JobView:
    """One job."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f"SELECT {_COLUMNS} FROM core.jobs WHERE id = %s", (job_id,))
        row = cur.fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"job {job_id} not found")
    return JobView(**row)


@router.get("/jobs", response_model=Page[JobView])
def list_jobs(
    spec: str | None = None,
    state: Annotated[str | None, Query(pattern="^[A-Z_]+$")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    cursor: str | None = None,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> Page[JobView]:
    """Jobs newest first, optionally filtered by spec and state; page with ``next_cursor``."""
    if state is not None and state not in STATES:
        raise HTTPException(status_code=422, detail=f"state must be one of {list(STATES)}")
    where: list[str] = []
    params: list[Any] = []
    if spec is not None:
        where.append("spec_name = %s")
        params.append(spec)
    if state is not None:
        where.append("state = %s")
        params.append(state)
    if cursor is not None:
        created, last_id = decode_jobs_cursor(cursor)
        where.append("(created_at, id) < (%s::timestamptz, %s::uuid)")
        params += [created, last_id]
    clause = f" WHERE {' AND '.join(where)}" if where else ""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"SELECT {_COLUMNS} FROM core.jobs{clause} ORDER BY created_at DESC, id DESC LIMIT %s",
            (*params, limit + 1),
        )
        rows = cur.fetchall()
    page, more = rows[:limit], len(rows) > limit
    next_cursor = (
        encode_cursor(page[-1]["created_at"].isoformat(), str(page[-1]["id"])) if more else None
    )
    return Page[JobView](items=[JobView(**r) for r in page], next_cursor=next_cursor)


@router.post("/jobs/{job_id}:cancel", response_model=JobState)
def cancel_job(
    job_id: UUID,
    principal: Principal = Depends(get_principal),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> JobState:
    """Cancel a PENDING job (dependents become UPSTREAM_FAILED); 409 once it has started."""
    row = conn.execute("SELECT purpose FROM core.jobs WHERE id = %s", (job_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"job {job_id} not found")
    require_any(principal, (SERVICE, ADMIN) if row[0] == "official" else (MODELER,))
    cancelled = QueueClient(conn).cancel(job_id)
    conn.commit()
    state = conn.execute("SELECT state FROM core.jobs WHERE id = %s", (job_id,)).fetchone()
    assert state is not None
    if not cancelled:
        raise HTTPException(status_code=409, detail=f"job is {state[0]}; only PENDING can cancel")
    return JobState(job_id=job_id, state=state[0])
