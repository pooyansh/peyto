"""Monitoring reads: forecast accuracy, input/health check observations and alerts of a spec."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query
from psycopg.rows import dict_row
from pydantic import BaseModel

from peyto.api._specs_access import decode_cursor, encode_cursor, load_spec
from peyto.api.deps import VIEWER, Principal, get_conn, require_role
from peyto.api.schemas import Page
from peyto.monitor.queries import AccuracyBy, AccuracyRow, accuracy_rows

__all__ = ["router"]

router = APIRouter()

DEFAULT_LIMIT = 1000  # accuracy keeps its historical "everything" feel for small specs
MAX_LIMIT = 5000
LIST_DEFAULT_LIMIT = 50
LIST_MAX_LIMIT = 200


class AccuracyView(BaseModel):
    """One page of the scored accuracy of a spec, grouped by ``by``."""

    spec: str
    by: AccuracyBy
    rows: list[AccuracyRow]
    next_cursor: str | None = None


class DataCheckView(BaseModel):
    """One observation recorded by a monitor check."""

    id: int
    spec: str
    check_name: str
    key: str
    value: float | None
    as_of: datetime
    details: dict[str, Any]


class AlertView(BaseModel):
    """An alert (open or resolved) whose key belongs to the spec."""

    rule: str
    key: str
    state: Literal["open", "resolved"]
    first_seen: datetime
    last_seen: datetime
    resolved_at: datetime | None
    details: dict[str, Any]


def _after(by: AccuracyBy, row: AccuracyRow) -> list[Any]:
    """Keyset parts of a row, in the order ``accuracy_rows`` resumes from."""
    if by == "h":
        return [row.model_version, row.h]
    if by == "origin":
        assert row.origin is not None
        return [row.model_version, row.origin.isoformat()]
    return [row.model_version]


def _decode_after(by: AccuracyBy, cursor: str) -> tuple[Any, ...]:
    size = 1 if by == "model_version" else 2
    parts = decode_cursor(cursor, size)
    ok = type(parts[0]) is int and (
        size == 1 or (by == "h" and type(parts[1]) is int) or (by == "origin" and _is_ts(parts[1]))
    )
    if not ok:
        raise HTTPException(status_code=422, detail="invalid cursor")
    return tuple(parts)


def _is_ts(value: Any) -> bool:
    try:
        return isinstance(value, str) and datetime.fromisoformat(value).tzinfo is not None
    except ValueError:
        return False


@router.get("/monitoring/{spec}/accuracy", response_model=AccuracyView)
def get_accuracy(
    spec: str,
    by: AccuracyBy = "h",
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    cursor: str | None = None,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> AccuracyView:
    """Accuracy by horizon (default), origin or model version; page with ``next_cursor``."""
    load_spec(conn, spec)  # 404 for an unknown spec
    after = None if cursor is None else _decode_after(by, cursor)
    rows = accuracy_rows(conn, spec, by, limit=limit + 1, after=after)
    page, more = rows[:limit], len(rows) > limit
    next_cursor = encode_cursor(*_after(by, page[-1])) if more else None
    return AccuracyView(spec=spec, by=by, rows=page, next_cursor=next_cursor)


@router.get("/monitoring/{spec}/checks", response_model=Page[DataCheckView])
def get_checks(
    spec: str,
    check: str | None = None,
    limit: Annotated[int, Query(ge=1, le=LIST_MAX_LIMIT)] = LIST_DEFAULT_LIMIT,
    cursor: str | None = None,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> Page[DataCheckView]:
    """Check observations of the spec, newest first, optionally of one check name."""
    load_spec(conn, spec)
    where = ["spec = %s"]
    params: list[Any] = [spec]
    if check is not None:
        where.append("check_name = %s")
        params.append(check)
    if cursor is not None:
        (last_id,) = decode_cursor(cursor, 1)
        if type(last_id) is not int:
            raise HTTPException(status_code=422, detail="invalid cursor")
        where.append("id < %s")
        params.append(last_id)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT id, spec, check_name, key, value, as_of, details FROM monitoring.data_checks"
            f" WHERE {' AND '.join(where)} ORDER BY id DESC LIMIT %s",
            (*params, limit + 1),
        )
        rows = cur.fetchall()
    conn.rollback()
    page, more = rows[:limit], len(rows) > limit
    return Page[DataCheckView](
        items=[DataCheckView(**r) for r in page],
        next_cursor=encode_cursor(page[-1]["id"]) if more else None,
    )


@router.get("/monitoring/{spec}/alerts", response_model=Page[AlertView])
def get_alerts(
    spec: str,
    state: Literal["open", "resolved"] | None = None,
    limit: Annotated[int, Query(ge=1, le=LIST_MAX_LIMIT)] = LIST_DEFAULT_LIMIT,
    cursor: str | None = None,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> Page[AlertView]:
    """Alerts raised by per-spec checks of the spec, newest first.

    The monitor records the owning spec in the alert's details when it opens it; alerts of
    cross-spec checks (queues, heartbeats) carry none and are never listed here.
    """
    load_spec(conn, spec)
    where = ["details->>'spec' = %s"]
    params: list[Any] = [spec]
    if state is not None:
        where.append("state = %s")
        params.append(state)
    if cursor is not None:
        seen, rule, key = decode_cursor(cursor, 3)
        if not (isinstance(rule, str) and isinstance(key, str) and _is_ts(seen)):
            raise HTTPException(status_code=422, detail="invalid cursor")
        where.append("(first_seen, rule, key) < (%s::timestamptz, %s, %s)")
        params += [seen, rule, key]
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT rule, key, state, first_seen, last_seen, resolved_at, details"
            f" FROM monitoring.alerts WHERE {' AND '.join(where)}"
            " ORDER BY first_seen DESC, rule DESC, key DESC LIMIT %s",
            (*params, limit + 1),
        )
        rows = cur.fetchall()
    conn.rollback()
    page, more = rows[:limit], len(rows) > limit
    last = page[-1] if page else None
    return Page[AlertView](
        items=[AlertView(**r) for r in page],
        next_cursor=(
            encode_cursor(last["first_seen"].isoformat(), last["rule"], last["key"])
            if more and last
            else None
        ),
    )
