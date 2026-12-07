"""Published forecast reads."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query
from psycopg.rows import dict_row
from pydantic import AwareDatetime, BaseModel

from peyto.api._specs_access import decode_forecast_cursor, encode_cursor
from peyto.api.deps import VIEWER, Principal, get_conn, require_role

__all__ = ["router"]

router = APIRouter()

DEFAULT_LIMIT = 100
MAX_LIMIT = 1000


class ForecastPage(BaseModel):
    """One page of the published forecast of a (spec, origin).

    Rows carry the stored columns as-is (yhat and whichever quantile columns the table
    has); the API does not name quantiles.
    """

    spec: str
    origin: datetime
    job_id: UUID
    model_version: int
    n_rows: int
    published_at: datetime
    items: list[dict[str, Any]]
    next_cursor: str | None = None


@router.get("/forecasts", response_model=ForecastPage)
def get_forecasts(
    spec: str,
    origin: AwareDatetime,
    series_id: str | None = None,
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    cursor: str | None = None,
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> ForecastPage:
    """Rows of the published forecast of one spec and origin, ordered by series and horizon."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT spec, origin, job_id, model_version, n_rows, published_at"
            " FROM forecast.published WHERE spec = %s AND origin = %s",
            (spec, origin),
        )
        pub = cur.fetchone()
        if pub is None:
            raise HTTPException(status_code=404, detail="no forecast published for that origin")
        where = ["spec = %s", "origin = %s"]
        params: list[Any] = [spec, origin]
        if series_id is not None:
            where.append("series_id = %s")
            params.append(series_id)
        if cursor is not None:
            last_series, last_h = decode_forecast_cursor(cursor)
            where.append("(series_id, h) > (%s, %s)")
            params += [last_series, last_h]
        cur.execute(
            f"SELECT * FROM forecast.forecasts WHERE {' AND '.join(where)}"
            " ORDER BY series_id, h LIMIT %s",
            (*params, limit + 1),
        )
        rows = cur.fetchall()
    page, more = rows[:limit], len(rows) > limit
    next_cursor = encode_cursor(page[-1]["series_id"], page[-1]["h"]) if more else None
    return ForecastPage(**pub, items=page, next_cursor=next_cursor)
