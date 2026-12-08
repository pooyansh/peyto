"""Monitoring reads: forecast accuracy by horizon, origin or model version."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

import psycopg
from fastapi import APIRouter, Depends
from psycopg.rows import dict_row
from pydantic import BaseModel

from peyto.api._specs_access import load_spec
from peyto.api.deps import VIEWER, Principal, get_conn, require_role

__all__ = ["router"]

router = APIRouter()

By = Literal["h", "origin", "model_version"]

_SUMMARY_SQL = (
    "SELECT model_version, h, origin, n, wape, mae, bias FROM monitoring.accuracy_summary"
    " WHERE spec = %s AND grain = %s ORDER BY model_version, h, origin"
)
# The summary view has no per-version grain, and wape cannot be re-aggregated from its rows:
# aggregate the cells directly (where a cell was scored more than once, its latest as_of counts).
_BY_VERSION_SQL = """
WITH latest AS (
  SELECT DISTINCT ON (origin, model_version, series_id, ds) model_version, y, yhat, abs_err
    FROM monitoring.accuracy WHERE spec = %s
   ORDER BY origin, model_version, series_id, ds, as_of DESC
)
SELECT model_version, NULL::int AS h, NULL::timestamptz AS origin, count(*) AS n,
       sum(abs_err) / NULLIF(sum(abs(y)), 0) AS wape, avg(abs_err) AS mae, avg(yhat - y) AS bias
  FROM latest GROUP BY model_version ORDER BY model_version
"""


class AccuracyRow(BaseModel):
    """Accuracy of one model version at one horizon, origin or overall.

    ``bias`` is mean(yhat - y), so a positive value means over-forecast; ``wape`` is None when
    the actuals sum to zero.
    """

    model_version: int
    h: int | None = None
    origin: datetime | None = None
    n: int
    wape: float | None
    mae: float
    bias: float


class AccuracyView(BaseModel):
    """Scored accuracy of a spec, grouped by ``by``."""

    spec: str
    by: By
    rows: list[AccuracyRow]


@router.get("/monitoring/{spec}/accuracy", response_model=AccuracyView)
def get_accuracy(
    spec: str,
    by: By = "h",
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> AccuracyView:
    """Accuracy of the spec's scored forecasts by horizon (default), origin or model version."""
    load_spec(conn, spec)  # 404 for an unknown spec
    sql, params = (
        (_BY_VERSION_SQL, (spec,)) if by == "model_version" else (_SUMMARY_SQL, (spec, by))
    )
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        rows = [AccuracyRow(**r) for r in cur.fetchall()]
    return AccuracyView(spec=spec, by=by, rows=rows)
