"""Monitoring reads: forecast accuracy by horizon, origin or model version."""

from __future__ import annotations

from typing import Any

import psycopg
from fastapi import APIRouter, Depends
from pydantic import BaseModel

from peyto.api._specs_access import load_spec
from peyto.api.deps import VIEWER, Principal, get_conn, require_role
from peyto.monitor.queries import AccuracyBy, AccuracyRow, accuracy_rows

__all__ = ["router"]

router = APIRouter()


class AccuracyView(BaseModel):
    """Scored accuracy of a spec, grouped by ``by``."""

    spec: str
    by: AccuracyBy
    rows: list[AccuracyRow]


@router.get("/monitoring/{spec}/accuracy", response_model=AccuracyView)
def get_accuracy(
    spec: str,
    by: AccuracyBy = "h",
    _: Principal = Depends(require_role(VIEWER)),
    conn: psycopg.Connection[Any] = Depends(get_conn),
) -> AccuracyView:
    """Accuracy of the spec's scored forecasts by horizon (default), origin or model version."""
    load_spec(conn, spec)  # 404 for an unknown spec
    return AccuracyView(spec=spec, by=by, rows=accuracy_rows(conn, spec, by))
