"""Read queries over the scored forecasts, shared by the API route and the console."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import psycopg
from psycopg.rows import dict_row

__all__ = ["AccuracyBy", "AccuracyRow", "accuracy_rows"]

AccuracyBy = Literal["h", "origin", "model_version"]

# accuracy_summary has grains h and origin; where a cell was scored more than once, its latest
# as_of counts there. It has no per-version grain, and wape cannot be re-aggregated from its
# rows, so that grain aggregates the cells directly, with the same latest-as_of rule.
_SUMMARY_SQL = (
    "SELECT model_version, h, origin, n, wape, mae, bias FROM monitoring.accuracy_summary"
    " WHERE spec = %s AND grain = %s{after} ORDER BY {order}{limit}"
)
_BY_VERSION_SQL = """
WITH latest AS (
  SELECT DISTINCT ON (origin, model_version, series_id, ds) model_version, y, yhat, abs_err
    FROM monitoring.accuracy WHERE spec = %s
   ORDER BY origin, model_version, series_id, ds, as_of DESC
)
SELECT model_version, NULL::int AS h, NULL::timestamptz AS origin, count(*) AS n,
       sum(abs_err) / NULLIF(sum(abs(y)), 0) AS wape, avg(abs_err) AS mae, avg(yhat - y) AS bias
  FROM latest GROUP BY model_version{after} ORDER BY model_version{limit}
"""
_ORDER = {"h": "model_version, h", "origin": "model_version, origin"}
# Keyset predicate resuming after the last row of a page, in the default (ascending) order.
_AFTER = {
    "h": " AND (model_version, h) > (%s, %s)",
    "origin": " AND (model_version, origin) > (%s, %s::timestamptz)",
    "model_version": " HAVING model_version > %s",
}


@dataclass(frozen=True)
class AccuracyRow:
    """Accuracy of one model version at one horizon, origin or overall.

    ``bias`` is mean(yhat - y), so a positive value means over-forecast; ``wape`` is None when
    the actuals sum to zero.
    """

    model_version: int
    h: int | None
    origin: datetime | None
    n: int
    wape: float | None
    mae: float
    bias: float


def accuracy_rows(
    conn: psycopg.Connection[Any],
    spec: str,
    by: AccuracyBy = "h",
    *,
    limit: int | None = None,
    newest_first: bool = False,
    after: tuple[Any, ...] | None = None,
) -> list[AccuracyRow]:
    """Accuracy of ``spec``'s scored forecasts by horizon, origin or model version.

    Args:
        conn: Any connection able to read ``monitoring`` (any row factory).
        spec: Spec name.
        by: The grouping.
        limit: At most this many rows (every grouping).
        newest_first: Order the ``origin`` grouping by origin descending instead of ascending.
        after: Keyset of the last row of the previous page: ``(model_version, h)``,
            ``(model_version, origin)`` or ``(model_version,)`` by grouping. Only valid with the
            default (ascending) order.

    Raises:
        ValueError: If ``after`` is combined with ``newest_first``.
    """
    if after is not None and newest_first:
        raise ValueError("after cannot be combined with newest_first")
    suffix = "" if limit is None else f" LIMIT {int(limit)}"
    cond = "" if after is None else _AFTER[by]
    extra: tuple[Any, ...] = () if after is None else after
    if by == "model_version":
        sql = _BY_VERSION_SQL.format(after=cond, limit=suffix)
        params: tuple[Any, ...] = (spec, *extra)
    else:
        order = _ORDER[by]
        if by == "origin" and newest_first:
            order = "origin DESC, model_version"
        sql = _SUMMARY_SQL.format(order=order, limit=suffix, after=cond)
        params = (spec, by, *extra)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return [AccuracyRow(**row) for row in cur.fetchall()]
