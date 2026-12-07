"""Postgres adapter for FeatureSource (features.observations on the feature-store DB)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import psycopg
import pyarrow as pa

from peyto.features.port import OBSERVATION_SCHEMA

__all__ = ["PostgresFeatureSource", "load_observations"]

_HISTORY_SQL = """
SELECT DISTINCT ON (series_id, ds) series_id, ds, y
FROM features.observations
WHERE dataset = %s AND ds <= %s AND (%s::timestamptz IS NULL OR ds >= %s)
  AND loaded_at <= %s{series_clause}
ORDER BY series_id, ds, loaded_at DESC
"""
_SERIES_SQL = """
SELECT DISTINCT series_id FROM features.observations
WHERE dataset = %s AND loaded_at <= %s ORDER BY series_id
"""
_INSERT_SQL = (
    "INSERT INTO features.observations (dataset, series_id, ds, y, loaded_at) "
    "VALUES (%s, %s, %s, %s, %s)"
)


class PostgresFeatureSource:
    """Point-in-time reads from features.observations."""

    def __init__(self, conn: psycopg.Connection[Any]) -> None:
        self._conn = conn

    def history(
        self,
        dataset: str,
        *,
        start: datetime | None,
        end: datetime,
        as_of: datetime,
        series: Sequence[str] | None = None,
    ) -> pa.Table:
        """See FeatureSource.history."""
        params: list[Any] = [dataset, end, start, start, as_of]
        clause = ""
        if series is not None:
            clause = " AND series_id = ANY(%s)"
            params.append(list(series))
        with self._conn.cursor() as cur:
            cur.execute(_HISTORY_SQL.format(series_clause=clause), params)
            rows = cur.fetchall()
        if not rows:
            return OBSERVATION_SCHEMA.empty_table()
        return pa.table(
            {
                "series_id": [r[0] for r in rows],
                "ds": [r[1] for r in rows],
                "y": [r[2] for r in rows],
            },
            schema=OBSERVATION_SCHEMA,
        )

    def series(self, dataset: str, *, as_of: datetime) -> tuple[str, ...]:
        """See FeatureSource.series."""
        with self._conn.cursor() as cur:
            cur.execute(_SERIES_SQL, (dataset, as_of))
            return tuple(r[0] for r in cur.fetchall())


def load_observations(
    conn: psycopg.Connection[Any],
    dataset: str,
    table: pa.Table,
    *,
    loaded_at: datetime | None = None,
) -> int:
    """Insert observations (series_id, ds, y) as new rows.

    Args:
        conn: Connection with INSERT on features.observations.
        dataset: Dataset name (spec.data.target.feature_view).
        table: Observations with columns series_id, ds, y.
        loaded_at: Load timestamp; defaults to now (UTC).

    Returns:
        Number of rows inserted.
    """
    stamp = loaded_at or datetime.now(UTC)
    rows = [
        (dataset, sid, ds, y, stamp)
        for sid, ds, y in zip(
            table.column("series_id").to_pylist(),
            table.column("ds").to_pylist(),
            table.column("y").to_pylist(),
            strict=True,
        )
    ]
    with conn.cursor() as cur:
        cur.executemany(_INSERT_SQL, rows)
    return len(rows)
