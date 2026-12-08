"""Postgres adapter for FeatureSource (features.observations on the feature-store DB)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, TypeVar

import psycopg
import pyarrow as pa

from peyto.features.keys import target_key
from peyto.features.port import observation_table

__all__ = ["PostgresFeatureSource", "load_feast_observations", "load_observations"]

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


_FEAST_INSERT_SQL = (
    "INSERT INTO features.target_values (entity_id, target_ts, y, event_timestamp)"
    " VALUES (%s, %s, %s, %s)"
)

_T = TypeVar("_T")


class PostgresFeatureSource:
    """Point-in-time reads from features.observations.

    Built from either a fixed connection (used as is) or a ``connect`` factory. With a factory
    the connection is opened lazily, reopened when it is closed, and a read that fails with
    ``OperationalError`` is retried once on a fresh connection.
    """

    def __init__(
        self,
        conn: psycopg.Connection[Any] | None = None,
        *,
        connect: Callable[[], psycopg.Connection[Any]] | None = None,
    ) -> None:
        if (conn is None) == (connect is None):
            raise ValueError("pass exactly one of conn and connect")
        self._conn = conn
        self._connect = connect

    def _connection(self) -> psycopg.Connection[Any]:
        if self._conn is None or (self._connect is not None and self._conn.closed):
            assert self._connect is not None
            self._conn = self._connect()
        return self._conn

    def _read(self, run: Callable[[psycopg.Connection[Any]], _T]) -> _T:
        try:
            return run(self._connection())
        except psycopg.OperationalError:
            if self._connect is None:
                raise
            if self._conn is not None:
                self._conn.close()
            self._conn = None
            return run(self._connection())

    def history(
        self,
        dataset: str,
        *,
        start: datetime | None,
        end: datetime,
        as_of: datetime,
        series: Sequence[str] | None = None,
        periods: Sequence[datetime] | None = None,
    ) -> pa.Table:
        """See FeatureSource.history (``periods`` is ignored: this adapter scans)."""
        params: list[Any] = [dataset, end, start, start, as_of]
        clause = ""
        if series is not None:
            clause = " AND series_id = ANY(%s)"
            params.append(list(series))
        sql = _HISTORY_SQL.format(series_clause=clause)

        def fetch(conn: psycopg.Connection[Any]) -> list[tuple[Any, ...]]:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchall()

        rows = self._read(fetch)
        series_id, ds, y = zip(*rows, strict=True) if rows else ((), (), ())
        return observation_table(series_id, ds, y)

    def series(self, dataset: str, *, as_of: datetime) -> tuple[str, ...]:
        """See FeatureSource.series."""

        def fetch(conn: psycopg.Connection[Any]) -> tuple[str, ...]:
            with conn.cursor() as cur:
                cur.execute(_SERIES_SQL, (dataset, as_of))
                return tuple(r[0] for r in cur.fetchall())

        return self._read(fetch)

    def materialize(
        self,
        end: datetime,
        *,
        windows: Mapping[str, int] | None = None,
        since: Mapping[str, datetime] | None = None,
    ) -> Mapping[str, Any]:
        """See FeatureSource.materialize: nothing to do for a plain source."""
        return {"materialize": "noop: plain feature source"}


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


def load_feast_observations(
    conn: psycopg.Connection[Any], table: pa.Table, loaded_at: datetime
) -> int:
    """Insert observations (series_id, ds, y) into the Feast offline table as new rows.

    ``event_timestamp`` is the knowledge time (``loaded_at``) and ``target_ts`` the period start
    as the ISO-8601 UTC join key (see :func:`peyto.features.keys.target_key`).

    Contract with materialization: ``FeastFeatureSource.materialize`` re-reads a window that
    starts ``PEYTO_MATERIALIZE_OVERLAP`` (default 1 h) before the last materialized end, so
    ``loaded_at`` must not be older than the commit time minus that overlap. A row committed
    later than that with an older ``event_timestamp`` is never put online (offline reads still
    see it).

    Args:
        conn: Connection with INSERT on features.target_values.
        table: Observations with columns series_id, ds, y.
        loaded_at: When the values became known.

    Returns:
        Number of rows inserted.
    """
    sids: list[Any] = table.column("series_id").to_pylist()
    stamps: list[Any] = table.column("ds").to_pylist()
    values: list[Any] = table.column("y").to_pylist()
    rows = [
        (sid, target_key(ds), y, loaded_at) for sid, ds, y in zip(sids, stamps, values, strict=True)
    ]
    with conn.cursor() as cur:
        cur.executemany(_FEAST_INSERT_SQL, rows)
    return len(rows)
