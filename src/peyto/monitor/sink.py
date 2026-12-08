"""Where monitoring results go: the ``MetricsSink`` protocol, Postgres and in-memory sinks."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

import psycopg
import pyarrow as pa
from psycopg.types.json import Jsonb

__all__ = ["ACCURACY_COLUMNS", "InMemorySink", "MetricsSink", "PostgresSink"]

ACCURACY_COLUMNS = (
    "spec",
    "origin",
    "model_version",
    "series_id",
    "ds",
    "h",
    "y",
    "yhat",
    "abs_err",
    "as_of",
    "job_id",
)
_KEY_COLUMNS = ("spec", "origin", "model_version", "series_id", "ds", "as_of")
DEFAULT_BATCH_ROWS = 10_000

_COLS = ", ".join(ACCURACY_COLUMNS)
_TEMP_DDL = (
    "CREATE TEMP TABLE accuracy_batch (LIKE monitoring.accuracy INCLUDING DEFAULTS) ON COMMIT DROP"
)
_COPY = f"COPY accuracy_batch ({_COLS}) FROM STDIN"
_MERGE = (
    f"INSERT INTO monitoring.accuracy ({_COLS}) SELECT {_COLS} FROM accuracy_batch"
    " ON CONFLICT DO NOTHING"
)
_CHECK_SQL = (
    "INSERT INTO monitoring.data_checks (spec, check_name, key, value, as_of, details)"
    " VALUES (%s, %s, %s, %s, %s, %s)"
)
_HEARTBEAT_SQL = (
    "INSERT INTO monitoring.heartbeats (component, at, details) VALUES (%s, now(), %s)"
    " ON CONFLICT (component) DO UPDATE SET at = EXCLUDED.at, details = EXCLUDED.details"
)


@runtime_checkable
class MetricsSink(Protocol):
    """Destination for monitoring output."""

    def write_accuracy(self, rows: pa.Table) -> int:
        """Append scored cells (columns ``ACCURACY_COLUMNS``); rows whose key
        ``(spec, origin, model_version, series_id, ds, as_of)`` already exists are skipped.

        Returns:
            The number of rows newly written.
        """
        ...

    def write_data_check(
        self,
        spec: str,
        check: str,
        as_of: datetime,
        *,
        key: str = "",
        value: float | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        """Record one data-check observation."""
        ...

    def heartbeat(self, component: str, details: Mapping[str, Any] | None = None) -> None:
        """Upsert the liveness row of ``component`` (``at`` = now)."""
        ...


def _validated(rows: pa.Table) -> pa.Table:
    missing = [c for c in ACCURACY_COLUMNS if c not in rows.column_names]
    if missing:
        raise ValueError(f"accuracy rows lack columns: {missing}")
    return rows.select(list(ACCURACY_COLUMNS))


def _batches(rows: pa.Table, size: int) -> Iterator[Iterator[tuple[Any, ...]]]:
    for start in range(0, rows.num_rows, size):
        chunk = rows.slice(start, size)
        columns = [chunk[c].to_pylist() for c in ACCURACY_COLUMNS]
        yield zip(*columns, strict=True)


class PostgresSink:
    """``MetricsSink`` over Postgres (connect as ``monitor_role``).

    Args:
        connect: Factory returning a new connection; each call is one transaction.
        batch_rows: Rows per COPY batch.
    """

    def __init__(
        self,
        connect: Callable[[], psycopg.Connection[Any]],
        *,
        batch_rows: int = DEFAULT_BATCH_ROWS,
    ) -> None:
        self._connect = connect
        self._batch_rows = batch_rows

    def write_accuracy(self, rows: pa.Table) -> int:
        """COPY into a temp table, then ``INSERT ... ON CONFLICT DO NOTHING``, per batch."""
        table = _validated(rows)
        written = 0
        with self._connect() as conn, conn.transaction():
            for batch in _batches(table, self._batch_rows):
                with conn.cursor() as cur:
                    cur.execute(_TEMP_DDL)
                    with cur.copy(_COPY) as copy:
                        for row in batch:
                            copy.write_row(row)
                    cur.execute(_MERGE)
                    written += max(cur.rowcount, 0)
                    cur.execute("DROP TABLE accuracy_batch")
        return written

    def write_data_check(
        self,
        spec: str,
        check: str,
        as_of: datetime,
        *,
        key: str = "",
        value: float | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(_CHECK_SQL, (spec, check, key, value, as_of, Jsonb(dict(details or {}))))

    def heartbeat(self, component: str, details: Mapping[str, Any] | None = None) -> None:
        with self._connect() as conn:
            conn.execute(_HEARTBEAT_SQL, (component, Jsonb(dict(details or {}))))


class InMemorySink:
    """Test double with the same semantics as ``PostgresSink``."""

    def __init__(self) -> None:
        self.accuracy: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.data_checks: list[dict[str, Any]] = []
        self.heartbeats: dict[str, dict[str, Any]] = {}

    def write_accuracy(self, rows: pa.Table) -> int:
        table = _validated(rows)
        written = 0
        for record in table.to_pylist():
            key = tuple(record[c] for c in _KEY_COLUMNS)
            if key not in self.accuracy:
                self.accuracy[key] = record
                written += 1
        return written

    def write_data_check(
        self,
        spec: str,
        check: str,
        as_of: datetime,
        *,
        key: str = "",
        value: float | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.data_checks.append(
            {
                "spec": spec,
                "check": check,
                "key": key,
                "value": value,
                "as_of": as_of,
                "details": dict(details or {}),
            }
        )

    def heartbeat(self, component: str, details: Mapping[str, Any] | None = None) -> None:
        self.heartbeats[component] = {"details": dict(details or {})}
