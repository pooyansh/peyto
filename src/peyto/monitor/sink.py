"""Where monitoring results go: the ``MetricsSink`` protocol, Postgres and in-memory sinks."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import astuple, dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

import psycopg
import pyarrow as pa
from psycopg.types.json import Jsonb

__all__ = [
    "ACCURACY_COLUMNS",
    "DataCheck",
    "InMemorySink",
    "MetricsSink",
    "OriginSkill",
    "PostgresSink",
]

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
_ORIGIN_SKILL_SQL = (
    "INSERT INTO monitoring.origin_skill (spec, origin, model_version, as_of, skill,"
    " matured_cells, total_cells, fully_matured, job_id)"
    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING"
)
_CHECK_SQL = (
    "INSERT INTO monitoring.data_checks (spec, check_name, key, value, as_of, details)"
    " VALUES (%s, %s, %s, %s, %s, %s)"
)
_HEARTBEAT_SQL = (
    "INSERT INTO monitoring.heartbeats (component, at, details) VALUES (%s, now(), %s)"
    " ON CONFLICT (component) DO UPDATE SET at = EXCLUDED.at, details = EXCLUDED.details"
)


@dataclass(frozen=True)
class OriginSkill:
    """One ``monitoring.origin_skill`` row: a model version's skill on one origin at ``as_of``.

    ``fully_matured`` is true when every cell of the origin (all series, all horizons) had
    matured at ``as_of``; ``skill`` is None when it cannot be computed (no benchmark, no
    actuals).
    """

    spec: str
    origin: datetime
    model_version: int
    as_of: datetime
    skill: float | None
    matured_cells: int
    total_cells: int
    fully_matured: bool
    job_id: str


@dataclass(frozen=True)
class DataCheck:
    """One ``monitoring.data_checks`` row: an observation of a check at ``as_of``."""

    spec: str
    check: str
    as_of: datetime
    key: str = ""
    value: float | None = None
    details: Mapping[str, Any] = field(default_factory=dict)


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

    def write_origin_skills(self, rows: Sequence[OriginSkill]) -> None:
        """Append per-origin skill rows; ones whose ``(spec, origin, model_version, as_of)``
        exists are skipped."""
        ...

    def write_data_checks(self, checks: Sequence[DataCheck]) -> None:
        """Record data-check observations, all in one round trip."""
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
        connect: Factory returning a new connection; each write is one transaction.
        batch_rows: Rows per COPY batch.
        reuse_connection: Keep one connection open (reopened when closed) instead of connecting
            for every write. For a sink used by one thread only (the monitor loop's, which
            writes a cycle's data checks and the heartbeat on the same connection); the
            claim loop's sink must not share it.
    """

    def __init__(
        self,
        connect: Callable[[], psycopg.Connection[Any]],
        *,
        batch_rows: int = DEFAULT_BATCH_ROWS,
        reuse_connection: bool = False,
    ) -> None:
        self._connect = connect
        self._batch_rows = batch_rows
        self._reuse = reuse_connection
        self._kept: psycopg.Connection[Any] | None = None

    @contextlib.contextmanager
    def _session(self) -> Iterator[psycopg.Connection[Any]]:
        if not self._reuse:
            with self._connect() as conn:
                yield conn
            return
        if self._kept is None or self._kept.closed:
            self._kept = self._connect()
        yield self._kept

    def close(self) -> None:
        """Close the kept connection, if any."""
        if self._kept is not None:
            self._kept.close()
            self._kept = None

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

    def write_origin_skills(self, rows: Sequence[OriginSkill]) -> None:
        if not rows:
            return
        with self._connect() as conn, conn.cursor() as cur:
            cur.executemany(_ORIGIN_SKILL_SQL, [astuple(r) for r in rows])

    def write_data_checks(self, checks: Sequence[DataCheck]) -> None:
        if not checks:
            return
        params = [
            (c.spec, c.check, c.key, c.value, c.as_of, Jsonb(dict(c.details))) for c in checks
        ]
        with self._session() as conn, conn.cursor() as cur:
            cur.executemany(_CHECK_SQL, params)

    def heartbeat(self, component: str, details: Mapping[str, Any] | None = None) -> None:
        with self._session() as conn:
            conn.execute(_HEARTBEAT_SQL, (component, Jsonb(dict(details or {}))))


class InMemorySink:
    """Test double with the same semantics as ``PostgresSink``."""

    def __init__(self) -> None:
        self.accuracy: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.origin_skills: dict[tuple[Any, ...], OriginSkill] = {}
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

    def write_origin_skills(self, rows: Sequence[OriginSkill]) -> None:
        for r in rows:
            self.origin_skills.setdefault((r.spec, r.origin, r.model_version, r.as_of), r)

    def write_data_checks(self, checks: Sequence[DataCheck]) -> None:
        for c in checks:
            self.data_checks.append(
                {
                    "spec": c.spec,
                    "check": c.check,
                    "key": c.key,
                    "value": c.value,
                    "as_of": c.as_of,
                    "details": dict(c.details),
                }
            )

    def heartbeat(self, component: str, details: Mapping[str, Any] | None = None) -> None:
        self.heartbeats[component] = {"details": dict(details or {})}
