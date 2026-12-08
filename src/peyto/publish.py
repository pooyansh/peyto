"""Publishing official forecasts: thin typed wrappers over the fenced SQL functions.

``030_publish.sql`` owns the protocol; this module only shuttles parameters. Worker
protocol: claim -> LeaseKeeper -> create_staging -> insert_staged -> STOP the keeper
-> publish. Heartbeats must have ceased before a publish, so a lost lease can never
be masked by a late beat. Never discard after publish starts: ``discard_staging``
is for spent attempts, and published rows are never in ``forecast_stage``.

Role split: ``register_spec``/``ensure_partitions`` run as api_role; staging and
publish run as inf_role through SECURITY DEFINER functions — workers hold no DDL
or published-data write rights. Uniqueness comes from the ``forecast.published``
ledger: one official forecast per (spec, origin).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Literal, cast

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from peyto.jobqueue.client import Lease, LeaseLost

__all__ = [
    "FORECAST_COLUMNS",
    "PublishResult",
    "create_staging",
    "discard_staging",
    "ensure_partitions",
    "insert_adhoc",
    "insert_staged",
    "publish",
    "register_spec",
]

PublishResult = Literal["published", "lease_lost", "already_published", "spec_not_registered"]

# Defence in depth: the name is interpolated into SQL, so it must look exactly like
# core.stage_name's output before the connection is touched at all.
_STAGE_TABLE = re.compile(r"^forecast_stage\.stage_[0-9a-f]{32}_a\d+$")

FORECAST_COLUMNS = (
    "spec",
    "origin",
    "job_id",
    "attempt",
    "model_version",
    "series_id",
    "ds",
    "h",
    "yhat",
    "q10",
    "q50",
    "q90",
)


def _scalar(conn: psycopg.Connection[Any], query: str, params: tuple[Any, ...]) -> Any:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(query, params)
        row = cur.fetchone()
    assert row is not None
    return next(iter(row.values()))


def register_spec(
    conn: psycopg.Connection[Any], spec: str, granularity: Literal["day", "month"]
) -> str:
    """api_role: register a spec's LIST partition; returns its table name. Idempotent.

    ``granularity`` is the API's decision from the spec's grid: 'day' for sub-daily
    grids, 'month' for daily and coarser.
    """
    return str(_scalar(conn, "SELECT core.register_spec_partition(%s, %s)", (spec, granularity)))


def ensure_partitions(
    conn: psycopg.Connection[Any], spec: str, start: datetime, end: datetime
) -> int:
    """api_role: origin range partitions covering [start, end). Idempotent.

    Returns the number of partitions covering the range (created or already present).
    """
    return int(
        _scalar(conn, "SELECT core.ensure_origin_partitions(%s, %s, %s)", (spec, start, end))
    )


def create_staging(conn: psycopg.Connection[Any], lease: Lease) -> str | None:
    """inf_role: this attempt's staging table name, or None = lease lost / not official predict.

    First step after claim, with a LeaseKeeper holding the lease. The table's CHECK
    pins spec/origin/job_id/attempt to the claimed job; only this attempt may write it.
    """
    value = _scalar(
        conn,
        "SELECT core.create_staging(%s, %s, %s)",
        (lease.job.id, lease.worker_id, lease.attempt),
    )
    return None if value is None else str(value)


def publish(conn: psycopg.Connection[Any], lease: Lease, *, strict: bool = False) -> PublishResult:
    """inf_role: fenced publish + finish in one transaction. Stop the keeper first.

    'published' finishes the job SUCCEEDED; 'already_published' and
    'spec_not_registered' finish it FAILED. 'lease_lost' means the token no longer
    matches: stop working — the job stays with whoever holds it now.

    Raises:
        LeaseLost: If the result is 'lease_lost' and ``strict`` is set.
    """
    result = cast(
        PublishResult,
        _scalar(
            conn,
            "SELECT core.publish_forecast(%s, %s, %s)",
            (lease.job.id, lease.worker_id, lease.attempt),
        ),
    )
    if strict and result == "lease_lost":
        raise LeaseLost(f"publish refused: job={lease.job.id} attempt={lease.attempt}")
    return result


def discard_staging(conn: psycopg.Connection[Any], lease: Lease) -> bool:
    """inf_role: drop an attempt's staging table. False = refused (live attempt, other worker).

    For spent attempts only — never once publish has started. After a successful
    publish it is a True no-op: the table is already gone, and published rows were
    never in ``forecast_stage``.
    """
    return bool(
        _scalar(
            conn,
            "SELECT core.discard_staging(%s, %s, %s)",
            (lease.job.id, lease.worker_id, lease.attempt),
        )
    )


def insert_staged(
    conn: psycopg.Connection[Any], table: str, rows: Sequence[Mapping[str, Any]]
) -> int:
    """inf_role: parameterised multi-row INSERT into a staging table; returns rowcount.

    ``table`` must be the qualified name ``create_staging`` returned
    (``forecast_stage.stage_<32 hex>_a<int>``); anything else raises ValueError before
    any SQL runs. Each row must carry all twelve forecast columns; the table's CHECK
    rejects rows that don't match the claimed job. Empty ``rows`` is a no-op (0).
    """
    if _STAGE_TABLE.fullmatch(table) is None:
        raise ValueError(f"not a staging table name: {table!r}")
    if not rows:
        return 0
    schema, name = table.split(".", 1)
    columns = sql.SQL(", ").join(sql.Identifier(c) for c in FORECAST_COLUMNS)
    one_row = sql.SQL("({})").format(
        sql.SQL(", ").join([sql.Placeholder()] * len(FORECAST_COLUMNS))
    )
    values = sql.SQL(", ").join([one_row] * len(rows))
    stmt = sql.SQL("INSERT INTO {}.{} ({}) VALUES {}").format(
        sql.Identifier(schema), sql.Identifier(name), columns, values
    )
    params = [row[c] for row in rows for c in FORECAST_COLUMNS]
    with conn.cursor() as cur:
        cur.execute(stmt, params)
        return cur.rowcount


def insert_adhoc(
    conn: psycopg.Connection[Any], purpose: str, rows: Sequence[Mapping[str, Any]]
) -> int:
    """inf_role: store non-official forecast rows in ``forecast.adhoc_forecasts`` atomically.

    Each row must carry the :data:`FORECAST_COLUMNS`; ``purpose`` is added to every row.
    Returns the number of rows inserted.
    """
    columns = ("purpose", *FORECAST_COLUMNS)
    stmt = sql.SQL("INSERT INTO forecast.adhoc_forecasts ({}) VALUES ({})").format(
        sql.SQL(", ").join(sql.Identifier(c) for c in columns),
        sql.SQL(", ").join([sql.Placeholder()] * len(columns)),
    )
    params = [(purpose, *(row[c] for c in FORECAST_COLUMNS)) for row in rows]
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(stmt, params)
    return len(params)
