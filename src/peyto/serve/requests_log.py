"""The ``forecast.online_requests`` log (serve_role has INSERT on it and nothing else)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from psycopg_pool import ConnectionPool

__all__ = ["RequestLog", "RequestRecord", "postgres_request_log"]

_INSERT = (
    "INSERT INTO forecast.online_requests"
    " (spec, origin, model_version, series_ids, response)"
    " VALUES (%s, %s, %s, %s, %s::jsonb)"
)


@dataclass(frozen=True)
class RequestRecord:
    """One answered request.

    Attributes:
        spec: Spec name.
        origin: Origin the answer was made at.
        model_version: The model version that produced it.
        series: The requested series ids.
        response: The JSON-able response body, as sent.
        target: The target time the caller asked for, if any. The table has no column for it,
            so the stored JSON gets a ``target`` key next to the response.
    """

    spec: str
    origin: datetime
    model_version: int
    series: tuple[str, ...]
    response: dict[str, Any]
    target: datetime | None = None


RequestLog = Callable[[RequestRecord], None]


def postgres_request_log(pool: ConnectionPool[Any]) -> RequestLog:
    """A log writer that inserts one row per answered request, through the pool.

    The INSERT has no RETURNING: serve_role cannot SELECT from the table.
    """

    def log(record: RequestRecord) -> None:
        stored = record.response
        if record.target is not None:
            stored = {**stored, "target": record.target.isoformat()}
        with pool.connection() as conn:
            conn.execute(
                _INSERT,
                (
                    record.spec,
                    record.origin,
                    record.model_version,
                    list(record.series),
                    json.dumps(stored),
                ),
            )

    return log
