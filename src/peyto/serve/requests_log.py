"""The ``forecast.online_requests`` log (serve_role has INSERT on it and nothing else)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import psycopg

from peyto.serve.forecast import OnlineForecast

__all__ = ["RequestLog", "postgres_request_log", "response_json"]

RequestLog = Callable[[OnlineForecast, tuple[str, ...]], None]
CONNECT_TIMEOUT_S = 3

_INSERT = (
    "INSERT INTO forecast.online_requests"
    " (spec, origin, model_version, series_ids, overrides, response)"
    " VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb)"
)


def response_json(result: OnlineForecast) -> dict[str, Any]:
    """The JSON-able answer: rows and the facts that identify it."""
    return {
        "spec_version": result.spec_version,
        "as_of": result.as_of.isoformat(),
        "window_end": result.window_end.isoformat(),
        "stale": result.stale,
        "rows": [
            {
                "series_id": r.series_id,
                "ds": r.ds.isoformat(),
                "h": r.h,
                "mean": r.mean,
                "quantiles": dict(r.quantiles),
            }
            for r in result.rows
        ],
    }


def postgres_request_log(dsn: str) -> RequestLog:
    """A log writer that inserts one row per answered request.

    The INSERT has no RETURNING: serve_role cannot SELECT from the table.
    """

    def log(result: OnlineForecast, series: tuple[str, ...]) -> None:
        with psycopg.connect(dsn, connect_timeout=CONNECT_TIMEOUT_S) as conn:
            conn.execute(
                _INSERT,
                (
                    result.spec,
                    result.origin,
                    result.model_version,
                    list(series),
                    json.dumps({k: dict(v) for k, v in result.overrides.items()}),
                    json.dumps(response_json(result)),
                ),
            )

    return log
