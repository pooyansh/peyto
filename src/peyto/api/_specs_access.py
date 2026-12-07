"""Private helpers shared by the chain, run and job routes: spec, grid and origin access."""

from __future__ import annotations

import base64
import binascii
import json
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfoNotFoundError

import psycopg
from fastapi import HTTPException

from peyto.api.deps import Principal
from peyto.specs.calendars import PostgresCalendarSource
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecNotFound, SpecStore, SpecVersion
from peyto.timegrid import GridError, TimeGrid, build_grid, last_complete, to_utc

__all__ = [
    "decode_cursor",
    "decode_forecast_cursor",
    "decode_jobs_cursor",
    "encode_cursor",
    "ensure_origin_partition",
    "load_spec",
    "period_end",
    "require_any",
    "resolve_origin",
    "spec_grid",
]

_EPSILON = timedelta(microseconds=1)


def require_any(principal: Principal, roles: tuple[str, ...]) -> None:
    """Raise 403 unless the principal is admin or holds one of ``roles``."""
    if not principal.has_any(roles):
        raise HTTPException(
            status_code=403, detail=f"requires one of the roles: {', '.join(roles)}"
        )


def load_spec(
    conn: psycopg.Connection[Any], name: str, version: int | None = None
) -> tuple[SpecVersion, ForecastSpec]:
    """Load a stored spec version (latest by default); 404 when unknown."""
    try:
        stored = SpecStore().get(conn, name, version)
    except SpecNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return stored, stored.to_spec()


def spec_grid(conn: psycopg.Connection[Any], spec: ForecastSpec) -> TimeGrid:
    """The spec's time grid, with named calendars read from Postgres; 422 if it cannot be built."""
    try:
        return build_grid(spec.time.grid, spec.time.timezone, PostgresCalendarSource(conn))
    except (GridError, ValueError, ZoneInfoNotFoundError) as exc:
        # ZoneInfoNotFoundError is a KeyError; ValueError covers bad zone keys and grid params.
        raise HTTPException(status_code=422, detail=f"cannot build grid: {exc}") from exc


def period_end(grid: TimeGrid, origin: datetime) -> datetime:
    """End of the period starting at ``origin`` (which must be a period start)."""
    return grid.periods(origin, origin + _EPSILON)[0].end


def resolve_origin(
    grid: TimeGrid, data_lag: timedelta, origin: datetime | None, now: datetime
) -> datetime:
    """A submitted origin (validated as a period start) or the latest complete period at ``now``.

    Raises:
        HTTPException: 422 when the origin is naive or not a period start of the grid.
    """
    if origin is None:
        try:
            return last_complete(grid, now, data_lag).start
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        resolved = to_utc(origin)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    hit = grid.periods(resolved, resolved + _EPSILON)
    if not hit or hit[0].start != resolved:
        raise HTTPException(
            status_code=422, detail=f"{resolved.isoformat()} is not a period start of the grid"
        )
    return resolved


def ensure_origin_partition(
    conn: psycopg.Connection[Any], spec_name: str, origin: datetime
) -> None:
    """Create the forecast partition holding ``origin`` so the publish cannot miss it."""
    conn.execute(
        "SELECT core.ensure_origin_partitions(%s, %s, %s)", (spec_name, origin, origin + _EPSILON)
    )


def encode_cursor(*parts: Any) -> str:
    """Opaque keyset cursor from JSON-able parts."""
    raw = json.dumps(list(parts), default=str).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_cursor(cursor: str, size: int) -> list[Any]:
    """Parts of a cursor made by :func:`encode_cursor`; 422 if it is malformed."""
    try:
        parts = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")))
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail="invalid cursor") from exc
    if not isinstance(parts, list) or len(parts) != size:
        raise HTTPException(status_code=422, detail="invalid cursor")
    return parts


def decode_jobs_cursor(cursor: str) -> tuple[datetime, UUID]:
    """``(created_at, id)`` of a jobs cursor; 422 unless an aware timestamp and a UUID."""
    created, last_id = decode_cursor(cursor, 2)
    try:
        if not isinstance(created, str) or not isinstance(last_id, str):
            raise ValueError("cursor parts must be strings")
        moment = datetime.fromisoformat(created)
        if moment.tzinfo is None:
            raise ValueError("cursor timestamp must carry a timezone")
        return moment, UUID(last_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="invalid cursor") from exc


def decode_forecast_cursor(cursor: str) -> tuple[str, int]:
    """``(series_id, h)`` of a forecasts cursor; 422 unless a string and an integer."""
    series, horizon = decode_cursor(cursor, 2)
    if not isinstance(series, str) or type(horizon) is not int:
        raise HTTPException(status_code=422, detail="invalid cursor")
    return series, horizon
