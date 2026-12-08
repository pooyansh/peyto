"""Transport-neutral loading of a stored spec version and its time grid.

The worker, the API and the promotion gate all load specs the same way; each wraps the
exceptions raised here in its own transport's errors.
"""

from __future__ import annotations

from typing import Any

import psycopg

from peyto.specs.calendars import PostgresCalendarSource
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore, SpecVersion
from peyto.timegrid import TimeGrid, build_grid

__all__ = ["load_spec", "load_spec_with_grid", "spec_grid"]


def load_spec(
    conn: psycopg.Connection[Any], name: str, version: int | None = None
) -> tuple[SpecVersion, ForecastSpec]:
    """A stored spec version (latest when ``version`` is None) and its model.

    Raises:
        SpecNotFound: If the spec or version does not exist.
    """
    stored = SpecStore().get(conn, name, version)
    return stored, stored.to_spec()


def spec_grid(conn: psycopg.Connection[Any], spec: ForecastSpec) -> TimeGrid:
    """The spec's time grid, with named calendars read from Postgres.

    Raises:
        GridError: If the grid cannot be built.
        ValueError: If the grid parameters or time zone key are invalid.
        ZoneInfoNotFoundError: If the time zone is unknown.
    """
    return build_grid(spec.time.grid, spec.time.timezone, PostgresCalendarSource(conn))


def load_spec_with_grid(
    conn: psycopg.Connection[Any], name: str, version: int | None = None
) -> tuple[SpecVersion, ForecastSpec, TimeGrid]:
    """:func:`load_spec` plus :func:`spec_grid`.

    Raises:
        SpecNotFound: If the spec or version does not exist.
    """
    stored, spec = load_spec(conn, name, version)
    return stored, spec, spec_grid(conn, spec)
