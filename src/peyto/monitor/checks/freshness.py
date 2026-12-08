"""Online freshness: how old is the last successful materialize, against the spec's limit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import psycopg

from peyto.monitor.sink import MetricsSink
from peyto.specs import loading
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, last_complete, to_utc

__all__ = [
    "STALENESS_PERIODS",
    "Observation",
    "online_freshness",
    "record_observation",
    "staleness_limit",
]

CHECK_NAME = "online_freshness"
# Without ``monitoring.online_staleness`` the online store may lag this many periods.
STALENESS_PERIODS = 2

_LAST_MATERIALIZED = (
    "SELECT max((r.manifest->>'materialized_to')::timestamptz)"
    "  FROM core.runs r JOIN core.jobs j ON j.id = r.job_id"
    " WHERE j.kind = 'materialize' AND j.state = 'SUCCEEDED' AND r.outcome = 'SUCCEEDED'"
    "   AND r.manifest ? 'materialized_to'"
)


@dataclass(frozen=True)
class Observation:
    """One check result (unified with the shared check interface at merge).

    Attributes:
        check: Check name, e.g. ``online_freshness``.
        key: What was checked (the spec name for these checks).
        value: The measurement (None when there is none, e.g. never materialized).
        breached: Whether the value is past its limit.
        details: JSON-able context.
    """

    check: str
    key: str
    value: float | None
    breached: bool
    details: Mapping[str, Any] = field(default_factory=dict)


def staleness_limit(spec: ForecastSpec, grid: TimeGrid, now: datetime) -> timedelta:
    """The spec's ``monitoring.online_staleness``, else 2 x the latest complete period's length.

    Raises:
        ValueError: If no complete period exists before ``now`` (and no explicit limit is set).
    """
    explicit = spec.monitoring.online_staleness
    if explicit is not None:
        return explicit
    period = last_complete(grid, now, timedelta(0))
    return STALENESS_PERIODS * (period.end - period.start)


def _last_materialized_to(conn: psycopg.Connection[Any]) -> datetime | None:
    row = conn.execute(_LAST_MATERIALIZED).fetchone()
    return None if row is None or row[0] is None else to_utc(row[0])


def online_freshness(
    conn: psycopg.Connection[Any], specs: Sequence[ForecastSpec], now: datetime
) -> list[Observation]:
    """One observation per spec: seconds since the last SUCCEEDED materialize reached.

    Materialize is cross-spec, so every spec shares the newest ``materialized_to`` among
    succeeded runs. ``value`` is its age at ``now`` in seconds; breached when older than the
    spec's limit (see :func:`staleness_limit`), and always breached (value None) if no
    materialize has ever succeeded. Reads only (``monitor_role`` can SELECT core.runs/jobs).

    Raises:
        GridError: If a spec without an explicit limit has a grid that cannot be built.
        ValueError: As for :func:`staleness_limit`.
    """
    now = to_utc(now)
    last = _last_materialized_to(conn)
    out: list[Observation] = []
    for spec in specs:
        name = spec.metadata.name
        limit = staleness_limit(spec, loading.spec_grid(conn, spec), now)
        details: dict[str, Any] = {"limit_s": limit.total_seconds()}
        if last is None:
            out.append(Observation(CHECK_NAME, name, None, True, {**details, "never": True}))
            continue
        age = now - last
        details["materialized_to"] = last.isoformat()
        out.append(Observation(CHECK_NAME, name, age.total_seconds(), age > limit, details))
    return out


def record_observation(sink: MetricsSink, obs: Observation, as_of: datetime) -> None:
    """Write ``obs`` to ``monitoring.data_checks`` (spec = key) with its breach flag."""
    sink.write_data_check(
        obs.key,
        obs.check,
        as_of,
        key=obs.key,
        value=obs.value,
        details={**obs.details, "breached": obs.breached},
    )
