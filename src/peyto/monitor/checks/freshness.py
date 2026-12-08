"""Online freshness: how old is the last successful materialize, against the spec's limit."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import psycopg

from peyto.monitor.checks.base import LoadedSpec, Observation
from peyto.monitor.checks.materialized import last_materialize
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, last_complete, to_utc

__all__ = [
    "STALENESS_PERIODS",
    "OnlineFreshnessCheck",
    "online_freshness",
    "staleness_limit",
]

CHECK_NAME = "online_freshness"
# Without ``monitoring.online_staleness`` the online store may lag this many periods.
STALENESS_PERIODS = 2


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


def online_freshness(
    conn: psycopg.Connection[Any], specs: Sequence[LoadedSpec], now: datetime
) -> list[Observation]:
    """One observation per spec: seconds since the last SUCCEEDED materialize reached.

    Materialize is cross-spec, so every spec shares the newest ``materialized_to`` among
    succeeded runs. ``value`` is its age at ``now`` in seconds; breached when older than the
    spec's limit (see :func:`staleness_limit`), and always breached (value None) if no
    materialize has ever succeeded. Reads only (``monitor_role`` can SELECT core.runs/jobs).

    Raises:
        ValueError: As for :func:`staleness_limit`.
    """
    now = to_utc(now)
    materialized = last_materialize(conn)
    last = None if materialized is None else materialized.materialized_to
    out: list[Observation] = []
    for loaded in specs:
        name = loaded.name
        limit = staleness_limit(loaded.spec, loaded.grid, now)
        details: dict[str, Any] = {"limit_s": limit.total_seconds()}
        if last is None:
            out.append(
                Observation(CHECK_NAME, name, None, True, {**details, "never": True}, spec=name)
            )
            continue
        age = now - last
        details["materialized_to"] = last.isoformat()
        out.append(
            Observation(CHECK_NAME, name, age.total_seconds(), age > limit, details, spec=name)
        )
    return out


class OnlineFreshnessCheck:
    """``online_freshness`` for every stored spec, as a :class:`Check`."""

    names: tuple[str, ...] = (CHECK_NAME,)

    def run(
        self, conn: psycopg.Connection[Any], now: datetime, specs: Sequence[LoadedSpec]
    ) -> list[Observation]:
        return online_freshness(conn, specs, now)
