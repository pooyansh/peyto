"""``deadline_missed`` (TIME-4): a run rule's deadline passed without a published forecast."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import psycopg

from peyto.monitor.checks.base import LoadedSpec, Observation
from peyto.timegrid import Period, TimeGrid, deadline_for, previous_periods

__all__ = ["DEFAULT_LOOKBACK", "DeadlineMissedCheck"]

log = logging.getLogger(__name__)
DEFAULT_LOOKBACK = timedelta(days=7)

_FIRST_SEEN_SQL = "SELECT spec_name, min(created_at) FROM core.spec_versions GROUP BY spec_name"
_PUBLISHED_SQL = "SELECT origin FROM forecast.published WHERE spec = %s AND origin = ANY (%s)"


class DeadlineMissedCheck:
    """For every stored spec's ``on: period`` rule that runs ``predict`` and has a ``deadline``,
    report each origin in the lookback window whose deadline has passed unpublished.

    Only deadlines after the spec was first registered count, so registering a spec never
    flags history. The value is seconds overdue.

    Args:
        lookback: How far back deadlines are examined.
    """

    names: tuple[str, ...] = ("deadline_missed",)

    def __init__(self, lookback: timedelta = DEFAULT_LOOKBACK) -> None:
        self._lookback = lookback

    def run(
        self, conn: psycopg.Connection[Any], now: datetime, specs: Sequence[LoadedSpec]
    ) -> list[Observation]:
        first_seen = dict(conn.execute(_FIRST_SEEN_SQL).fetchall())
        out: list[Observation] = []
        for loaded in specs:
            name, data_lag = loaded.name, loaded.spec.time.data_lag
            floor = max(now - self._lookback, first_seen[name])
            for rule in loaded.spec.time.runs:
                if rule.on != "period" or "predict" not in rule.steps or rule.deadline is None:
                    continue
                out.extend(
                    self._missed(
                        conn, name, rule.name, loaded.grid, data_lag, rule.deadline, floor, now
                    )
                )
        return out

    @staticmethod
    def _missed(
        conn: psycopg.Connection[Any],
        spec: str,
        rule: str,
        grid: TimeGrid,
        data_lag: timedelta,
        deadline: timedelta,
        floor: datetime,
        now: datetime,
    ) -> list[Observation]:
        # A period is due at end + shift; one that ends inside the window may start before it,
        # so begin at the latest period starting before the window.
        shift = data_lag + deadline
        lo, hi = floor - shift, now - shift
        prior = previous_periods(grid, lo, 1)
        due: list[tuple[Period, datetime]] = []
        for p in grid.periods(prior[0].start if prior else lo, hi):
            at = deadline_for(p, data_lag, deadline)
            if floor < at <= now:
                due.append((p, at))
        if not due:
            return []
        done = {
            r[0] for r in conn.execute(_PUBLISHED_SQL, (spec, [p.start for p, _ in due])).fetchall()
        }
        return [
            Observation(
                "deadline_missed",
                f"{spec}/{p.start.isoformat()}",
                (now - at).total_seconds(),
                breached=True,
                details={"rule": rule, "deadline": at.isoformat()},
                spec=spec,
            )
            for p, at in due
            if p.start not in done
        ]
