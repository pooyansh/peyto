"""``deadline_missed`` (TIME-4): a run rule's deadline passed without a published forecast."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import psycopg

from peyto.monitor.checks.base import LoadedSpec, Observation
from peyto.timegrid import Period, TimeGrid, deadline_for, previous_periods

__all__ = ["DEFAULT_LOOKBACK", "MAX_LISTED", "MAX_PERIODS", "DeadlineMissedCheck"]

log = logging.getLogger(__name__)
DEFAULT_LOOKBACK = timedelta(days=7)
MAX_PERIODS = (
    500  # newest due periods examined per rule, however fine the grid or long the lookback
)
MAX_LISTED = 20  # missed origins named in an observation's details

_FIRST_SEEN_SQL = "SELECT spec_name, min(created_at) FROM core.spec_versions GROUP BY spec_name"
_PUBLISHED_SQL = "SELECT origin FROM forecast.published WHERE spec = %s AND origin = ANY (%s)"


class DeadlineMissedCheck:
    """For every stored spec's ``on: period`` rule that runs ``predict`` and has a ``deadline``,
    report the origins in the lookback window whose deadline has passed unpublished.

    One observation per spec and rule (key ``<spec>/<rule>``): the value is the number of missed
    origins, ``details`` names the newest ``MAX_LISTED`` of them with their deadline. Work is
    bounded: at most the newest ``MAX_PERIODS`` due periods of a rule are examined, in one
    query. Only deadlines after the spec was first registered count, so registering a spec
    never flags history.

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
                missed = self._missed(
                    conn, name, rule.name, loaded.grid, data_lag, rule.deadline, floor, now
                )
                if missed is not None:
                    out.append(missed)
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
    ) -> Observation | None:
        # A period is due at end + shift; one that ends inside the window may start before it,
        # so begin at the latest period starting before the window, and never earlier than the
        # newest MAX_PERIODS periods.
        shift = data_lag + deadline
        lo, hi = floor - shift, now - shift
        prior = previous_periods(grid, lo, 1)
        first = prior[0].start if prior else lo
        newest = previous_periods(grid, hi, MAX_PERIODS)
        if newest is not None:
            first = max(first, newest[0].start)
        due: list[tuple[Period, datetime]] = []
        for p in grid.periods(first, hi):
            at = deadline_for(p, data_lag, deadline)
            if floor < at <= now:
                due.append((p, at))
        if not due:
            return None
        done = {
            r[0] for r in conn.execute(_PUBLISHED_SQL, (spec, [p.start for p, _ in due])).fetchall()
        }
        missed = [(p, at) for p, at in due if p.start not in done]
        if not missed:
            return None
        listed = [
            {"origin": p.start.isoformat(), "deadline": at.isoformat()}
            for p, at in reversed(missed[-MAX_LISTED:])
        ]
        return Observation(
            "deadline_missed",
            f"{spec}/{rule}",
            float(len(missed)),
            breached=True,
            details={
                "rule": rule,
                "missed": listed,
                "truncated": len(missed) > len(listed),
                "max_overdue_s": (now - missed[0][1]).total_seconds(),
            },
            spec=spec,
        )
