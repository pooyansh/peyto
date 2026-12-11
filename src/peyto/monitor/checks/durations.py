"""``job_durations``: how long jobs take, per queue and kind, to choose the worker drain window.

Over the last 7 days of finished runs it reports p50, p95 and max of the runs that SUCCEEDED
(a preempted, deferred or lease-expired run is cut short, so its length says nothing about the
job), plus how many runs were preempted. When the worker's drain window is known and the p95 is
longer, the observation breaches and says what window to set: p95 plus 20 %, capped at what the
platform allows.

``peyto-deploy check --live`` only probes unauthenticated URLs and cannot read the queue, so
this recommendation lives in the monitor's report (alert context and ``monitoring.data_checks``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import psycopg

from peyto.monitor.checks.base import LoadedSpec, Observation

__all__ = [
    "DRAIN_ENV",
    "DRAIN_MAX_ENV",
    "DurationStats",
    "JobDurationsCheck",
    "format_duration",
    "observation_for",
    "recommend_drain",
]

WINDOW = timedelta(days=7)
HEADROOM = 1.2
MIN_REFRESH = timedelta(minutes=10)  # the 7-day scan is cheap but pointless every cycle
DRAIN_ENV = {
    "experiment": "PEYTO_DRAIN_SECONDS_EXPERIMENT",
    "inference": "PEYTO_DRAIN_SECONDS_INFERENCE",
}
DRAIN_MAX_ENV = "PEYTO_DRAIN_MAX_SECONDS"
WORKER_OF = {"experiment": "worker-exp", "inference": "worker-inf", "monitoring": "monitor"}
SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600

_SQL = """
SELECT j.queue, j.kind,
       count(*) FILTER (WHERE r.outcome = 'SUCCEEDED') AS n,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY secs) FILTER (WHERE r.outcome = 'SUCCEEDED'),
       percentile_cont(0.95) WITHIN GROUP (ORDER BY secs) FILTER (WHERE r.outcome = 'SUCCEEDED'),
       max(secs) FILTER (WHERE r.outcome = 'SUCCEEDED'),
       count(*) FILTER (WHERE r.preempted) AS preemptions
  FROM (SELECT r.*, extract(epoch FROM r.finished_at - r.started_at)::float8 AS secs
          FROM core.runs r WHERE r.finished_at > %s) r
  JOIN core.jobs j ON j.id = r.job_id
 GROUP BY j.queue, j.kind
HAVING count(*) FILTER (WHERE r.outcome = 'SUCCEEDED' OR r.preempted) > 0
 ORDER BY j.queue, j.kind
"""


@dataclass(frozen=True)
class DurationStats:
    """Durations (seconds) of one queue and kind over the window."""

    queue: str
    kind: str
    n: int
    p50: float | None
    p95: float | None
    max: float | None
    preemptions: int


def format_duration(seconds: float) -> str:
    """``852`` -> ``14m12s``; under a minute ``59s``; from an hour ``2h03m``."""
    total = round(seconds)
    if total < SECONDS_PER_MINUTE:
        return f"{total}s"
    if total < SECONDS_PER_HOUR:
        return f"{total // SECONDS_PER_MINUTE}m{total % SECONDS_PER_MINUTE:02d}s"
    hours, rest = divmod(total, SECONDS_PER_HOUR)
    return f"{hours}h{rest // SECONDS_PER_MINUTE:02d}m"


def recommend_drain(p95: float, cap: int | None) -> int:
    """p95 plus 20 %, rounded up, never above the platform's maximum ``cap``."""
    wanted = max(math.ceil(p95 * HEADROOM), 1)
    return wanted if cap is None else min(wanted, cap)


def observation_for(stats: DurationStats, *, drain: int | None, cap: int | None) -> Observation:
    """The observation of one (queue, kind): breached when p95 outlasts the drain window."""
    details: dict[str, Any] = {
        "queue": stats.queue,
        "kind": stats.kind,
        "n": stats.n,
        "p50_s": stats.p50,
        "p95_s": stats.p95,
        "max_s": stats.max,
        "preemptions": stats.preemptions,
        "window_days": WINDOW.days,
        "drain_seconds": drain,
    }
    breached = False
    if stats.p95 is not None:
        suggestion = recommend_drain(stats.p95, cap)
        details["recommended_drain_seconds"] = suggestion
        if drain is not None and stats.p95 > drain:
            breached = True
            note = " (the platform maximum)" if cap is not None and suggestion == cap else ""
            details["message"] = (
                f"{WORKER_OF[stats.queue]}: {stats.kind} p95 {format_duration(stats.p95)} > "
                f"drain {drain}s; these jobs are handed back on every deploy "
                f"(see I-39 and I-23). Suggested drain_seconds: {suggestion}{note}"
            )
    return Observation(
        "job_durations", f"{stats.queue}/{stats.kind}", stats.p95, breached, details=details
    )


class JobDurationsCheck:
    """``job_durations`` per ``queue/kind``.

    Args:
        drain: The drain window in seconds of each worker queue, when known.
        cap: The platform's largest drain window (aws: 105), or None.
        refresh: Minimum time between two scans; between them the last result is reported again
            (an absent key would count as recovered).
    """

    names: tuple[str, ...] = ("job_durations",)

    def __init__(
        self,
        drain: Mapping[str, int] | None = None,
        cap: int | None = None,
        refresh: timedelta = MIN_REFRESH,
    ) -> None:
        self.drain = dict(drain or {})
        self.cap = cap
        self._refresh = refresh
        self._at: datetime | None = None
        self._last: list[Observation] = []

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> JobDurationsCheck:
        """Windows from ``PEYTO_DRAIN_SECONDS_EXPERIMENT`` / ``_INFERENCE``, cap from
        ``PEYTO_DRAIN_MAX_SECONDS``; unset or non-numeric values mean unknown."""

        def number(name: str) -> int | None:
            text = env.get(name, "")
            return int(text) if text.isdigit() else None

        drain = {q: v for q, name in DRAIN_ENV.items() if (v := number(name)) is not None}
        return cls(drain, number(DRAIN_MAX_ENV))

    def run(
        self, conn: psycopg.Connection[Any], now: datetime, specs: Sequence[LoadedSpec]
    ) -> list[Observation]:
        if self._at is not None and now - self._at < self._refresh:
            return list(self._last)
        rows = conn.execute(_SQL, (now - WINDOW,)).fetchall()
        self._last = [
            observation_for(DurationStats(*row), drain=self.drain.get(row[0]), cap=self.cap)
            for row in rows
        ]
        self._at = now
        return list(self._last)
