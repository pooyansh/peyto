"""Which chains are due: a pure function of the schedules, the last fired instants and the clock.

The scheduler contract (design doc, s-scheduling) is "send ``scheduled_at``, the scheduled
instant, never now". This module derives those instants:

* ``on: period`` rules fire at ``period.end + data_lag`` of each period of the spec's grid
  (``run_times``), so ``scheduled_at`` maps back to exactly that period's origin;
* ``cron`` rules fire at their own times (``cron_times``);
* cron retrain rules fire a ``backtest`` + ``train`` chain with the rule's payload (strategy,
  window, budget, replay). RET-5: when several retrain rules fall on the same instant, a full
  rule wins over an incremental one (otherwise the first), and the others are returned marked
  ``superseded_by`` so the fire log shows them.

Nothing here talks to the network or the clock, so every property can be tested directly.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal

from peyto.timegrid import (
    GridError,
    InMemoryCalendarSource,
    build_grid,
    cron_times,
    parse_duration,
    run_times,
    to_utc,
)

__all__ = ["RETRAIN_STEPS", "Fire", "RuleKey", "Schedule", "due_fires"]

log = logging.getLogger(__name__)

RETRAIN_STEPS = ("backtest", "train")
_EPSILON = timedelta(microseconds=1)

RuleKey = tuple[str, str]  # (spec, rule name)


@dataclass(frozen=True)
class Schedule:
    """One entry of ``GET /v1/schedules``: a run rule or a cron retrain rule of a spec."""

    spec: str
    name: str
    cron: str
    timezone: str
    steps: tuple[str, ...]
    tick: bool
    kind: Literal["run", "retrain"]
    grid: Mapping[str, Any]
    grid_timezone: str
    data_lag: timedelta
    calendars: Mapping[str, Sequence[date]] = field(default_factory=dict)
    retrain: Mapping[str, Any] | None = None

    @property
    def key(self) -> RuleKey:
        """The (spec, rule) this schedule's state is kept under."""
        return (self.spec, self.name)

    @classmethod
    def from_api(cls, entry: Mapping[str, Any]) -> Schedule:
        """Build from one JSON entry of ``GET /v1/schedules``.

        Raises:
            ValueError: If a field is missing or malformed.
        """
        try:
            kind = entry["kind"]
            if kind not in ("run", "retrain"):
                raise ValueError(f"unknown schedule kind {kind!r}")
            return cls(
                spec=str(entry["spec"]),
                name=str(entry["name"]),
                cron=str(entry["cron"]),
                timezone=str(entry["timezone"]),
                steps=tuple(entry["steps"]),
                tick=bool(entry["tick"]),
                kind=kind,
                grid=dict(entry["grid"]),
                grid_timezone=str(entry["grid_timezone"]),
                data_lag=parse_duration(str(entry["data_lag"])),
                calendars={
                    name: [date.fromisoformat(d) for d in days]
                    for name, days in (entry.get("calendars") or {}).items()
                },
                retrain=entry.get("retrain"),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed schedule entry: {exc!r}") from exc


@dataclass(frozen=True)
class Fire:
    """One chain to create at ``scheduled_at``.

    ``purpose`` is ``official`` for run rules and ``retrain`` for cron retrain rules (then
    ``retrain`` holds the rule's payload). ``superseded_by`` names the rule that won the slot
    (RET-5); a superseded fire is recorded in the fire log and never sent.
    """

    spec: str
    rule: str
    scheduled_at: datetime
    steps: tuple[str, ...]
    purpose: Literal["official", "retrain"]
    retrain: Mapping[str, Any] | None = None
    superseded_by: str | None = None

    @property
    def key(self) -> RuleKey:
        """The (spec, rule) this fire belongs to."""
        return (self.spec, self.rule)


def _instants(schedule: Schedule, start: datetime, end: datetime) -> tuple[datetime, ...]:
    """Due instants of one schedule in ``[start, end)``; empty when its grid cannot be built."""
    if schedule.tick:
        try:
            grid = build_grid(
                schedule.grid,
                schedule.grid_timezone,
                InMemoryCalendarSource(schedule.calendars),
            )
        except (GridError, ValueError, KeyError) as exc:  # KeyError: an unknown zone key
            log.warning("%s/%s: grid cannot be built: %s", schedule.spec, schedule.name, exc)
            return ()
        return run_times(grid, schedule.data_lag, start, end)
    return cron_times(schedule.cron, schedule.timezone, start, end)


def _fire(schedule: Schedule, at: datetime) -> Fire:
    if schedule.kind == "retrain":
        return Fire(
            schedule.spec, schedule.name, at, RETRAIN_STEPS, "retrain", retrain=schedule.retrain
        )
    return Fire(schedule.spec, schedule.name, at, schedule.steps, "official")


def _is_full(fire: Fire) -> bool:
    return fire.retrain is not None and fire.retrain.get("strategy") == "full"


def _resolve_retrain_slots(fires: Sequence[Fire]) -> list[Fire]:
    """RET-5: one retrain per (spec, instant); full beats incremental, ties go to the first."""
    slots: dict[tuple[str, datetime], list[Fire]] = {}
    for fire in fires:
        if fire.purpose == "retrain":
            slots.setdefault((fire.spec, fire.scheduled_at), []).append(fire)
    resolved: dict[tuple[str, str, datetime], Fire] = {}
    for contenders in slots.values():
        winner = next((f for f in contenders if _is_full(f)), contenders[0])
        for fire in contenders:
            resolved[(fire.spec, fire.rule, fire.scheduled_at)] = (
                fire
                if fire is winner
                else Fire(
                    fire.spec,
                    fire.rule,
                    fire.scheduled_at,
                    fire.steps,
                    fire.purpose,
                    fire.retrain,
                    superseded_by=winner.rule,
                )
            )
    return [
        resolved[(f.spec, f.rule, f.scheduled_at)] if f.purpose == "retrain" else f for f in fires
    ]


def due_fires(
    schedules: Sequence[Schedule],
    last_fired: Mapping[RuleKey, datetime],
    now: datetime,
    catch_up: timedelta,
) -> list[Fire]:
    """Every fire due in ``(max(last_fired, now - catch_up), now]``, oldest first.

    Args:
        schedules: Entries of ``GET /v1/schedules``.
        last_fired: Last instant already handled per (spec, rule); a rule without one starts
            at ``now - catch_up``. A value older than ``now - catch_up`` is clamped to it:
            the catch-up after downtime is bounded.
        now: The planning instant (aware).
        catch_up: How far back a missed instant is still fired.

    Returns:
        Fires sorted by instant (then spec and rule); each rule's fires are strictly
        increasing. Retrain fires that lost their slot (RET-5) are included with
        ``superseded_by`` set, for the fire log; callers must not send them. Planning
        twice with the same arguments gives the same list, and planning ``(a, b]`` then
        ``(b, c]`` gives the same fires as planning ``(a, c]``.

    Raises:
        ValueError: If ``now`` is naive or ``catch_up`` is negative.
    """
    now = to_utc(now)
    if catch_up < timedelta(0):
        raise ValueError("catch_up must not be negative")
    floor = now - catch_up
    fires: list[Fire] = []
    for schedule in schedules:
        previous = last_fired.get(schedule.key)
        lower = floor if previous is None else max(to_utc(previous), floor)
        if lower >= now:
            continue
        # (lower, now] as the half-open window [lower + 1us, now + 1us) the time helpers take
        instants = _instants(schedule, lower + _EPSILON, now + _EPSILON)
        fires.extend(_fire(schedule, at) for at in instants)
    ordered = sorted(fires, key=lambda f: (f.scheduled_at, f.spec, f.rule))
    return _resolve_retrain_slots(ordered)
