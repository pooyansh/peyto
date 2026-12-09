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

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Literal

from peyto.retrain import winner
from peyto.schedules import RetrainRuleOut, RuleKey, Schedule
from peyto.timegrid import (
    InMemoryCalendarSource,
    TimeGrid,
    build_grid,
    cron_times,
    run_times,
    to_utc,
)

__all__ = ["RETRAIN_STEPS", "Fire", "GridCache", "RuleKey", "Schedule", "due_fires"]

log = logging.getLogger(__name__)

RETRAIN_STEPS = ("backtest", "train")
MAX_CACHED_GRIDS = 256
_EPSILON = timedelta(microseconds=1)


@dataclass(frozen=True)
class Fire:
    """One chain to create at ``scheduled_at``.

    ``retrain`` holds the stored rule of a cron retrain fire (``purpose`` is then ``retrain``,
    else ``official``). ``superseded_by`` names the rule that won the slot (RET-5); a superseded
    fire is recorded in the fire log and never sent.
    """

    spec: str
    rule: str
    scheduled_at: datetime
    steps: tuple[str, ...]
    retrain: RetrainRuleOut | None = None
    superseded_by: str | None = None

    @property
    def purpose(self) -> Literal["official", "retrain"]:
        """``retrain`` for a cron retrain rule, ``official`` for a run rule."""
        return "official" if self.retrain is None else "retrain"

    @property
    def key(self) -> RuleKey:
        """The (spec, rule) this fire belongs to."""
        return (self.spec, self.rule)


class GridCache:
    """Built grids, one per grid configuration (not per rule) and calendar content.

    Building a calendar grid sorts every listed day, so the scheduler keeps the result between
    ticks. The key is the grid config, its time zone and the days of the calendar it names.
    """

    def __init__(self) -> None:
        self._grids: dict[tuple[str, str, int], TimeGrid] = {}

    def get(self, schedule: Schedule, calendars: Mapping[str, Sequence[date]]) -> TimeGrid:
        """The grid of ``schedule`` (built once per distinct configuration).

        Raises:
            GridError: If the grid cannot be built.
        """
        calendar = schedule.grid.get("calendar")
        days = tuple(calendars.get(calendar, ())) if isinstance(calendar, str) else ()
        key = (
            json.dumps(schedule.grid, sort_keys=True, default=str),
            schedule.grid_timezone,
            hash(days),
        )
        grid = self._grids.get(key)
        if grid is None:
            if len(self._grids) >= MAX_CACHED_GRIDS:
                self._grids.clear()
            grid = build_grid(
                schedule.grid, schedule.grid_timezone, InMemoryCalendarSource(calendars)
            )
            self._grids[key] = grid
        return grid


_GRIDS = GridCache()


def _instants(
    schedule: Schedule,
    start: datetime,
    end: datetime,
    calendars: Mapping[str, Sequence[date]],
    grids: GridCache,
) -> tuple[datetime, ...]:
    """Due instants of one schedule in ``[start, end)``; raises when its rule cannot be built."""
    if schedule.tick:
        return run_times(grids.get(schedule, calendars), schedule.data_lag, start, end)
    return cron_times(schedule.cron, schedule.timezone, start, end)


def _fire(schedule: Schedule, at: datetime) -> Fire:
    if schedule.kind == "retrain":
        return Fire(schedule.spec, schedule.name, at, RETRAIN_STEPS, retrain=schedule.retrain)
    return Fire(schedule.spec, schedule.name, at, schedule.steps)


def _strategy(fire: Fire) -> str | None:
    return None if fire.retrain is None else fire.retrain.strategy


def _resolve_retrain_slots(fires: Sequence[Fire]) -> list[Fire]:
    """RET-5: one retrain per (spec, instant); full beats incremental, ties go to the first."""
    slots: dict[tuple[str, datetime], list[Fire]] = {}
    for fire in fires:
        if fire.retrain is not None:
            slots.setdefault((fire.spec, fire.scheduled_at), []).append(fire)
    lost: dict[tuple[str, str, datetime], str] = {}
    for contenders in slots.values():
        top = winner(contenders, _strategy)
        for fire in contenders:
            if fire is not top:
                lost[(fire.spec, fire.rule, fire.scheduled_at)] = top.rule
    return [
        replace(f, superseded_by=lost[(f.spec, f.rule, f.scheduled_at)])
        if (f.spec, f.rule, f.scheduled_at) in lost
        else f
        for f in fires
    ]


def due_fires(
    schedules: Sequence[Schedule],
    last_fired: Mapping[RuleKey, datetime],
    now: datetime,
    catch_up: timedelta,
    *,
    calendars: Mapping[str, Sequence[date]] | None = None,
    grids: GridCache | None = None,
    failed: set[RuleKey] | None = None,
) -> list[Fire]:
    """Every fire due in ``(max(last_fired, now - catch_up), now]``, oldest first.

    Args:
        schedules: Entries of ``GET /v1/schedules``.
        last_fired: Last instant already handled per (spec, rule); a rule without one starts
            at ``now - catch_up``. A value older than ``now - catch_up`` is clamped to it:
            the catch-up after downtime is bounded, so ``catch_up`` must be at least the
            interval between plans or fires between two plans are lost (the CLI enforces it).
        now: The planning instant (aware).
        catch_up: How far back a missed instant is still fired.
        calendars: Listed days per calendar name, for calendar grids.
        grids: Built grids kept between calls (a module-level cache when omitted).
        failed: When given, receives the key of every rule that could not be planned (bad time
            zone, cron or grid). Such a rule is logged and skipped alone; the caller must not
            advance its last-fired instant, so it is planned again next time.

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
    cache = _GRIDS if grids is None else grids
    days = {} if calendars is None else calendars
    floor = now - catch_up
    fires: list[Fire] = []
    for schedule in schedules:
        previous = last_fired.get(schedule.key)
        lower = floor if previous is None else max(to_utc(previous), floor)
        if lower >= now:
            continue
        try:
            # (lower, now] as the half-open window [lower + 1us, now + 1us) the time helpers take
            instants = _instants(schedule, lower + _EPSILON, now + _EPSILON, days, cache)
        except Exception:  # one bad rule (zone, cron, grid) must not stop the others
            log.exception("%s/%s: cannot plan this rule, skipped", schedule.spec, schedule.name)
            if failed is not None:
                failed.add(schedule.key)
            continue
        fires.extend(_fire(schedule, at) for at in instants)
    ordered = sorted(fires, key=lambda f: (f.scheduled_at, f.spec, f.rule))
    return _resolve_retrain_slots(ordered)
