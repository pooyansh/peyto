"""One scheduler tick and one backfill: plan, send, log, remember."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from peyto.scheduler.client import ApiClient, ApiRejected, ApiUnavailable, ChainCreated
from peyto.scheduler.plan import Fire, GridCache, RuleKey, Schedule, due_fires
from peyto.scheduler.state import FireState

__all__ = ["BackfillError", "TickReport", "backfill", "run_rule", "run_tick"]

log = logging.getLogger(__name__)


class BackfillError(ValueError):
    """The backfill request cannot be mapped onto one run rule of the spec."""


@dataclass
class TickReport:
    """What one tick did, for the log and for tests."""

    created: int = 0
    collapsed: int = 0
    superseded: int = 0
    rejected: int = 0
    unavailable: bool = False


def _send(client: ApiClient, fire: Fire) -> ChainCreated:
    return client.post_chain(
        fire.spec,
        fire.steps,
        scheduled_at=fire.scheduled_at,
        retrain=fire.retrain,
        rule=None if fire.retrain else fire.rule,
    )


def _handle(client: ApiClient, fire: Fire, report: TickReport) -> bool:
    """Send one fire (or log it as superseded) and count it; False when the API is unavailable.

    A 4xx answer is counted as rejected and the fire is dropped for good: resending cannot
    change the answer.
    """
    if fire.superseded_by is not None:
        report.superseded += 1
        log.info(
            "superseded spec=%s rule=%s at=%s by=%s (RET-5: full wins over incremental)",
            fire.spec,
            fire.rule,
            fire.scheduled_at.isoformat(),
            fire.superseded_by,
        )
        return True
    try:
        result = _send(client, fire)
    except ApiRejected as exc:
        report.rejected += 1
        log.error(
            "rejected spec=%s rule=%s at=%s: %s", fire.spec, fire.rule, fire.scheduled_at, exc
        )
    except ApiUnavailable as exc:
        report.unavailable = True
        log.error("api unavailable, tick stopped: %s", exc)
        return False
    else:
        report.created += result.created
        report.collapsed += not result.created
        log.info(
            "fired spec=%s rule=%s at=%s chain=%s origin=%s created=%s",
            fire.spec,
            fire.rule,
            fire.scheduled_at.isoformat(),
            result.chain_id,
            result.origin.isoformat(),
            result.created,
        )
    return True


def run_tick(
    client: ApiClient,
    state: FireState,
    now: datetime,
    catch_up: timedelta,
    grids: GridCache | None = None,
) -> TickReport:
    """Plan what is due at ``now`` and send it; remember what was handled.

    A fire the API rejects (4xx) is logged and skipped for good: resending cannot change the
    answer. When the API is unreachable (or keeps answering 5xx) the tick stops at once and
    the unsent fires are planned again next tick, while they are inside the catch-up window.
    A rule whose fires all went through is marked as handled up to ``now``; a rule that could
    not be planned (bad zone, cron or grid) is skipped alone and planned again next tick.

    Raises:
        ApiRejected: If ``GET /v1/schedules`` is refused (for example, the key is wrong).
        ApiUnavailable: If ``GET /v1/schedules`` cannot be read.
    """
    report = TickReport()
    snapshot = client.schedules()
    failed: set[RuleKey] = set()
    fires = due_fires(
        snapshot.schedules,
        state.last_fired,
        now,
        catch_up,
        calendars=snapshot.calendars,
        grids=grids,
        failed=failed,
    )
    for fire in fires:
        if not _handle(client, fire, report):
            break
        state.advance(fire.key, fire.scheduled_at)
    if not report.unavailable:
        for schedule in snapshot.schedules:
            if schedule.key not in failed:
                state.advance(schedule.key, now)
    state.save()
    return report


def run_rule(
    client: ApiClient, spec: str, rule: str, now: datetime, catch_up: timedelta
) -> TickReport:
    """Plan and send what one rule of one spec has due in ``(now - catch_up, now]``.

    The stateless variant of ``run_tick`` for an external scheduler that owns the timing (a
    Prefect deployment per rule): the same planner and the same ``POST /v1/chains``. All rules
    of the spec are planned together so RET-5 (one retrain per instant) still holds, and only
    ``rule``'s fires are sent. Overlapping windows are harmless: the API collapses a repeat.

    Raises:
        ApiRejected: If ``GET /v1/schedules`` is refused.
        ApiUnavailable: If the API cannot be reached.
    """
    report = TickReport()
    snapshot = client.schedules(spec)
    schedules = [s for s in snapshot.schedules if s.spec == spec]
    for fire in due_fires(schedules, {}, now, catch_up, calendars=snapshot.calendars):
        if fire.rule == rule and not _handle(client, fire, report):
            break
    return report


def _backfill_rule(schedules: Sequence[Schedule], spec: str, rule: str | None) -> Schedule:
    candidates = [s for s in schedules if s.spec == spec and s.kind == "run" and s.tick]
    if rule is not None:
        candidates = [s for s in candidates if s.name == rule]
    if not candidates:
        raise BackfillError(
            f"spec {spec!r} has no on: period run rule" + (f" {rule!r}" if rule else "")
        )
    if len(candidates) > 1:
        names = ", ".join(s.name for s in candidates)
        raise BackfillError(f"spec {spec!r} has several on: period rules ({names}); pass --rule")
    return candidates[0]


def backfill(
    client: ApiClient, spec: str, start: datetime, end: datetime, rule: str | None = None
) -> list[ChainCreated]:
    """One chain per grid period of ``spec`` whose start is in ``[start, end)`` (SCH-3).

    The origins come from ``GET /v1/specs/{spec}/origins``; each chain runs the steps of the
    spec's ``on: period`` rule (``rule`` picks one when there are several) and pins its
    ``as_of`` to the period end plus the data lag, as the API does for every backfill.

    Raises:
        BackfillError: If the spec has no (or no single) ``on: period`` rule.
        ApiRejected: If the API refuses a request.
        ApiUnavailable: If the API stays unreachable.
    """
    chosen = _backfill_rule(client.schedules(spec).schedules, spec, rule)
    results = []
    for origin in client.origins(spec, start, end):
        result = client.post_chain(spec, chosen.steps, origin=origin, rule=chosen.name)
        log.info(
            "backfill spec=%s origin=%s chain=%s created=%s",
            spec,
            origin.isoformat(),
            result.chain_id,
            result.created,
        )
        results.append(result)
    return results
