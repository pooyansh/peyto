"""run_tick with a scripted client: a rule that cannot be planned is retried, not forgotten."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from peyto.scheduler.client import ChainCreated, ScheduleSnapshot
from peyto.scheduler.state import FireState
from peyto.scheduler.tick import run_tick
from peyto.schedules import Schedule

NOW = datetime(2026, 12, 7, 13, 0, tzinfo=UTC)


def _schedule(name: str, **overrides: Any) -> Schedule:
    values: dict[str, Any] = {
        "spec": "s",
        "name": name,
        "cron": "0 * * * *",
        "timezone": "UTC",
        "steps": ["evaluate"],
        "tick": False,
        "kind": "run",
        "grid": {"kind": "fixed", "every": "10m"},
        "grid_timezone": "UTC",
        "data_lag": "1h",
    }
    values.update(overrides)
    return Schedule.model_validate(values)


class FakeClient:
    def __init__(self, schedules: list[Schedule]) -> None:
        self.schedule_list = schedules
        self.posts: list[tuple[str, datetime]] = []

    def schedules(self, spec: str | None = None) -> ScheduleSnapshot:
        return ScheduleSnapshot(self.schedule_list, {})

    def post_chain(self, spec: str, steps: Any, *, scheduled_at: datetime, **_: Any) -> Any:
        self.posts.append((spec, scheduled_at))
        return ChainCreated(chain_id=uuid4(), origin=scheduled_at, created=True)


def test_a_failing_rule_does_not_stop_the_others_and_is_retried_next_tick() -> None:
    bad = _schedule("bad", timezone="Mars/Olympus")
    good = _schedule("good")
    client = FakeClient([bad, good])
    state = FireState()
    first = run_tick(client, state, NOW, timedelta(hours=1))  # type: ignore[arg-type]
    assert first.created == 1
    assert ("s", "good") in state.last_fired
    assert ("s", "bad") not in state.last_fired  # not advanced: planned again next tick
    # the zone gets fixed (a corrected spec): the missed instant is still inside the catch-up
    client.schedule_list = [_schedule("bad"), good]
    second = run_tick(client, state, NOW + timedelta(minutes=1), timedelta(hours=1))  # type: ignore[arg-type]
    assert second.created == 1
    assert client.posts[-1] == ("s", NOW)
