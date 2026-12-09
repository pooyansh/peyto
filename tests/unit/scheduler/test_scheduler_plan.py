"""due_fires: what is due, once, inside the window, and bounded after downtime."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from peyto.scheduler.plan import Fire, Schedule, due_fires

T0 = datetime(2026, 12, 7, 0, 0, tzinfo=UTC)
MINUTE = timedelta(minutes=1)


def _schedule(**overrides: Any) -> Schedule:
    values: dict[str, Any] = {
        "spec": "s",
        "name": "tick",
        "cron": "* * * * *",
        "timezone": "UTC",
        "steps": ("predict",),
        "tick": True,
        "kind": "run",
        "grid": {"kind": "fixed", "every": "10m"},
        "grid_timezone": "UTC",
        "data_lag": timedelta(minutes=2),
    }
    values.update(overrides)
    return Schedule(**values)


def _cron(expression: str, **overrides: Any) -> Schedule:
    return _schedule(name="evaluate", cron=expression, tick=False, steps=("evaluate",), **overrides)


def _retrain(
    name: str, strategy: str, cron: str = "0 2 * * *", spec: str = "s", **rule: Any
) -> Schedule:
    payload = {"rule": name, "strategy": strategy, "promotion": "auto", **rule}
    return _schedule(
        spec=spec,
        name=name,
        cron=cron,
        tick=False,
        steps=("retrain",),
        kind="retrain",
        retrain=payload,
    )


def _times(fires: list[Fire]) -> list[datetime]:
    return [f.scheduled_at for f in fires]


def test_period_rule_fires_at_period_end_plus_lag() -> None:
    fires = due_fires([_schedule()], {}, T0 + timedelta(minutes=33), timedelta(minutes=30))
    assert _times(fires) == [T0 + timedelta(minutes=m) for m in (12, 22, 32)]
    assert {(f.spec, f.rule, f.steps, f.purpose) for f in fires} == {
        ("s", "tick", ("predict",), "official")
    }


def test_window_is_open_at_last_fired_and_closed_at_now() -> None:
    schedule = _schedule()
    fires = due_fires(
        [schedule],
        {("s", "tick"): T0 + timedelta(minutes=12)},
        T0 + 22 * MINUTE,
        timedelta(hours=1),
    )
    assert _times(fires) == [T0 + 22 * MINUTE]


def test_catch_up_is_bounded_after_downtime() -> None:
    last = {("s", "tick"): T0}
    now = T0 + timedelta(days=2)
    fires = due_fires([_schedule()], last, now, timedelta(minutes=30))
    assert _times(fires) == [now - timedelta(minutes=m) for m in (28, 18, 8)]


def test_cron_rule_fires_at_its_time_in_its_zone() -> None:
    schedule = _cron("0 20 * * *", timezone="America/Toronto")
    now = datetime(2026, 12, 8, 2, 0, tzinfo=UTC)  # 21:00 Toronto
    fires = due_fires([schedule], {}, now, timedelta(hours=3))
    assert _times(fires) == [datetime(2026, 12, 8, 1, 0, tzinfo=UTC)]
    assert fires[0].steps == ("evaluate",)


def test_calendar_grid_period_rule_uses_the_listed_days() -> None:
    days = [date(2026, 12, 7), date(2026, 12, 8)]
    schedule = _schedule(
        grid={"kind": "calendar", "calendar": "c"},
        grid_timezone="UTC",
        data_lag=timedelta(hours=6),
    )
    now = datetime(2026, 12, 8, 7, 0, tzinfo=UTC)
    fires = due_fires([schedule], {}, now, timedelta(days=1), calendars={"c": days})
    assert _times(fires) == [datetime(2026, 12, 8, 6, 0, tzinfo=UTC)]


def test_unbuildable_grid_is_skipped_not_fatal() -> None:
    broken = _schedule(name="broken", grid={"kind": "nope"})
    fires = due_fires([broken, _cron("0 * * * *")], {}, T0 + timedelta(hours=2), timedelta(hours=2))
    assert {f.rule for f in fires} == {"evaluate"}


def test_retrain_cron_fires_backtest_then_train_with_the_rule_payload() -> None:
    rule = _retrain("weekly", "full", window="30d")
    now = datetime(2026, 12, 8, 3, 0, tzinfo=UTC)
    (fire,) = due_fires([rule], {}, now, timedelta(days=1))
    assert (fire.steps, fire.purpose) == (("backtest", "train"), "retrain")
    assert fire.scheduled_at == datetime(2026, 12, 8, 2, 0, tzinfo=UTC)
    assert fire.retrain is not None
    assert (fire.retrain.rule, fire.retrain.strategy, fire.retrain.window) == (
        "weekly",
        "full",
        "30d",
    )
    assert fire.superseded_by is None


def test_full_retrain_wins_over_incremental_in_the_same_slot() -> None:
    nightly = _retrain("nightly", "incremental", budget={"epochs": 3})
    weekly = _retrain("weekly", "full", window="all")
    now = datetime(2026, 12, 8, 3, 0, tzinfo=UTC)
    fires = due_fires([nightly, weekly], {}, now, timedelta(days=1))
    by_rule = {f.rule: f for f in fires}
    assert by_rule["weekly"].superseded_by is None
    assert by_rule["nightly"].superseded_by == "weekly"


def test_retrain_rules_in_different_slots_do_not_supersede() -> None:
    nightly = _retrain("nightly", "incremental", cron="0 2 * * *")
    weekly = _retrain("weekly", "full", cron="0 3 * * *")
    now = datetime(2026, 12, 8, 4, 0, tzinfo=UTC)
    assert [f.superseded_by for f in due_fires([nightly, weekly], {}, now, timedelta(days=1))] == [
        None,
        None,
    ]


def test_first_incremental_wins_when_no_full_rule_is_due() -> None:
    a, b = _retrain("a", "incremental"), _retrain("b", "incremental")
    fires = due_fires([a, b], {}, datetime(2026, 12, 8, 3, tzinfo=UTC), timedelta(days=1))
    assert [(f.rule, f.superseded_by) for f in fires] == [("a", None), ("b", "a")]


def test_retrain_slots_are_per_spec() -> None:
    one, two = _retrain("r", "full"), _retrain("r", "full", spec="other")
    fires = due_fires([one, two], {}, datetime(2026, 12, 8, 3, tzinfo=UTC), timedelta(days=1))
    assert [f.superseded_by for f in fires] == [None, None]


def test_naive_now_and_negative_catch_up_are_rejected() -> None:
    with pytest.raises(ValueError):
        due_fires([_schedule()], {}, datetime(2026, 12, 7), timedelta(hours=1))
    with pytest.raises(ValueError):
        due_fires([_schedule()], {}, T0, timedelta(minutes=-1))


# -- properties ---------------------------------------------------------------------------------

offsets = st.integers(min_value=0, max_value=3 * 24 * 60).map(lambda m: T0 + m * MINUTE)
catch_ups = st.integers(min_value=0, max_value=12 * 60).map(lambda m: m * MINUTE)
last_fired_values = st.one_of(st.none(), offsets)
schedules = st.sampled_from(
    [_schedule(), _cron("*/7 * * * *"), _cron("0 */3 * * *", timezone="America/Toronto")]
)


@settings(max_examples=150, deadline=None)
@given(schedule=schedules, last=last_fired_values, now=offsets, catch_up=catch_ups)
def test_fires_are_strictly_increasing_and_inside_the_window(
    schedule: Schedule, last: datetime | None, now: datetime, catch_up: timedelta
) -> None:
    fires = due_fires([schedule], {} if last is None else {schedule.key: last}, now, catch_up)
    times = _times(fires)
    assert times == sorted(set(times))
    lower = now - catch_up if last is None else max(last, now - catch_up)
    assert all(lower < t <= now for t in times)


@settings(max_examples=150, deadline=None)
@given(schedule=schedules, last=last_fired_values, now=offsets, catch_up=catch_ups)
def test_replanning_is_idempotent_and_advancing_to_now_leaves_nothing(
    schedule: Schedule, last: datetime | None, now: datetime, catch_up: timedelta
) -> None:
    state = {} if last is None else {schedule.key: last}
    first = due_fires([schedule], state, now, catch_up)
    assert due_fires([schedule], state, now, catch_up) == first
    assert due_fires([schedule], {schedule.key: now}, now, catch_up) == []


@settings(max_examples=100, deadline=None)
@given(schedule=schedules, a=offsets, b=offsets, c=offsets)
def test_planning_in_two_steps_equals_planning_at_once(
    schedule: Schedule, a: datetime, b: datetime, c: datetime
) -> None:
    a, b, c = sorted((a, b, c))
    huge = timedelta(days=30)
    whole = due_fires([schedule], {schedule.key: a}, c, huge)
    first = due_fires([schedule], {schedule.key: a}, b, huge)
    second = due_fires([schedule], {schedule.key: b}, c, huge)
    assert first + second == whole


@settings(max_examples=100, deadline=None)
@given(last=last_fired_values, now=offsets, catch_up=catch_ups)
def test_catch_up_bounds_the_number_of_fires(
    last: datetime | None, now: datetime, catch_up: timedelta
) -> None:
    schedule = _schedule()  # one fire per 10 minutes
    fires = due_fires([schedule], {} if last is None else {schedule.key: last}, now, catch_up)
    assert len(fires) <= catch_up // timedelta(minutes=10) + 1


@pytest.mark.parametrize(
    "broken",
    [
        {"grid": {"kind": "nope"}},
        {"grid_timezone": "Mars/Olympus"},
    ],
)
def test_a_rule_that_cannot_be_planned_is_reported_failed_and_the_others_still_fire(
    broken: dict[str, Any],
) -> None:
    bad = _schedule(name="bad", **broken)
    bad_cron = _schedule(name="badcron", cron="0 * * * *", tick=False, timezone="Mars/Olympus")
    failed: set[tuple[str, str]] = set()
    fires = due_fires(
        [bad, bad_cron, _cron("0 * * * *")],
        {},
        T0 + timedelta(hours=2),
        timedelta(hours=2),
        failed=failed,
    )
    assert {f.rule for f in fires} == {"evaluate"}
    assert failed == {("s", "bad"), ("s", "badcron")}


def test_ticks_every_five_minutes_with_a_catch_up_of_the_tick_lose_no_fires() -> None:
    schedule = _schedule()  # a period every 10 minutes
    tick = timedelta(minutes=5)
    last: dict[tuple[str, str], datetime] = {("s", "tick"): T0}
    seen: list[datetime] = []
    now = T0
    for _ in range(12):
        now += tick
        seen += _times(due_fires([schedule], last, now, tick))
        last[("s", "tick")] = now
    assert seen == [T0 + timedelta(minutes=m) for m in range(2, 60, 10)]
