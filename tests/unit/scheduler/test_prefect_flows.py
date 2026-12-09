"""The optional Prefect profile: deployments build, and a flow run sends the same chains."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest

from peyto.scheduler.client import ChainCreated, ScheduleSnapshot
from peyto.scheduler.tick import run_rule
from peyto.schedules import Schedule

prefect_flows = pytest.importorskip("peyto.scheduler.prefect_flows")

POLL = timedelta(seconds=60)


def _entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "spec": "s",
        "name": "tick",
        "cron": "* * * * *",
        "timezone": "UTC",
        "steps": ["predict"],
        "tick": True,
        "kind": "run",
        "grid": {"kind": "fixed", "every": "10m"},
        "grid_timezone": "UTC",
        "data_lag": "2m",
    }
    entry.update(overrides)
    return entry


def _schedules() -> list[Schedule]:
    return [
        Schedule.model_validate(_entry()),
        Schedule.model_validate(
            _entry(
                name="nightly-eval",
                cron="0 2 * * *",
                timezone="Europe/Berlin",
                steps=["evaluate"],
                tick=False,
            )
        ),
        Schedule.model_validate(
            _entry(
                name="weekly",
                cron="0 3 * * 1",
                steps=["retrain"],
                tick=False,
                kind="retrain",
                retrain={"rule": "weekly", "strategy": "full", "promotion": "auto"},
            )
        ),
    ]


def test_one_deployment_per_rule_named_after_spec_and_rule() -> None:
    deployments = prefect_flows.build_deployments(_schedules(), "http://api:8000", POLL)
    assert [d.name for d in deployments] == ["s--tick", "s--nightly-eval", "s--weekly"]
    assert all(d.parameters["api_url"] == "http://api:8000" for d in deployments)
    assert [(d.parameters["spec"], d.parameters["rule"]) for d in deployments] == [
        ("s", "tick"),
        ("s", "nightly-eval"),
        ("s", "weekly"),
    ]


def test_cron_rules_keep_their_cron_and_zone_and_period_rules_poll() -> None:
    period, evaluate, retrain = prefect_flows.build_deployments(
        _schedules(), "http://api:8000", POLL
    )
    cron = evaluate.schedules[0].schedule
    assert (cron.cron, cron.timezone) == ("0 2 * * *", "Europe/Berlin")
    assert retrain.schedules[0].schedule.cron == "0 3 * * 1"
    assert period.schedules[0].schedule.interval == POLL


def test_catch_up_is_one_minute_for_cron_rules_and_twice_the_poll_for_period_rules() -> None:
    period, evaluate, _ = prefect_flows.build_deployments(_schedules(), "http://api:8000", POLL)
    assert period.parameters["catch_up_seconds"] == 120
    assert evaluate.parameters["catch_up_seconds"] == 60


class _FakeClient:
    def __init__(self, schedules: list[Schedule]) -> None:
        self._schedules = schedules
        self.posts: list[tuple[str, tuple[str, ...], datetime, Any]] = []

    def schedules(self, spec: str | None = None) -> ScheduleSnapshot:
        return ScheduleSnapshot(self._schedules, {})

    def post_chain(
        self,
        spec: str,
        steps: Any,
        *,
        scheduled_at: datetime,
        retrain: Any = None,
        rule: str | None = None,
    ) -> ChainCreated:
        self.posts.append((spec, tuple(steps), scheduled_at, retrain))
        return ChainCreated(chain_id=uuid4(), origin=scheduled_at, created=True)


def test_a_flow_run_sends_the_same_chain_the_builtin_planner_would() -> None:
    client = _FakeClient(_schedules())
    now = datetime(2026, 12, 7, 2, 2, tzinfo=UTC)  # period 01:50-02:00 ends, plus the 2m lag
    report = run_rule(client, "s", "tick", now, timedelta(seconds=120))
    assert report.created == 1
    ((spec, steps, at, retrain),) = client.posts
    assert (spec, steps, retrain) == ("s", ("predict",), None)
    assert at == now


def test_a_flow_run_of_a_retrain_rule_sends_the_rule_payload() -> None:
    client = _FakeClient(_schedules())
    now = datetime(2026, 12, 7, 3, 0, tzinfo=UTC)  # a Monday
    run_rule(client, "s", "weekly", now, timedelta(seconds=60))
    ((_, steps, _, retrain),) = client.posts
    assert steps == ("backtest", "train")
    assert retrain.rule == "weekly" and retrain.strategy == "full"
