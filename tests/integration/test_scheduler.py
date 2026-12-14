"""The scheduler against the real API app and Postgres: ticks, cron, retrain and backfill."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings, make_key  # noqa: F401
from api_job_support import simulate_ticks, spec_content

from peyto.scheduler import ApiClient, FireState
from peyto.scheduler.client import ScheduleSnapshot
from peyto.scheduler.tick import BackfillError, TickReport, backfill, run_tick

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
CATCH_UP = timedelta(hours=2)
# 10-minute grid, 1h lag: instants 13:10, 13:20, 13:30 map to origins 12:00, 12:10, 12:20.
START = datetime(2026, 12, 7, 13, 5, tzinfo=UTC)
END = START + timedelta(minutes=30)


class ScopedClient(ApiClient):
    """An ApiClient that sees only one spec's schedules (the database keeps every test's specs)."""

    spec: str = ""

    def schedules(self, spec: str | None = None) -> ScheduleSnapshot:
        return super().schedules(spec or self.spec)


def _register(client: Any, runs: list[dict[str, Any]], retrain: Any = None) -> str:
    name = f"sch_{uuid4().hex[:10]}"
    content = spec_content(name)
    content["time"]["runs"] = runs
    if retrain is not None:
        content["retrain"] = retrain
    resp = client.post("/v1/specs", json=content)
    assert resp.status_code == 201, resp.text
    return name


@pytest.fixture
def make_scheduler(api_client: ApiClientFactory, db: Db) -> Any:  # noqa: F811
    def factory(
        roles: tuple[str, ...] = ("service",), runs: list[dict[str, Any]] | None = None, **kw: Any
    ) -> tuple[ScopedClient, str]:
        modeler = api_client(("modeler",))
        name = _register(
            modeler, runs or [{"name": "tick", "on": "period", "steps": ["predict"]}], **kw
        )
        key = make_key(db["api"], f"scheduler-{uuid4().hex[:6]}", list(roles))
        client = ScopedClient("http://testserver", key, http=api_client(None), retries=1)
        client.spec = name
        return client, name

    return factory


def _chains(db: Db, spec: str) -> list[tuple[Any, ...]]:
    return (
        db["super"]
        .execute(
            "SELECT origin, steps, purpose, scheduled_at FROM core.chains"
            " WHERE spec_name = %s ORDER BY origin",
            (spec,),
        )
        .fetchall()
    )


def _simulate(client: ApiClient, state: FireState, start: datetime, end: datetime) -> TickReport:
    return simulate_ticks(client, state, start, end, CATCH_UP)


def test_ten_minute_spec_over_thirty_simulated_minutes_gives_three_chains(
    make_scheduler: Any, db: Db
) -> None:
    client, spec = make_scheduler()
    state = FireState()
    state.advance((spec, "tick"), START)
    report = _simulate(client, state, START, END)
    assert (report.created, report.collapsed) == (3, 0)
    chains = _chains(db, spec)
    assert [c[0] for c in chains] == [
        datetime(2026, 12, 7, 12, 0, tzinfo=UTC) + timedelta(minutes=10 * i) for i in range(3)
    ]
    assert {(tuple(c[1]), c[2]) for c in chains} == {(("predict",), "official")}
    assert [c[3] for c in chains] == [START + timedelta(minutes=5 + 10 * i) for i in range(3)]


def test_a_duplicate_tick_creates_no_new_chain(make_scheduler: Any, db: Db) -> None:
    client, spec = make_scheduler()
    state = FireState()
    state.advance((spec, "tick"), START)
    run_tick(client, state, END, CATCH_UP)
    assert len(_chains(db, spec)) == 3
    again = run_tick(client, state, END, CATCH_UP)  # same instant: nothing is due
    assert (again.created, again.collapsed) == (0, 0)
    # State lost: the same window is planned again and the API collapses every chain.
    lost = FireState()
    lost.advance((spec, "tick"), START)
    replay = run_tick(client, lost, END, CATCH_UP)
    assert (replay.created, replay.collapsed) == (0, 3)
    assert len(_chains(db, spec)) == 3


def test_a_cron_evaluate_rule_fires_at_its_time(make_scheduler: Any, db: Db) -> None:
    client, spec = make_scheduler(
        runs=[{"name": "hourly", "cron": "0 * * * *", "steps": ["evaluate"]}]
    )
    state = FireState()
    start = datetime(2026, 12, 7, 12, 30, tzinfo=UTC)
    state.advance((spec, "hourly"), start)
    report = _simulate(client, state, start, start + timedelta(hours=1))
    assert report.created == 1
    ((origin, steps, purpose, scheduled_at),) = _chains(db, spec)
    assert (list(steps), purpose) == (["evaluate"], "official")
    assert scheduled_at == datetime(2026, 12, 7, 13, 0, tzinfo=UTC)
    assert origin == datetime(2026, 12, 7, 11, 50, tzinfo=UTC)


def test_cron_retrain_fires_backtest_and_train_with_the_rule_window(
    make_scheduler: Any, db: Db
) -> None:
    rules = [
        {
            "name": "nightly",
            "strategy": "incremental",
            "cron": "0 2 * * *",
            "budget": {"epochs": 3},
        },
        {"name": "weekly", "strategy": "full", "cron": "0 2 * * *", "window": "30d"},
    ]
    client, spec = make_scheduler(retrain=rules)
    state = FireState()
    start = datetime(2026, 12, 7, 1, 30, tzinfo=UTC)
    state.advance((spec, "tick"), start + timedelta(hours=1))  # keep the period rule out of it
    report = _simulate(client, state, start, start + timedelta(hours=1))
    assert (report.created, report.superseded) == (1, 1)  # RET-5: weekly beat nightly
    jobs = (
        db["super"]
        .execute(
            "SELECT kind, purpose, payload FROM core.jobs WHERE spec_name = %s ORDER BY kind",
            (spec,),
        )
        .fetchall()
    )
    assert [(kind, purpose) for kind, purpose, _ in jobs] == [
        ("backtest", "adhoc"),
        ("train", "adhoc"),
    ]
    for _, _, payload in jobs:
        assert payload["rule"] == "weekly" and payload["window"] == "30d"
        assert payload["strategy"] == "full" and payload["trigger"] == "cron"


def test_backfill_creates_one_chain_per_grid_period(make_scheduler: Any, db: Db) -> None:
    client, spec = make_scheduler()
    start = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
    results = backfill(client, spec, start, start + timedelta(minutes=30))
    assert [r.created for r in results] == [True] * 3
    assert [c[0] for c in _chains(db, spec)] == [
        start + timedelta(minutes=10 * i) for i in range(3)
    ]
    again = backfill(client, spec, start, start + timedelta(minutes=30))
    assert [r.created for r in again] == [False] * 3
    assert len(_chains(db, spec)) == 3
    pinned = (
        db["super"]
        .execute(
            "SELECT as_of, pin_as_of FROM core.jobs WHERE spec_name = %s ORDER BY origin", (spec,)
        )
        .fetchall()
    )
    assert pinned[0] == (start + timedelta(minutes=10) + timedelta(hours=1), True)


def test_backfill_needs_one_period_rule(make_scheduler: Any) -> None:
    client, spec = make_scheduler(
        runs=[{"name": "hourly", "cron": "0 * * * *", "steps": ["evaluate"]}]
    )
    with pytest.raises(BackfillError, match="no on: period"):
        backfill(client, spec, START, END)


def test_a_rejected_fire_is_logged_and_skipped_not_retried(make_scheduler: Any, db: Db) -> None:
    client, spec = make_scheduler(roles=("viewer",))  # may read schedules, may not create chains
    state = FireState()
    state.advance((spec, "tick"), START)
    report = run_tick(client, state, END, CATCH_UP)
    assert (report.created, report.rejected, report.unavailable) == (0, 3, False)
    assert _chains(db, spec) == []
    assert state.last_fired[(spec, "tick")] == END


def test_a_materialize_then_predict_rule_fires_and_ticks_in_one_period_collapse(
    make_scheduler: Any, db: Db
) -> None:
    client, spec = make_scheduler(
        runs=[{"name": "tick", "on": "period", "steps": ["materialize", "predict"]}]
    )
    first = client.post_chain(spec, ["materialize", "predict"], scheduled_at=START, rule="tick")
    again = client.post_chain(
        spec,
        ["materialize", "predict"],
        scheduled_at=START + timedelta(minutes=1),
        rule="tick",
    )
    assert first.created and not again.created and first.chain_id == again.chain_id
    assert [c[1] for c in _chains(db, spec)] == [["materialize", "predict"]]
    kinds = (
        db["super"]
        .execute(
            "SELECT kind FROM core.jobs WHERE chain_id = %s",
            (first.chain_id,),
        )
        .fetchall()
    )
    assert sorted(k[0] for k in kinds) == ["materialize", "predict"]
