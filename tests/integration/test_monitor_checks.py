"""Job-health and deadline checks, and alert state, against real Postgres as monitor_role."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import httpx
import psycopg
import pytest

from peyto.monitor import PostgresSink
from peyto.monitor.alerts import PostgresAlertStore, WebhookNotifier
from peyto.monitor.checks.base import LoadedSpec, stored_specs
from peyto.monitor.checks.deadlines import DeadlineMissedCheck
from peyto.monitor.checks.durations import JobDurationsCheck
from peyto.monitor.checks.jobs import HeartbeatAgeCheck, JobFailedCheck, QueueAgeCheck
from peyto.monitor.rules import RuleEngine, load_monitoring_config
from peyto.plugins.discovery import discover_plugins
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
NOW = datetime(2026, 12, 8, 12, tzinfo=UTC)
InsertJob = Callable[..., UUID]


@pytest.fixture
def clean(db: Db) -> Iterator[Db]:
    db["super"].execute(
        "TRUNCATE core.spec_versions, core.specs, core.calendars, forecast.published,"
        " monitoring.data_checks, monitoring.alerts, monitoring.streaks CASCADE"
    )
    yield db


def _failed(db: Db, insert_job: InsertJob, spec: str, kind: str, at: datetime, **kw: Any) -> None:
    insert_job(
        db["super"],
        spec_name=spec,
        kind=kind,
        state="FAILED",
        finished_at=at,
        error="boom",
        **kw,
    )


def test_job_failed_counts_per_spec_and_kind_since_last_check(
    clean: Db, insert_job: InsertJob
) -> None:
    conn = clean["monitor"]
    _failed(clean, insert_job, "a", "predict", NOW - timedelta(minutes=2))
    _failed(clean, insert_job, "a", "predict", NOW - timedelta(minutes=1))
    _failed(clean, insert_job, "a", "train", NOW - timedelta(minutes=1), queue="experiment")
    _failed(clean, insert_job, "a", "predict", NOW - timedelta(hours=3))  # before lookback
    _failed(clean, insert_job, "b", "predict", NOW - timedelta(minutes=1), purpose="adhoc")
    check = JobFailedCheck()
    got = {o.key: o for o in check.run(conn, NOW, [])}
    assert set(got) == {"a/predict", "a/train"}
    assert got["a/predict"].value == 2.0
    assert got["a/predict"].breached
    assert got["a/predict"].spec == "a"
    assert got["a/predict"].details["last_error"] == "boom"
    assert check.run(conn, NOW + timedelta(minutes=5), []) == []  # already reported


def test_heartbeat_age_reports_stalest_running_job(clean: Db, insert_job: InsertJob) -> None:
    conn = clean["monitor"]
    check = HeartbeatAgeCheck(threshold_s=180)
    [idle] = check.run(conn, NOW, [])
    assert (idle.value, idle.breached) == (0.0, False)
    for age in (30, 400):
        insert_job(
            clean["super"],
            state="RUNNING",
            worker_id="w",
            attempts=1,
            started_at=NOW - timedelta(hours=1),
            heartbeat_at=NOW - timedelta(seconds=age),
        )
    [obs] = check.run(conn, NOW, [])
    assert obs.value == 400.0
    assert obs.breached
    assert obs.details["running_jobs"] == 2


def test_queue_age_is_per_queue_and_ignores_blocked_jobs(clean: Db, insert_job: InsertJob) -> None:
    sup = clean["super"]
    insert_job(sup, queue="inference", created_at=NOW - timedelta(minutes=20))
    insert_job(sup, queue="inference", created_at=NOW - timedelta(minutes=5))
    insert_job(sup, queue="monitoring", kind="evaluate", created_at=NOW - timedelta(minutes=1))
    insert_job(  # deferred: not claimable yet
        sup,
        queue="experiment",
        kind="train",
        created_at=NOW - timedelta(hours=2),
        not_before=NOW + timedelta(hours=1),
    )
    got = {o.key: o for o in QueueAgeCheck(threshold_s=600).run(clean["monitor"], NOW, [])}
    assert got["inference"].value == 1200.0
    assert got["inference"].breached
    assert got["monitoring"].value == 60.0
    assert not got["monitoring"].breached
    assert got["experiment"].value == 0.0


def test_queue_age_counts_from_when_the_job_became_runnable(
    clean: Db, insert_job: InsertJob
) -> None:
    sup = clean["super"]
    upstream = insert_job(
        sup,
        queue="experiment",
        kind="backtest",
        state="SUCCEEDED",
        created_at=NOW - timedelta(hours=2),
        finished_at=NOW - timedelta(seconds=90),
    )
    insert_job(  # created hours ago, but only runnable since its upstream finished
        sup,
        queue="experiment",
        kind="train",
        created_at=NOW - timedelta(hours=3),
        depends_on=[upstream],
    )
    insert_job(  # created hours ago, but deferred until 30 minutes ago
        sup,
        queue="monitoring",
        kind="evaluate",
        created_at=NOW - timedelta(hours=3),
        not_before=NOW - timedelta(minutes=30),
    )
    got = {o.key: o.value for o in QueueAgeCheck(threshold_s=600).run(clean["monitor"], NOW, [])}
    assert got["experiment"] == 90.0
    assert got["monitoring"] == 1800.0


def _spec(name: str) -> ForecastSpec:
    return ForecastSpec.model_validate(
        {
            "metadata": {"name": name, "owner": "ds"},
            "data": {
                "series_keys": ["entity_id"],
                "target": {"feature_view": "target_daily", "column": "y"},
                "features": {
                    "feast_project": "forecasting",
                    "feature_service": "forecast_daily_v1",
                    "history": {"feature_view": "target_recent", "column": "y_window"},
                    "history_window": 30,
                },
            },
            "time": {
                "timezone": "UTC",
                "grid": {"kind": "fixed", "every": "1d"},
                "data_lag": "1h",
                "runs": [
                    {"name": "daily", "on": "period", "steps": ["predict"], "deadline": "30m"},
                    {"name": "nodl", "on": "period", "steps": ["predict"]},
                    {"name": "weekly", "cron": "0 6 * * 1", "steps": ["train"], "deadline": "1h"},
                ],
            },
            "model": {
                "plugin": "seasonal_naive",
                "plugin_version": ">=0.1,<1",
                "params": {"season_length": 5},
                "quantiles": [0.5],
            },
            "horizon": {"steps": 3},
            "backtest": {
                "strategy": "expanding",
                "n_origins": 2,
                "step": 1,
                "metrics": ["wape"],
            },
            "monitoring": {"actuals": {"feature_service": "labels_daily_v1"}},
        }
    )


def _specs(db: Db) -> list[LoadedSpec]:
    return stored_specs(db["monitor"])


def _publish(db: Db, spec: str, origin: datetime) -> None:
    db["super"].execute(
        "INSERT INTO forecast.published (spec, origin, job_id, attempt, model_version, n_rows)"
        " VALUES (%s, %s, gen_random_uuid(), 1, 1, 1)",
        (spec, origin),
    )


def test_deadline_missed_is_one_observation_per_rule_listing_the_unpublished_origins(
    clean: Db,
) -> None:
    SpecStore().register(
        clean["api"], _spec("dl"), submitted_by="t", plugins=discover_plugins(), at=NOW
    )
    clean["super"].execute(
        "UPDATE core.spec_versions SET created_at = %s", (NOW - timedelta(days=30),)
    )
    _publish(clean, "dl", datetime(2026, 12, 6, tzinfo=UTC))
    # Origin d is due at d + 1 day + 1h + 30m. now = 12-08 12:00, lookback 3 days.
    check = DeadlineMissedCheck(lookback=timedelta(days=3))
    [obs] = check.run(clean["monitor"], NOW, _specs(clean))
    assert (obs.check, obs.key, obs.spec, obs.breached) == (
        "deadline_missed",
        "dl/daily",
        "dl",
        True,
    )
    assert obs.value == 2.0
    assert [m["origin"] for m in obs.details["missed"]] == [  # newest first
        "2026-12-07T00:00:00+00:00",
        "2026-12-05T00:00:00+00:00",
    ]
    assert obs.details["rule"] == "daily" and not obs.details["truncated"]
    assert obs.details["missed"][0]["deadline"] == "2026-12-08T01:30:00+00:00"
    assert (
        obs.details["max_overdue_s"]
        == (NOW - datetime(2026, 12, 6, 1, 30, tzinfo=UTC)).total_seconds()
    )

    _publish(clean, "dl", datetime(2026, 12, 7, tzinfo=UTC))
    [after] = check.run(clean["monitor"], NOW, _specs(clean))
    assert after.value == 1.0
    assert [m["origin"] for m in after.details["missed"]] == ["2026-12-05T00:00:00+00:00"]
    _publish(clean, "dl", datetime(2026, 12, 5, tzinfo=UTC))
    assert check.run(clean["monitor"], NOW, _specs(clean)) == []


def test_deadline_work_is_bounded_and_the_listing_is_capped(
    clean: Db, monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.monitor.checks import deadlines

    SpecStore().register(
        clean["api"], _spec("dl"), submitted_by="t", plugins=discover_plugins(), at=NOW
    )
    clean["super"].execute(
        "UPDATE core.spec_versions SET created_at = %s", (NOW - timedelta(days=400),)
    )
    monkeypatch.setattr(deadlines, "MAX_PERIODS", 30)
    monkeypatch.setattr(deadlines, "MAX_LISTED", 5)
    [obs] = DeadlineMissedCheck(lookback=timedelta(days=365)).run(
        clean["monitor"], NOW, _specs(clean)
    )
    assert 29.0 <= obs.value <= 30.0  # the newest 30 periods (one not due yet), not the year
    assert len(obs.details["missed"]) == 5 and obs.details["truncated"] is True
    assert obs.details["missed"][0]["origin"] == "2026-12-07T00:00:00+00:00"


def test_deadline_ignores_history_before_the_spec_was_registered(clean: Db) -> None:
    SpecStore().register(
        clean["api"], _spec("dl"), submitted_by="t", plugins=discover_plugins(), at=NOW
    )
    clean["super"].execute(
        "UPDATE core.spec_versions SET created_at = %s", (datetime(2026, 12, 7, 12, tzinfo=UTC),)
    )
    [obs] = DeadlineMissedCheck(lookback=timedelta(days=3)).run(
        clean["monitor"], NOW, _specs(clean)
    )
    assert [m["origin"] for m in obs.details["missed"]] == ["2026-12-07T00:00:00+00:00"]


def test_job_failures_alert_once_across_restarts(
    clean: Db, insert_job: InsertJob, connect_as: Any
) -> None:
    posts: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posts.append(json.loads(request.content))
        return httpx.Response(204)

    config = load_monitoring_config(
        "webhook: ${H}\nrules: [{name: failed, check: job_failed, threshold: 0}]",
        {"H": "https://hook.test/x"},
    )
    clock = [NOW]
    sink = PostgresSink(lambda: connect_as("monitor_role"))

    def cycle() -> None:  # a "new process" every time: new store, notifier, check and engine
        engine = RuleEngine(
            config,
            PostgresAlertStore(clean["monitor"]),
            WebhookNotifier(transport=httpx.MockTransport(handler)),
            sink,
            lambda: clock[0],
        )
        engine.run_cycle(clean["monitor"], [JobFailedCheck()], [])

    _failed(clean, insert_job, "a", "predict", NOW - timedelta(minutes=1))
    cycle()
    assert [p["state"] for p in posts] == ["open"]
    assert posts[0]["key"] == "a/predict"
    assert set(posts[0]) == {
        "rule",
        "key",
        "state",
        "severity",
        "first_seen",
        "last_seen",
        "details",
    }
    # The restarted check does not report the same failure again: the alert resolves once.
    clock[0] = NOW + timedelta(minutes=5)
    cycle()
    assert [p["state"] for p in posts] == ["open", "resolved"]
    clock[0] = NOW + timedelta(minutes=10)
    cycle()
    clock[0] = NOW + timedelta(hours=2)
    cycle()
    assert [p["state"] for p in posts] == ["open", "resolved"]  # never re-opened
    rows = (
        clean["super"]
        .execute("SELECT state, first_seen, resolved_at FROM monitoring.alerts")
        .fetchall()
    )
    assert rows == [("resolved", NOW, NOW + timedelta(minutes=5))]
    count = (
        clean["super"]
        .execute("SELECT count(*) FROM monitoring.data_checks WHERE check_name = 'job_failed'")
        .fetchone()
    )
    assert count == (1,)

    _failed(clean, insert_job, "a", "predict", NOW + timedelta(hours=2, minutes=-1))
    clock[0] = NOW + timedelta(hours=2, minutes=1)
    cycle()  # a failure after the watermark is new
    assert [p["state"] for p in posts] == ["open", "resolved", "open"]


def test_webhook_outage_leaves_alert_open_in_postgres(clean: Db, insert_job: InsertJob) -> None:
    up = [False]
    posts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if not up[0]:
            return httpx.Response(503)
        posts.append(json.loads(request.content)["state"])
        return httpx.Response(200)

    config = load_monitoring_config(
        "webhook: https://hook.test/x\nrules: [{name: failed, check: job_failed, threshold: 0}]", {}
    )
    store = PostgresAlertStore(clean["monitor"])
    engine = RuleEngine(
        config, store, WebhookNotifier(transport=httpx.MockTransport(handler)), None, lambda: NOW
    )
    _failed(clean, insert_job, "a", "predict", NOW - timedelta(minutes=1))
    check = JobFailedCheck()
    engine.run_cycle(clean["monitor"], [check], [])
    assert [r.state for r in store.open_alerts()] == ["open"]
    assert len(store.undelivered()) == 1
    up[0] = True
    engine.run_cycle(clean["monitor"], [check], [])
    # Delivered late (open), then the failure is no longer reported, so it resolves.
    assert posts == ["open", "resolved"]
    assert store.undelivered() == []


def test_alerts_unique_open_index_rejects_second_open_row(clean: Db) -> None:
    store = PostgresAlertStore(clean["monitor"])
    from peyto.monitor.alerts import AlertRecord

    rec = AlertRecord("r", "k", "open", NOW, NOW)
    assert store.open(rec)
    assert not store.open(rec)


def test_streaks_round_trip_through_postgres(clean: Db) -> None:
    store = PostgresAlertStore(clean["monitor"])
    store.save_streaks({("r", "k"): 1, ("r", "j"): 2}, [], NOW)
    assert store.streaks() == {("r", "k"): 1, ("r", "j"): 2}
    store.save_streaks({("r", "k"): 2}, [("r", "j")], NOW)
    assert PostgresAlertStore(clean["monitor"]).streaks() == {("r", "k"): 2}


def _run_row(
    db: Db, job_id: UUID, attempt: int, *, seconds: float, outcome: str, ended: datetime, **kw: Any
) -> None:
    db["super"].execute(
        "INSERT INTO core.runs (job_id, attempt, worker_id, as_of, started_at, finished_at,"
        " outcome, preempted) VALUES (%s, %s, 'w', %s, %s, %s, %s, %s)",
        (
            job_id,
            attempt,
            ended,
            ended - timedelta(seconds=seconds),
            ended,
            outcome,
            kw.get("preempted", False),
        ),
    )


def test_job_durations_reports_percentiles_per_queue_and_kind(
    clean: Db, insert_job: InsertJob
) -> None:
    for i, secs in enumerate([10, 20, 30, 40, 100], start=1):
        job = insert_job(clean["super"], kind="train", queue="experiment", state="SUCCEEDED")
        _run_row(clean, job, 1, seconds=secs, outcome="SUCCEEDED", ended=NOW - timedelta(hours=i))
    old = insert_job(clean["super"], kind="train", queue="experiment", state="SUCCEEDED")
    _run_row(clean, old, 1, seconds=9999, outcome="SUCCEEDED", ended=NOW - timedelta(days=8))
    pre = insert_job(clean["super"], kind="train", queue="experiment")
    _run_row(
        clean,
        pre,
        1,
        seconds=5000,
        outcome="preempted",
        ended=NOW - timedelta(hours=1),
        preempted=True,
    )
    pred = insert_job(clean["super"], kind="predict", queue="inference", state="SUCCEEDED")
    _run_row(clean, pred, 1, seconds=2, outcome="SUCCEEDED", ended=NOW - timedelta(hours=1))
    check = JobDurationsCheck({"experiment": 60}, cap=105, refresh=timedelta(0))
    assert not check.run(clean["monitor"], NOW, [])[0].breached  # one scan does not confirm
    obs = {o.key: o for o in check.run(clean["monitor"], NOW, [])}
    assert set(obs) == {"experiment/train", "inference/predict"}
    train = obs["experiment/train"]
    assert train.details["n"] == 5
    assert train.details["p50_s"] == 30
    assert train.details["p95_s"] == pytest.approx(88)  # 40 + 0.8 * (100 - 40)
    assert train.details["max_s"] == 100  # the 8-day-old run and the preempted run are excluded
    assert train.details["preemptions"] == 1
    assert train.breached is True
    assert "worker-exp: train p95 1m28s > drain 60s" in train.details["message"]
    assert train.details["recommended_drain_seconds"] == 105
    assert obs["inference/predict"].breached is False  # no drain window known for it


def test_job_durations_reuses_its_scan_between_refreshes(clean: Db, insert_job: InsertJob) -> None:
    job = insert_job(clean["super"], kind="train", queue="experiment", state="SUCCEEDED")
    _run_row(clean, job, 1, seconds=10, outcome="SUCCEEDED", ended=NOW - timedelta(hours=1))
    check = JobDurationsCheck({"experiment": 60})
    first = check.run(clean["monitor"], NOW, [])
    again = check.run(clean["monitor"], NOW + timedelta(minutes=1), [])
    assert [o.key for o in first] == [o.key for o in again] == ["experiment/train"]


def test_job_durations_flags_a_kind_that_is_only_ever_preempted(
    clean: Db, insert_job: InsertJob
) -> None:
    for i in range(3):
        job = insert_job(clean["super"], kind="train", queue="experiment")
        _run_row(
            clean,
            job,
            1,
            seconds=95,
            outcome="preempted",
            ended=NOW - timedelta(hours=i + 1),
            preempted=True,
        )
    check = JobDurationsCheck({"experiment": 90}, refresh=timedelta(0))
    check.run(clean["monitor"], NOW, [])
    (obs,) = check.run(clean["monitor"], NOW, [])
    assert obs.key == "experiment/train" and obs.value is None
    assert obs.breached is True
    assert obs.details["message"].startswith(
        "worker-exp: train: 0 finished, 3 preempted at the 90s drain"
    )
