"""Chain creation: tick collapse, origin rules, cross-queue order, propagation, resend."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

import psycopg
import pytest
from psycopg.rows import dict_row

from peyto.jobqueue import QueueClient
from peyto.jobqueue.chains import (
    InvalidOriginError,
    create_chain,
    derive_chain_status,
)
from peyto.timegrid import CalendarGrid, FixedGrid

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]

# Same market calendar as tests/unit/timegrid/conftest.py: weekdays Nov 2026 - Jan 2027,
# Christmas and Boxing Day observed. Built locally so this module needs no unit fixtures.
HOLIDAYS = {date(2026, 12, 25), date(2026, 12, 28)}
TORONTO = ZoneInfo("America/Toronto")
LAG_6H = timedelta(hours=6)
LAG_2M = timedelta(minutes=2)
MONDAY = datetime(2026, 12, 7, tzinfo=TORONTO)  # local midnight, a daily period start


def _market_days() -> list[date]:
    d, out = date(2026, 11, 2), []
    while d <= date(2027, 1, 31):
        if d.weekday() < 5 and d not in HOLIDAYS:
            out.append(d)
        d += timedelta(days=1)
    return out


@pytest.fixture
def daily_grid() -> CalendarGrid:
    return CalendarGrid(_market_days(), tz="America/Toronto")


@pytest.fixture
def ten_min_grid() -> FixedGrid:
    return FixedGrid(timedelta(minutes=10), "UTC")


def _row(db: Db, table: str, row_id: UUID) -> dict[str, Any]:
    with db["super"].cursor(row_factory=dict_row) as cur:
        cur.execute(f"SELECT * FROM {table} WHERE id = %s", (row_id,))
        row = cur.fetchone()
    assert row is not None
    return row


def _job(db: Db, job_id: UUID) -> dict[str, Any]:
    return _row(db, "core.jobs", job_id)


def _chain(db: Db, chain_id: UUID) -> dict[str, Any]:
    return _row(db, "core.chains", chain_id)


def _count(db: Db, table: str) -> int:
    row = db["super"].execute(f"SELECT count(*) FROM {table}").fetchone()
    assert row is not None
    return int(row[0])


def _db_now(db: Db) -> datetime:
    # Server clock, not the host's: the Docker VM clock can drift.
    row = db["super"].execute("SELECT now()").fetchone()
    assert row is not None
    return row[0]


def _expire(db: Db, job_id: UUID) -> None:
    """Backdate the heartbeat as superuser: workers cannot UPDATE (that is the fence)."""
    db["super"].execute(
        "UPDATE core.jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = %s", (job_id,)
    )


def test_ten_ticks_collapse_onto_one_chain(db: Db, ten_min_grid: FixedGrid) -> None:
    # The 10:10 bar completes at 10:20 + 2m lag = 10:22 and stays the last complete bar
    # until 10:32, so every tick in [10:22, 10:32) derives origin 10:10.
    start = datetime(2026, 12, 8, 10, 22, 5, tzinfo=UTC)
    ticks = [start + timedelta(seconds=65 * i) for i in range(10)]  # 10:22:05 .. 10:31:50
    results = [
        create_chain(
            db["api"],
            spec_name="s",
            steps=["predict"],
            grid=ten_min_grid,
            data_lag=LAG_2M,
            scheduled_at=t,
        )
        for t in ticks
    ]
    assert results[0].created is True
    assert all(r.created is False for r in results[1:])
    assert len({r.chain_id for r in results}) == 1
    assert len({r.job_ids for r in results}) == 1
    assert len(results[0].job_ids) == 1
    assert _count(db, "core.chains") == 1
    assert _count(db, "core.jobs") == 1
    chain = _chain(db, results[0].chain_id)
    assert chain["origin"] == datetime(2026, 12, 8, 10, 10, tzinfo=UTC)
    assert chain["scheduled_at"] == ticks[0]
    # First tick after the 10:20 bar completes (10:30 + 2m) opens the next chain.
    nxt = create_chain(
        db["api"],
        spec_name="s",
        steps=["predict"],
        grid=ten_min_grid,
        data_lag=LAG_2M,
        scheduled_at=datetime(2026, 12, 8, 10, 32, tzinfo=UTC),
    )
    assert nxt.created is True
    assert nxt.chain_id != results[0].chain_id
    assert nxt.job_ids != results[0].job_ids
    assert _chain(db, nxt.chain_id)["origin"] == datetime(2026, 12, 8, 10, 20, tzinfo=UTC)


DAILY_CASES = [
    # Tuesday 06:15 Toronto: Monday's bar ended at midnight + 6h lag = 06:00.
    (datetime(2026, 12, 8, 6, 15, tzinfo=TORONTO), datetime(2026, 12, 7, 5, 0, tzinfo=UTC)),
    # Tuesday 20:00 Toronto is Wednesday in UTC; Tuesday's bar is not complete yet.
    (datetime(2026, 12, 8, 20, 0, tzinfo=TORONTO), datetime(2026, 12, 7, 5, 0, tzinfo=UTC)),
    # After the long weekend (Fri 25 and Mon 28 holidays) the last complete bar is Thursday.
    (datetime(2026, 12, 29, 6, 15, tzinfo=TORONTO), datetime(2026, 12, 24, 5, 0, tzinfo=UTC)),
]


@pytest.mark.parametrize(("scheduled_at", "expected"), DAILY_CASES)
def test_daily_market_origin_rules(
    db: Db, daily_grid: CalendarGrid, scheduled_at: datetime, expected: datetime
) -> None:
    res = create_chain(
        db["api"],
        spec_name="s",
        steps=["predict"],
        grid=daily_grid,
        data_lag=LAG_6H,
        scheduled_at=scheduled_at,
    )
    assert _chain(db, res.chain_id)["origin"] == expected


def test_ten_min_origin_rule(db: Db, ten_min_grid: FixedGrid) -> None:
    res = create_chain(
        db["api"],
        spec_name="s",
        steps=["predict"],
        grid=ten_min_grid,
        data_lag=LAG_2M,
        scheduled_at=datetime(2026, 12, 8, 10, 23, tzinfo=UTC),
    )
    assert _chain(db, res.chain_id)["origin"] == datetime(2026, 12, 8, 10, 10, tzinfo=UTC)


def test_origin_not_a_period_start_refused(db: Db, ten_min_grid: FixedGrid) -> None:
    with pytest.raises(InvalidOriginError):
        create_chain(
            db["api"],
            spec_name="s",
            steps=["predict"],
            grid=ten_min_grid,
            data_lag=LAG_2M,
            origin=datetime(2026, 12, 8, 10, 15, tzinfo=UTC),
        )
    assert _count(db, "core.chains") == 0
    assert _count(db, "core.jobs") == 0


def test_holiday_origin_refused(db: Db, daily_grid: CalendarGrid) -> None:
    with pytest.raises(InvalidOriginError):
        create_chain(
            db["api"],
            spec_name="s",
            steps=["predict"],
            grid=daily_grid,
            data_lag=LAG_6H,
            origin=datetime(2026, 12, 25, tzinfo=TORONTO),
        )
    assert _count(db, "core.chains") == 0


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {
            "scheduled_at": datetime(2026, 12, 8, 10, 23, tzinfo=UTC),
            "origin": datetime(2026, 12, 8, 10, 10, tzinfo=UTC),
        },
    ],
    ids=["neither", "both"],
)
def test_exactly_one_of_scheduled_at_or_origin(
    db: Db, ten_min_grid: FixedGrid, extra: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        create_chain(
            db["api"],
            spec_name="s",
            steps=["predict"],
            grid=ten_min_grid,
            data_lag=LAG_2M,
            **extra,
        )


def test_unknown_step_refused(db: Db, ten_min_grid: FixedGrid) -> None:
    with pytest.raises(ValueError, match="unknown step"):
        create_chain(
            db["api"],
            spec_name="s",
            steps=["predict", "bogus"],
            grid=ten_min_grid,
            data_lag=LAG_2M,
            origin=datetime(2026, 12, 8, 10, 10, tzinfo=UTC),
        )
    assert _count(db, "core.jobs") == 0


def test_backfill_chain_orders_across_queues(db: Db, daily_grid: CalendarGrid) -> None:
    res = create_chain(
        db["api"],
        spec_name="s",
        steps=["predict", "evaluate"],
        grid=daily_grid,
        data_lag=LAG_6H,
        origin=MONDAY,
        submitted_by="tester",
    )
    assert res.created is True
    predict_id, evaluate_id = res.job_ids
    chain = _chain(db, res.chain_id)
    assert chain["scheduled_at"] is None  # backfill submitted by origin
    assert chain["origin"] == MONDAY.astimezone(UTC)
    assert chain["steps"] == ["predict", "evaluate"]
    assert chain["job_ids"] == [predict_id, evaluate_id]
    assert chain["submitted_by"] == "tester"
    predict, evaluate = _job(db, predict_id), _job(db, evaluate_id)
    assert (predict["queue"], predict["kind"]) == ("inference", "predict")
    assert (evaluate["queue"], evaluate["kind"]) == ("monitoring", "evaluate")
    assert evaluate["depends_on"] == [predict_id]
    assert predict["chain_id"] == res.chain_id
    inf, monitor = QueueClient(db["inf"]), QueueClient(db["monitor"])
    assert monitor.claim("monitoring", "mon") is None  # predict still PENDING
    lease = inf.claim("inference", "w")
    assert lease is not None and lease.job.id == predict_id
    assert monitor.claim("monitoring", "mon") is None  # RUNNING is not SUCCEEDED
    assert inf.finish(lease, "SUCCEEDED") is True
    got = monitor.claim("monitoring", "mon")
    assert got is not None and got.job.id == evaluate_id


def test_failed_step_propagates_and_chain_status_failed(db: Db, daily_grid: CalendarGrid) -> None:
    res = create_chain(
        db["api"],
        spec_name="s",
        steps=["predict", "evaluate"],
        grid=daily_grid,
        data_lag=LAG_6H,
        origin=MONDAY,
    )
    predict_id, evaluate_id = res.job_ids
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w")
    assert lease is not None and lease.job.id == predict_id
    assert inf.finish(lease, "FAILED", error="boom") is True
    assert _job(db, evaluate_id)["state"] == "UPSTREAM_FAILED"
    states = [_job(db, job_id)["state"] for job_id in res.job_ids]
    assert derive_chain_status(states) == "FAILED"
    assert QueueClient(db["monitor"]).claim("monitoring", "mon") is None


def test_resend_resets_failed_steps_with_fresh_budget(db: Db, daily_grid: CalendarGrid) -> None:
    kwargs: dict[str, Any] = {
        "spec_name": "s",
        "steps": ["predict", "evaluate"],
        "grid": daily_grid,
        "data_lag": LAG_6H,
        "origin": MONDAY,
    }
    res = create_chain(db["api"], **kwargs)
    predict_id, evaluate_id = res.job_ids
    inf = QueueClient(db["inf"])
    old = inf.claim("inference", "w1")
    assert old is not None and old.attempt == 1
    assert inf.finish(old, "FAILED", error="boom") is True
    assert _job(db, evaluate_id)["state"] == "UPSTREAM_FAILED"

    again = create_chain(db["api"], **kwargs)
    assert again.created is False
    assert again.chain_id == res.chain_id
    assert again.job_ids == res.job_ids
    row = _job(db, predict_id)
    assert row["state"] == "PENDING"
    assert row["attempt_base"] == 1
    assert row["deferrals"] == 0
    for column in ("error", "worker_id", "heartbeat_at", "not_before", "started_at", "finished_at"):
        assert row[column] is None, column
    evaluate = _job(db, evaluate_id)
    assert evaluate["state"] == "PENDING"
    assert evaluate["error"] is None and evaluate["finished_at"] is None

    assert inf.heartbeat(old) is False  # the old token stays fenced out
    retry = inf.claim("inference", "w2")
    assert retry is not None and retry.attempt == 2  # attempt numbers never reset
    assert inf.finish(retry, "SUCCEEDED") is True
    got = QueueClient(db["monitor"]).claim("monitoring", "mon")
    assert got is not None and got.job.id == evaluate_id
    runs = (
        db["super"]
        .execute("SELECT attempt FROM core.runs WHERE job_id = %s ORDER BY attempt", (predict_id,))
        .fetchall()
    )
    assert runs == [(1,), (2,)]


def test_resend_budget_is_exact_after_deferrals(db: Db, ten_min_grid: FixedGrid) -> None:
    kwargs: dict[str, Any] = {
        "spec_name": "s",
        "steps": ["predict"],
        "grid": ten_min_grid,
        "data_lag": LAG_2M,
        "scheduled_at": datetime(2026, 12, 8, 10, 23, tzinfo=UTC),
    }
    res = create_chain(db["api"], **kwargs)
    job_id = res.job_ids[0]
    inf = QueueClient(db["inf"])
    deadline = _db_now(db) + timedelta(hours=1)
    for attempt in (1, 2):
        lease = inf.claim("inference", "w", lease_seconds=1, max_attempts=3)
        assert lease is not None and lease.attempt == attempt
        assert inf.defer(lease, delay_seconds=0, reason="stale history", deadline=deadline) is True
    lease = inf.claim("inference", "w", lease_seconds=1, max_attempts=3)
    assert lease is not None and lease.attempt == 3
    assert inf.finish(lease, "FAILED", error="boom") is True
    row = _job(db, job_id)
    assert (row["attempts"], row["deferrals"], row["attempt_base"]) == (3, 2, 0)

    again = create_chain(db["api"], **kwargs)
    assert again.created is False
    row = _job(db, job_id)
    assert (row["state"], row["attempt_base"], row["deferrals"]) == ("PENDING", 3, 0)

    # Exactly three more attempts: the reaper requeues while attempts - base - deferrals < 3,
    # then fails the job. Earlier deferrals must not shrink (or grow) the fresh budget.
    for attempt in (4, 5, 6):
        lease = inf.claim("inference", "w", lease_seconds=1, max_attempts=3)
        assert lease is not None and lease.attempt == attempt
        _expire(db, job_id)
    assert inf.claim("inference", "w", lease_seconds=1, max_attempts=3) is None
    row = _job(db, job_id)
    assert row["state"] == "FAILED"
    assert row["attempts"] == 6
    assert "lease expired" in row["error"]
    outcomes = (
        db["super"]
        .execute(
            "SELECT attempt, outcome FROM core.runs WHERE job_id = %s ORDER BY attempt", (job_id,)
        )
        .fetchall()
    )
    assert outcomes == [
        (1, "deferred"),
        (2, "deferred"),
        (3, "FAILED"),
        (4, "lease_expired"),
        (5, "lease_expired"),
        (6, "FAILED"),
    ]


def test_succeeded_step_reused_on_resend(db: Db, daily_grid: CalendarGrid) -> None:
    kwargs: dict[str, Any] = {
        "spec_name": "s",
        "steps": ["predict", "evaluate"],
        "grid": daily_grid,
        "data_lag": LAG_6H,
        "origin": MONDAY,
    }
    res = create_chain(db["api"], **kwargs)
    predict_id, evaluate_id = res.job_ids
    inf, monitor = QueueClient(db["inf"]), QueueClient(db["monitor"])
    first = inf.claim("inference", "w")
    assert first is not None
    assert inf.finish(first, "FAILED", error="boom") is True
    create_chain(db["api"], **kwargs)  # resend #1: predict gets a fresh budget
    second = inf.claim("inference", "w")
    assert second is not None and second.attempt == 2
    assert inf.finish(second, "SUCCEEDED") is True
    ev = monitor.claim("monitoring", "mon")
    assert ev is not None and ev.job.id == evaluate_id
    assert monitor.finish(ev, "FAILED", error="bad actuals") is True

    again = create_chain(db["api"], **kwargs)  # resend #2
    assert again.created is False
    assert again.job_ids == res.job_ids
    predict = _job(db, predict_id)
    assert predict["state"] == "SUCCEEDED"  # reused, no new attempt
    assert predict["attempts"] == 2
    assert predict["attempt_base"] == 1  # untouched by the second resend
    evaluate = _job(db, evaluate_id)
    assert evaluate["state"] == "PENDING"
    assert evaluate["attempt_base"] == 1
    assert evaluate["deferrals"] == 0
    assert inf.claim("inference", "w") is None  # nothing new to run on inference
    got = monitor.claim("monitoring", "mon")
    assert got is not None and got.job.id == evaluate_id and got.attempt == 2


def test_materialize_trigger_reused_and_new(db: Db, ten_min_grid: FixedGrid) -> None:
    kwargs: dict[str, Any] = {
        "spec_name": "feast",
        "steps": ["materialize"],
        "grid": ten_min_grid,
        "data_lag": LAG_2M,
        "origin": datetime(2026, 12, 8, 10, 10, tzinfo=UTC),
    }
    first = create_chain(db["api"], **kwargs, trigger="w1")
    again = create_chain(db["api"], **kwargs, trigger="w1")
    assert again.created is False
    assert again.job_ids == first.job_ids
    job = _job(db, first.job_ids[0])
    assert job["spec_name"] is None  # cross-spec materialize carries no spec
    assert (job["kind"], job["queue"]) == ("materialize", "inference")
    assert job["idempotency_key"] == "materialize:feast:w1"
    fresh = create_chain(db["api"], **kwargs, trigger="w2")
    assert fresh.job_ids != first.job_ids  # a new trigger is a new job
    assert _job(db, fresh.job_ids[0])["idempotency_key"] == "materialize:feast:w2"
    assert _count(db, "core.jobs") == 2


def test_materialize_requires_trigger(db: Db, ten_min_grid: FixedGrid) -> None:
    with pytest.raises(ValueError, match="trigger"):
        create_chain(
            db["api"],
            spec_name="feast",
            steps=["materialize"],
            grid=ten_min_grid,
            data_lag=LAG_2M,
            origin=datetime(2026, 12, 8, 10, 10, tzinfo=UTC),
        )
    assert _count(db, "core.jobs") == 0


def test_official_and_adhoc_do_not_collide(db: Db, daily_grid: CalendarGrid) -> None:
    kwargs: dict[str, Any] = {
        "spec_name": "s",
        "steps": ["predict"],
        "grid": daily_grid,
        "data_lag": LAG_6H,
        "origin": MONDAY,
    }
    official = create_chain(db["api"], **kwargs)
    adhoc = create_chain(db["api"], **kwargs, purpose="adhoc", model_version=2)
    assert adhoc.created is True
    assert adhoc.chain_id != official.chain_id
    assert adhoc.job_ids != official.job_ids
    job = _job(db, adhoc.job_ids[0])
    assert job["purpose"] == "adhoc"
    assert job["model_version"] == 2
    origin_iso = MONDAY.astimezone(UTC).isoformat()
    assert job["idempotency_key"] == f"adhoc:s:predict:{origin_iso}:v2"
    assert (
        _job(db, official.job_ids[0])["idempotency_key"]
        == f"official:s:predict:{origin_iso}:champion"
    )


def test_adhoc_requires_model_version(db: Db, daily_grid: CalendarGrid) -> None:
    with pytest.raises(ValueError, match="model_version"):
        create_chain(
            db["api"],
            spec_name="s",
            steps=["predict"],
            grid=daily_grid,
            data_lag=LAG_6H,
            origin=MONDAY,
            purpose="adhoc",
        )
    assert _count(db, "core.chains") == 0


def test_a_chain_with_its_own_keys_and_step_payloads(db: Db, ten_min_grid: FixedGrid) -> None:
    payload = {"window": "20d", "rule": "r"}
    kwargs: dict[str, Any] = {
        "spec_name": "s",
        "steps": {"backtest": payload, "train": {**payload, "last": 1}},
        "grid": ten_min_grid,
        "data_lag": LAG_2M,
        "origin": datetime(2026, 12, 8, 10, 10, tzinfo=UTC),
        "purpose": "adhoc",
        "submitted_by": "system:test",
        "chain_key": "retrain:s:r:1",
        "job_keys": {"backtest": "retrain:s:r:1:backtest", "train": "retrain:s:r:1:train"},
        "spec_version": 3,
    }
    res = create_chain(db["api"], **kwargs)
    assert res.created
    backtest, train = (_job(db, job_id) for job_id in res.job_ids)
    assert _chain(db, res.chain_id)["idempotency_key"] == "retrain:s:r:1"
    assert _chain(db, res.chain_id)["steps"] == ["backtest", "train"]
    assert (backtest["idempotency_key"], train["idempotency_key"]) == (
        "retrain:s:r:1:backtest",
        "retrain:s:r:1:train",
    )
    assert backtest["payload"] == payload and train["payload"] == {**payload, "last": 1}
    assert train["depends_on"] == [backtest["id"]]
    assert backtest["spec_version"] == train["spec_version"] == 3
    assert backtest["model_version"] is None  # an own-keyed adhoc chain needs no model version
    again = create_chain(db["api"], **kwargs)
    assert (again.created, again.job_ids) == (False, res.job_ids)


def test_job_keys_must_name_exactly_the_steps(db: Db, ten_min_grid: FixedGrid) -> None:
    with pytest.raises(ValueError, match="job_keys"):
        create_chain(
            db["api"],
            spec_name="s",
            steps=["backtest", "train"],
            grid=ten_min_grid,
            data_lag=LAG_2M,
            origin=datetime(2026, 12, 8, 10, 10, tzinfo=UTC),
            purpose="adhoc",
            chain_key="k",
            job_keys={"backtest": "k:backtest"},
        )
