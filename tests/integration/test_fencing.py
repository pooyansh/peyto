"""Fencing: finish/heartbeat/defer tokens, cancel propagation, deferral semantics."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg
import pytest
from psycopg.rows import dict_row
from testcontainers.community.postgres import PostgresContainer

from peyto.jobqueue import Lease, LeaseKeeper, LeaseLost, QueueClient

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]


def _job(db: Db, job_id: UUID) -> dict[str, Any]:
    with db["super"].cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM core.jobs WHERE id = %s", (job_id,))
        row = cur.fetchone()
    assert row is not None
    return row


def _db_now(db: Db) -> datetime:
    row = db["super"].execute("SELECT now()").fetchone()
    assert row is not None
    return row[0]


def _runs(db: Db, job_id: UUID) -> list[tuple[Any, ...]]:
    return (
        db["super"]
        .execute(
            "SELECT attempt, outcome FROM core.runs WHERE job_id = %s ORDER BY attempt", (job_id,)
        )
        .fetchall()
    )


def test_finish_succeeds_and_records_run(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w1")
    assert lease is not None
    assert inf.finish(lease, "SUCCEEDED") is True
    row = _job(db, job_id)
    assert row["state"] == "SUCCEEDED"
    assert row["finished_at"] is not None
    assert _runs(db, job_id) == [(1, "SUCCEEDED")]


def test_finish_with_wrong_worker_or_stale_attempt_refused(
    db: Db, insert_job: Callable[..., UUID]
) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w1")
    assert lease is not None
    impostor = Lease(lease.job, "w2", lease.attempt, lease.as_of)
    stale = Lease(lease.job, "w1", lease.attempt + 1, lease.as_of)
    assert inf.finish(impostor, "SUCCEEDED") is False
    assert inf.finish(stale, "SUCCEEDED") is False
    assert inf.heartbeat(impostor) is False
    assert _job(db, job_id)["state"] == "RUNNING"
    assert inf.finish(lease, "SUCCEEDED") is True


def test_reclaim_gives_new_token_old_cannot_finish(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    old = inf.claim("inference", "w1", lease_seconds=1)
    assert old is not None
    db["super"].execute(
        "UPDATE core.jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = %s", (job_id,)
    )
    new = inf.claim("inference", "w2", lease_seconds=1)
    assert new is not None and new.attempt == old.attempt + 1
    assert inf.finish(old, "SUCCEEDED") is False
    assert inf.heartbeat(old) is False
    assert inf.finish(new, "SUCCEEDED") is True


def test_finish_failed_propagates_transitively(db: Db, insert_job: Callable[..., UUID]) -> None:
    a = insert_job(db["api"])
    b = insert_job(db["api"], kind="evaluate", queue="monitoring", depends_on=[a])
    c = insert_job(db["api"], kind="evaluate", queue="monitoring", depends_on=[b])
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w")
    assert lease is not None and lease.job.id == a
    assert inf.finish(lease, "FAILED", "boom") is True
    assert _job(db, b)["state"] == "UPSTREAM_FAILED"
    assert _job(db, c)["state"] == "UPSTREAM_FAILED"
    assert QueueClient(db["monitor"]).claim("monitoring", "mon") is None


def test_cancel_pending_propagates_running_refused(db: Db, insert_job: Callable[..., UUID]) -> None:
    a = insert_job(db["api"])
    b = insert_job(db["api"], kind="evaluate", queue="monitoring", depends_on=[a])
    api = QueueClient(db["api"])
    assert api.cancel(a) is True
    assert _job(db, a)["state"] == "CANCELLED"
    assert _job(db, b)["state"] == "UPSTREAM_FAILED"
    running = insert_job(db["api"])
    lease = QueueClient(db["inf"]).claim("inference", "w")
    assert lease is not None and lease.job.id == running
    assert api.cancel(running) is False  # only PENDING jobs are cancellable


def test_defer_backoff_and_retry_reads_later_as_of(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    first = inf.claim("inference", "w1")
    assert first is not None
    deadline = _db_now(db) + timedelta(seconds=30)
    assert inf.defer(first, delay_seconds=1, reason="stale history", deadline=deadline) is True
    row = _job(db, job_id)
    assert row["state"] == "PENDING"
    assert row["worker_id"] is None
    assert row["deferrals"] == 1
    assert row["error"] == "stale history"
    assert _db_now(db) <= row["not_before"] <= _db_now(db) + timedelta(seconds=2)
    assert _runs(db, job_id) == [(1, "deferred")]
    assert inf.claim("inference", "w2") is None  # inside the backoff
    second = None
    stop = time.monotonic() + 10
    while time.monotonic() < stop and second is None:
        second = inf.claim("inference", "w2")
        if second is None:
            time.sleep(0.2)
    assert second is not None
    assert second.attempt == 2  # deferral didn't consume the retry budget position
    assert second.as_of > first.as_of  # the retry reads whatever was loaded since
    assert _job(db, job_id)["deferrals"] == 1


def test_defer_clamped_to_deadline(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w")
    assert lease is not None
    deadline = _db_now(db) + timedelta(seconds=2)
    assert inf.defer(lease, delay_seconds=300, reason="late load", deadline=deadline) is True
    row = _job(db, job_id)
    assert abs((row["not_before"] - deadline).total_seconds()) < 1


def test_defer_refused_after_deadline(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w")
    assert lease is not None
    past = _db_now(db) - timedelta(seconds=1)
    assert inf.defer(lease, delay_seconds=10, reason="too late", deadline=past) is False
    assert _job(db, job_id)["state"] == "RUNNING"  # caller must finish FAILED instead
    assert inf.finish(lease, "FAILED", "deadline passed") is True


def test_defer_refused_when_as_of_pinned(db: Db, insert_job: Callable[..., UUID]) -> None:
    pinned = datetime(2026, 12, 1, tzinfo=UTC)
    job_id = insert_job(db["api"], purpose="rerun", pin_as_of=True, as_of=pinned)
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w")
    assert lease is not None and lease.job.id == job_id
    deadline = _db_now(db) + timedelta(seconds=60)
    assert (
        inf.defer(lease, delay_seconds=5, reason="waiting cannot heal a rerun", deadline=deadline)
        is False
    )
    assert _job(db, job_id)["state"] == "RUNNING"


def test_deferrals_do_not_use_up_attempts(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    for i in range(4):  # more deferrals than max_attempts
        lease = inf.claim("inference", f"w{i}", lease_seconds=2, max_attempts=3)
        assert lease is not None, f"deferral {i} consumed an attempt"
        deadline = _db_now(db) + timedelta(seconds=30)
        assert inf.defer(lease, delay_seconds=0, reason="backoff", deadline=deadline) is True
    row = _job(db, job_id)
    assert row["deferrals"] == 4
    assert row["attempts"] == 4
    assert row["state"] == "PENDING"


def _keeper_connect(container: PostgresContainer) -> Callable[[], psycopg.Connection[Any]]:
    """Fresh inf_role connections for the keeper thread — never the worker's connection."""

    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=container.get_container_host_ip(),
            port=int(container.get_exposed_port(5432)),
            user="inf_role",
            dbname="forecast_app",
            autocommit=True,
        )

    return connect


def test_keeper_keeps_lease_alive(
    db: Db, insert_job: Callable[..., UUID], postgres_container: PostgresContainer
) -> None:
    job_id = insert_job(db["api"])
    lease = QueueClient(db["inf"]).claim("inference", "w1", lease_seconds=1)
    assert lease is not None
    keeper = LeaseKeeper(_keeper_connect(postgres_container), lease, interval=0.2)
    keeper.start()
    try:
        time.sleep(2.5)  # well past the 1 s lease; only the heartbeats keep it alive
        assert keeper.lost is False
        assert QueueClient(db["exp"]).claim("inference", "w2", lease_seconds=1) is None
        row = _job(db, job_id)
        assert row["state"] == "RUNNING"
        assert row["worker_id"] == "w1"
        assert row["attempts"] == 1
    finally:
        keeper.stop()


def test_stopped_keeper_is_reaped(
    db: Db, insert_job: Callable[..., UUID], postgres_container: PostgresContainer
) -> None:
    job_id = insert_job(db["api"])
    lease = QueueClient(db["inf"]).claim("inference", "w1", lease_seconds=1)
    assert lease is not None
    keeper = LeaseKeeper(_keeper_connect(postgres_container), lease, interval=0.2)
    keeper.start()
    keeper.stop()
    time.sleep(1.5)  # no heartbeats: the 1 s lease expires
    new = QueueClient(db["exp"]).claim("inference", "w2", lease_seconds=1)
    assert new is not None and new.attempt == 2
    assert _job(db, job_id)["worker_id"] == "w2"


def test_lost_lease_detected(
    db: Db, insert_job: Callable[..., UUID], postgres_container: PostgresContainer
) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w1", lease_seconds=60)
    assert lease is not None
    keeper = LeaseKeeper(_keeper_connect(postgres_container), lease, interval=0.2)
    keeper.start()
    try:
        db["super"].execute(
            "UPDATE core.jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = %s",
            (job_id,),
        )
        new = inf.claim("inference", "w2", lease_seconds=1)  # reaps w1's stale lease
        assert new is not None and new.attempt == 2
        stop = time.monotonic() + 2
        while time.monotonic() < stop and not keeper.lost:
            time.sleep(0.05)
        assert keeper.lost is True
        with pytest.raises(LeaseLost):
            keeper.check()
    finally:
        keeper.stop()


def test_context_manager_stops_thread(
    db: Db, insert_job: Callable[..., UUID], postgres_container: PostgresContainer
) -> None:
    insert_job(db["api"])
    lease = QueueClient(db["inf"]).claim("inference", "w1")
    assert lease is not None
    keeper = LeaseKeeper(_keeper_connect(postgres_container), lease, interval=0.2)
    name = f"peyto-lease-keeper-{lease.job.id}"
    with keeper as k:
        assert k is keeper
        threads = [t for t in threading.enumerate() if t.name == name]
        assert len(threads) == 1
        assert threads[0].is_alive()
    assert not threads[0].is_alive()  # __exit__ stopped and joined the thread
    keeper.stop()  # idempotent: a second stop is a no-op
    assert keeper.lost is False


def test_strict_finish_and_manifest_raise_lease_lost_only_for_a_wrong_token(
    db: Db, insert_job: Callable[..., UUID]
) -> None:
    insert_job(db["api"])
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w1")
    assert lease is not None
    impostor = Lease(lease.job, "w2", lease.attempt, lease.as_of)
    with pytest.raises(LeaseLost, match="finish refused"):
        inf.finish(impostor, "SUCCEEDED", strict=True)
    with pytest.raises(LeaseLost, match="manifest refused"):
        inf.record_manifest(impostor, {"k": 1}, strict=True)
    assert inf.record_manifest(impostor, {"k": 1}) is False  # tolerant by default
    assert inf.record_manifest(lease, {"k": 1}, strict=True) is True
    assert inf.finish(lease, "SUCCEEDED", strict=True) is True
    with pytest.raises(LeaseLost):
        inf.finish(lease, "SUCCEEDED", strict=True)  # already finished: the fence refuses
