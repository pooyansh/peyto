"""Claim behaviour: ordering, cross-queue dependency gating, concurrency, reaping, as_of."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg
import pytest
from psycopg.rows import dict_row
from psycopg.types.json import Json
from testcontainers.community.postgres import PostgresContainer

from peyto.jobqueue import QueueClient

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]


def _job(db: Db, job_id: UUID) -> dict[str, Any]:
    with db["super"].cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM core.jobs WHERE id = %s", (job_id,))
        row = cur.fetchone()
    assert row is not None
    return row


def _db_now(db: Db) -> datetime:
    # Use the server clock for all "≈ now" assertions: the Docker VM clock can drift
    # slightly from the host's, so datetime.now(UTC) is not a safe reference.
    row = db["super"].execute("SELECT now()").fetchone()
    assert row is not None
    return row[0]


def _expire(db: Db, job_id: UUID) -> None:
    """Backdate the heartbeat as superuser: workers cannot UPDATE (that is the fence)."""
    db["super"].execute(
        "UPDATE core.jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = %s", (job_id,)
    )


def test_claim_empty_queue_returns_none(db: Db) -> None:
    assert QueueClient(db["inf"]).claim("inference", "w1") is None


def test_claim_orders_by_priority_then_created_at(db: Db, insert_job: Callable[..., UUID]) -> None:
    t0 = datetime(2026, 12, 6, tzinfo=UTC)
    low = insert_job(db["api"], priority=100, created_at=t0)
    high_new = insert_job(db["api"], priority=10, created_at=t0 + timedelta(seconds=2))
    high_old = insert_job(db["api"], priority=10, created_at=t0 + timedelta(seconds=1))
    client = QueueClient(db["inf"])
    order: list[UUID] = []
    while (lease := client.claim("inference", "w")) is not None:
        order.append(lease.job.id)
    assert order == [high_old, high_new, low]


def test_dependency_gating_across_queues(db: Db, insert_job: Callable[..., UUID]) -> None:
    predict_id = insert_job(db["api"])  # inference/predict by default
    eval_id = insert_job(db["api"], kind="evaluate", queue="monitoring", depends_on=[predict_id])
    inf = QueueClient(db["inf"])
    monitor = QueueClient(db["monitor"])
    assert monitor.claim("monitoring", "mon") is None  # predict still PENDING
    lease = inf.claim("inference", "w")
    assert lease is not None and lease.job.id == predict_id
    assert monitor.claim("monitoring", "mon") is None  # RUNNING is not SUCCEEDED
    assert inf.finish(lease, "SUCCEEDED") is True
    got = monitor.claim("monitoring", "mon")
    assert got is not None and got.job.id == eval_id


def test_failed_dependency_never_claimable(db: Db, insert_job: Callable[..., UUID]) -> None:
    dep = insert_job(db["api"], state="FAILED")
    insert_job(db["api"], kind="evaluate", queue="monitoring", depends_on=[dep])
    assert QueueClient(db["monitor"]).claim("monitoring", "mon") is None


def test_four_workers_never_claim_same_job(
    db: Db, insert_job: Callable[..., UUID], postgres_container: PostgresContainer
) -> None:
    ids = [insert_job(db["api"]) for _ in range(20)]
    barrier = threading.Barrier(4)

    def drain(worker_id: str) -> list[UUID]:
        # Each worker needs its own connection: psycopg connections are not thread-safe.
        with psycopg.connect(
            host=postgres_container.get_container_host_ip(),
            port=int(postgres_container.get_exposed_port(5432)),
            user="inf_role",
            dbname="forecast_app",
            autocommit=True,
        ) as conn:
            client = QueueClient(conn)
            barrier.wait(timeout=10)
            claimed: list[UUID] = []
            while (lease := client.claim("inference", worker_id)) is not None:
                claimed.append(lease.job.id)
            return claimed

    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(drain, [f"w{i}" for i in range(4)]))
    flat = [job_id for part in parts for job_id in part]
    assert len(flat) == 20
    assert len(set(flat)) == 20
    assert sorted(flat) == sorted(ids)


def test_claim_records_attempt_run(db: Db, insert_job: Callable[..., UUID]) -> None:
    before = _db_now(db)
    job_id = insert_job(db["api"], payload=Json({"window": 12}))
    lease = QueueClient(db["inf"]).claim("inference", "w1")
    after = _db_now(db)
    assert lease is not None
    assert lease.job.id == job_id
    assert lease.worker_id == "w1"
    assert lease.attempt == 1
    assert lease.job.state == "RUNNING"
    assert lease.job.attempts == 1
    assert lease.job.payload == {"window": 12}
    assert before <= lease.as_of <= after
    row = _job(db, job_id)
    assert row["worker_id"] == "w1"
    assert row["heartbeat_at"] is not None
    run = (
        db["super"]
        .execute(
            "SELECT attempt, worker_id, as_of, outcome, finished_at"
            " FROM core.runs WHERE job_id = %s",
            (job_id,),
        )
        .fetchone()
    )
    assert run == (1, "w1", lease.as_of, None, None)


def test_claim_maps_job_row(db: Db, insert_job: Callable[..., UUID]) -> None:
    origin = datetime(2026, 12, 6, tzinfo=UTC)
    dep = insert_job(db["api"], state="SUCCEEDED")
    job_id = insert_job(
        db["api"],
        spec_name="s",
        origin=origin,
        model_version=3,
        purpose="shadow",
        depends_on=[dep],
        payload=Json({"a": 1}),
    )
    lease = QueueClient(db["inf"]).claim("inference", "w")
    assert lease is not None
    job = lease.job
    assert job.id == job_id
    assert job.queue == "inference"
    assert job.kind == "predict"
    assert job.spec_name == "s"
    assert job.origin == origin
    assert job.purpose == "shadow"
    assert job.model_version == 3
    assert job.depends_on == (dep,)
    assert job.payload == {"a": 1}
    assert job.pin_as_of is False
    assert job.not_before is None
    assert job.worker_id == "w"
    assert job.state == "RUNNING"


def test_claim_reaps_expired_and_requeues(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    old = inf.claim("inference", "w1", lease_seconds=2)
    assert old is not None and old.attempt == 1
    _expire(db, job_id)
    new = inf.claim("inference", "w2", lease_seconds=2)
    assert new is not None
    assert new.job.id == job_id
    assert new.worker_id == "w2"
    assert new.attempt == 2
    row = _job(db, job_id)
    assert row["state"] == "RUNNING"
    assert row["worker_id"] == "w2"
    assert row["attempts"] == 2
    runs = (
        db["super"]
        .execute(
            "SELECT attempt, outcome FROM core.runs WHERE job_id = %s ORDER BY attempt", (job_id,)
        )
        .fetchall()
    )
    assert runs == [(1, "lease_expired"), (2, None)]
    assert inf.heartbeat(old) is False  # the reaped token is fenced out


def test_claim_reaps_exhausted_and_propagates(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"], attempts=2)  # one claim left in the budget
    dep_id = insert_job(db["api"], kind="evaluate", queue="monitoring", depends_on=[job_id])
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w1", lease_seconds=2, max_attempts=3)
    assert lease is not None and lease.attempt == 3
    _expire(db, job_id)
    assert inf.claim("inference", "w2", lease_seconds=2, max_attempts=3) is None
    row = _job(db, job_id)
    assert row["state"] == "FAILED"
    assert "lease expired" in row["error"]
    assert _job(db, dep_id)["state"] == "UPSTREAM_FAILED"
    assert QueueClient(db["monitor"]).claim("monitoring", "mon") is None
    run = (
        db["super"]
        .execute("SELECT outcome FROM core.runs WHERE job_id = %s AND attempt = 3", (job_id,))
        .fetchone()
    )
    assert run == ("FAILED",)


def test_live_heartbeat_not_reaped(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w1", lease_seconds=2)
    assert lease is not None
    # Backdate past the lease window, then refresh through the fenced heartbeat.
    _expire(db, job_id)
    assert inf.heartbeat(lease) is True
    assert inf.claim("inference", "w2", lease_seconds=2) is None
    row = _job(db, job_id)
    assert row["state"] == "RUNNING"
    assert row["worker_id"] == "w1"
    assert row["attempts"] == 1


def test_image_tag_must_match(db: Db, insert_job: Callable[..., UUID]) -> None:
    tagged = insert_job(db["api"], image_tag="v2")
    untagged = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    first = inf.claim("inference", "w", image="v1")
    assert first is not None and first.job.id == untagged  # NULL tag matches any image
    assert inf.claim("inference", "w", image="v1") is None  # tagged job waits for its image
    second = inf.claim("inference", "w", image="v2")
    assert second is not None and second.job.id == tagged


def test_claim_keeps_pinned_as_of(db: Db, insert_job: Callable[..., UUID]) -> None:
    pinned = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    job_id = insert_job(db["api"], purpose="rerun", pin_as_of=True, as_of=pinned)
    inf = QueueClient(db["inf"])
    first = inf.claim("inference", "w1", lease_seconds=2)
    assert first is not None
    assert first.as_of == pinned
    assert first.job.as_of == pinned
    _expire(db, job_id)
    second = inf.claim("inference", "w2", lease_seconds=2)
    assert second is not None
    assert second.as_of == pinned  # a rerun replays the recorded as_of on every attempt
    runs = (
        db["super"]
        .execute("SELECT as_of FROM core.runs WHERE job_id = %s ORDER BY attempt", (job_id,))
        .fetchall()
    )
    assert runs == [(pinned,), (pinned,)]


def test_claim_waits_out_backoff(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"], not_before=_db_now(db) + timedelta(seconds=1))
    inf = QueueClient(db["inf"])
    assert inf.claim("inference", "w") is None
    deadline = time.monotonic() + 10
    lease = None
    while time.monotonic() < deadline and lease is None:
        lease = inf.claim("inference", "w")
        if lease is None:
            time.sleep(0.2)
    assert lease is not None and lease.job.id == job_id
    assert lease.job.not_before is None  # claim clears the backoff
