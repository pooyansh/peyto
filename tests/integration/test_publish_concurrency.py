"""Publishing concurrency: one ledger row per origin; the reaper skips locked rows."""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg
import pytest

from peyto.jobqueue import Lease, QueueClient
from peyto.publish import (
    create_staging,
    discard_staging,
    ensure_partitions,
    insert_staged,
    publish,
    register_spec,
)

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]

_ORIGIN = datetime(2026, 12, 7, 5, tzinfo=UTC)


def _stage_and_fill(conn: psycopg.Connection[Any], lease: Lease, marker: float) -> str:
    table = create_staging(conn, lease)
    assert table is not None
    n = insert_staged(
        conn,
        table,
        [
            {
                "spec": lease.job.spec_name,
                "origin": lease.job.origin,
                "job_id": lease.job.id,
                "attempt": lease.attempt,
                "model_version": lease.job.model_version,
                "series_id": "s0",
                "ds": _ORIGIN,
                "h": 1,
                "yhat": marker,
                "q10": marker,
                "q50": marker,
                "q90": marker,
            }
        ],
    )
    assert n == 1
    return table


def test_two_publishers_same_origin_one_ledger_row(
    db: Db, insert_job: Callable[..., UUID], postgres_container: Any
) -> None:
    register_spec(db["api"], "race1", "day")
    # Partitions are created ahead of time (at registration / chain creation / sweep).
    ensure_partitions(db["api"], "race1", _ORIGIN, _ORIGIN + timedelta(days=1))
    ids = [
        insert_job(
            db["api"],
            kind="predict",
            purpose="official",
            spec_name="race1",
            origin=_ORIGIN,
            model_version=1,
            idempotency_key=f"official:race1:predict:{_ORIGIN.isoformat()}:champion:{i}",
        )
        for i in range(2)
    ]
    barrier = threading.Barrier(2)
    results: dict[str, str] = {}
    errors: dict[str, BaseException] = {}

    def run(worker: str, marker: float) -> None:
        try:
            # Each worker needs its own connection: psycopg is not thread-safe.
            with psycopg.connect(
                host=postgres_container.get_container_host_ip(),
                port=int(postgres_container.get_exposed_port(5432)),
                user="inf_role",
                dbname="forecast_app",
                autocommit=True,
            ) as conn:
                client = QueueClient(conn)
                lease = client.claim("inference", worker)
                assert lease is not None
                _stage_and_fill(conn, lease, marker)
                barrier.wait(timeout=15)  # both staged; publish at the same moment
                results[worker] = publish(conn, lease)
                if results[worker] == "already_published":
                    assert discard_staging(conn, lease) is True  # loser cleans up (doc protocol)
        except BaseException as exc:
            errors[worker] = exc

    threads = [
        threading.Thread(target=run, args=("w1", 1.0)),
        threading.Thread(target=run, args=("w2", 2.0)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert not errors, errors
    assert sorted(results.values()) == ["already_published", "published"]
    ledger = (
        db["super"]
        .execute(
            "SELECT job_id, n_rows FROM forecast.published WHERE spec = 'race1' AND origin = %s",
            (_ORIGIN,),
        )
        .fetchall()
    )
    assert len(ledger) == 1
    winner = ledger[0][0]
    assert ledger[0][1] == 1
    rows = (
        db["super"]
        .execute("SELECT job_id, yhat FROM forecast.forecasts WHERE spec = 'race1'")
        .fetchall()
    )
    assert len(rows) == 1
    assert rows[0][0] == winner  # only the winner's rows exist
    states = {
        j: db["super"].execute("SELECT state FROM core.jobs WHERE id = %s", (j,)).fetchone()[0]
        for j in ids
    }
    assert states[winner] == "SUCCEEDED"
    loser = next(j for j in ids if j != winner)
    assert states[loser] == "FAILED"


def test_reaper_skips_a_row_locked_by_publish(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(
        db["api"], kind="predict", purpose="official", spec_name="lock1", origin=_ORIGIN
    )
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w1", lease_seconds=1)
    assert lease is not None

    # Hold the job row lock and expire the heartbeat inside an open transaction,
    # exactly as publish_forecast's FOR UPDATE does while it writes.
    holder = db["super"]
    holder.execute("BEGIN")
    holder.execute("SELECT id FROM core.jobs WHERE id = %s FOR UPDATE", (job_id,))
    holder.execute(
        "UPDATE core.jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = %s", (job_id,)
    )

    # The reaper (inside claim) uses FOR UPDATE SKIP LOCKED: it must skip the locked row.
    assert inf.claim("inference", "w2", lease_seconds=1) is None
    row = (
        db["super"]
        .execute("SELECT state, worker_id, attempts FROM core.jobs WHERE id = %s", (job_id,))
        .fetchone()
    )
    assert row == ("RUNNING", "w1", 1)  # untouched while the publish holds the lock

    holder.execute("COMMIT")
    # Once the lock is released the next claim reaps and requeues normally.
    again = inf.claim("inference", "w2", lease_seconds=1)
    assert again is not None and again.job.id == job_id and again.attempt == 2
