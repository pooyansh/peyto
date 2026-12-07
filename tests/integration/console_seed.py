"""Seed a database through the real queue/publish APIs for the console tests.

Scenario (grid: 10-minute UTC, origin ORIGIN):
  cs1  chain predict -> evaluate: predict published (SUCCEEDED, 3 forecast rows);
       evaluate claimed by monitor_role and left RUNNING (a live lease)
  cs2  chain predict: claimed and finished FAILED with a markup-laden error
  cs3  chain train -> predict: train claimed then deferred (PENDING, not_before set)
  promotions of model "m1": promote v1, promote v2 (champion 2, previous 1), plus a
  PENDING and a FAILED row that must not affect the champion.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg

from peyto.jobqueue import Lease, QueueClient, create_chain
from peyto.publish import create_staging, ensure_partitions, insert_staged, publish, register_spec
from peyto.timegrid import FixedGrid

ORIGIN = datetime(2026, 12, 1, tzinfo=UTC)
GRID = FixedGrid(timedelta(minutes=10), "UTC")
LAG = timedelta(minutes=2)
XSS_ERROR = "<script>alert('x')</script> boom"
Db = dict[str, psycopg.Connection[Any]]


@dataclass(frozen=True)
class Seeded:
    """Ids created by :func:`seed`."""

    chain1: UUID
    chain2: UUID
    chain3: UUID
    published_job: UUID
    running_job: UUID
    failed_job: UUID
    deferred_job: UUID


def _rows(lease: Lease, n: int = 3) -> list[dict[str, Any]]:
    job = lease.job
    return [
        {
            "spec": job.spec_name,
            "origin": job.origin,
            "job_id": job.id,
            "attempt": lease.attempt,
            "model_version": 1,
            "series_id": "s0",
            "ds": ORIGIN + timedelta(minutes=10 * (i + 1)),
            "h": i + 1,
            "yhat": float(i + 1),
            "q10": i + 0.5,
            "q50": float(i + 1),
            "q90": i + 1.5,
        }
        for i in range(n)
    ]


def _chain(db: Db, spec: str, steps: list[str]) -> Any:
    return create_chain(
        db["api"],
        spec_name=spec,
        steps=steps,
        grid=GRID,
        data_lag=LAG,
        origin=ORIGIN,
        submitted_by="seed",
    )


def seed(db: Db) -> Seeded:
    """Populate queue, ledger, forecasts and promotions; returns the interesting ids."""
    db["super"].execute("TRUNCATE forecast.forecasts, forecast.published, core.promotions")
    for spec in ("cs1", "cs2"):
        register_spec(db["api"], spec, "day")
        ensure_partitions(db["api"], spec, ORIGIN, ORIGIN + timedelta(days=1))

    c1 = _chain(db, "cs1", ["predict", "evaluate"])
    lease = QueueClient(db["inf"]).claim("inference", "inf-1")
    assert lease is not None
    db["super"].execute("UPDATE core.jobs SET model_version = 1 WHERE id = %s", (lease.job.id,))
    stage = create_staging(db["inf"], lease)
    assert stage is not None
    insert_staged(db["inf"], stage, _rows(lease))
    assert publish(db["inf"], lease) == "published"
    running = QueueClient(db["monitor"]).claim("monitoring", "mon-1")
    assert running is not None
    QueueClient(db["monitor"]).heartbeat(running)

    c2 = _chain(db, "cs2", ["predict"])
    failing = QueueClient(db["inf"]).claim("inference", "inf-2")
    assert failing is not None
    QueueClient(db["inf"]).finish(failing, "FAILED", XSS_ERROR)

    c3 = _chain(db, "cs3", ["train", "predict"])
    train = QueueClient(db["exp"]).claim("experiment", "exp-1")
    assert train is not None
    deadline = datetime.now(UTC) + timedelta(hours=1)
    assert QueueClient(db["exp"]).defer(
        train, delay_seconds=600, reason="stale history", deadline=deadline
    )

    for kind, frm, to, state in [
        ("promote", None, 1, "DONE"),
        ("promote", 1, 2, "DONE"),
        ("promote", 2, 3, "PENDING"),
        ("promote", 2, 4, "FAILED"),
    ]:
        db["api"].execute(
            "INSERT INTO core.promotions (model_name, from_version, to_version, kind, actor,"
            " state, gate, finished_at) VALUES ('m1', %s, %s, %s, 'alice', %s,"
            " '{\"passed\": true}', now())",
            (frm, to, kind, state),
        )
    return Seeded(
        chain1=c1.chain_id,
        chain2=c2.chain_id,
        chain3=c3.chain_id,
        published_job=lease.job.id,
        running_job=running.job.id,
        failed_job=failing.job.id,
        deferred_job=train.job.id,
    )
