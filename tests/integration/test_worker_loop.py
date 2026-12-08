"""Worker loop: claim, dispatch and error mapping against a real queue."""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
import pytest
from psycopg.rows import dict_row
from testcontainers.community.postgres import PostgresContainer

from peyto.features import InMemoryFeatureSource
from peyto.jobqueue import QueueClient
from peyto.jobqueue.client import Lease
from peyto.jobqueue.lease import LeaseKeeper, LeaseLost
from peyto.registry import FilesystemRegistry
from peyto.worker import handlers
from peyto.worker.context import WorkerContext
from peyto.worker.loop import run, run_once

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
APP_DB = "forecast_app"


def _ctx(container: PostgresContainer, tmp_path: Path, user: str, worker_id: str = "w1") -> Any:
    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=container.get_container_host_ip(),
            port=int(container.get_exposed_port(5432)),
            user=user,
            dbname=APP_DB,
            autocommit=True,
        )

    return WorkerContext(
        connect=connect,
        features=InMemoryFeatureSource(),
        registry=FilesystemRegistry(tmp_path / "reg"),
        image_tag="img:test",
        workdir=tmp_path / "work",
        worker_id=worker_id,
    )


def _job(db: Db, job_id: UUID) -> dict[str, Any]:
    with db["super"].cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM core.jobs WHERE id = %s", (job_id,))
        row = cur.fetchone()
    assert row is not None
    return row


def _manifest(db: Db, job_id: UUID) -> dict[str, Any]:
    row = db["super"].execute("SELECT manifest FROM core.runs WHERE job_id = %s", (job_id,))
    found = row.fetchone()
    assert found is not None
    return dict(found[0])


def test_empty_queue_returns_false(
    db: Db, postgres_container: PostgresContainer, tmp_path: Path
) -> None:
    assert run_once(_ctx(postgres_container, tmp_path, "exp_role"), "experiment") is False


def test_materialize_job_succeeds(
    db: Db,
    insert_job: Callable[..., UUID],
    postgres_container: PostgresContainer,
    tmp_path: Path,
) -> None:
    job_id = insert_job(db["api"], kind="materialize", queue="experiment", spec_name=None)
    assert run_once(_ctx(postgres_container, tmp_path, "exp_role"), "experiment") is True
    assert _job(db, job_id)["state"] == "SUCCEEDED"
    manifest = _manifest(db, job_id)
    assert manifest["materialize"] == "noop: plain feature source"
    assert manifest["worker"] == "w1"
    assert manifest["image_tag"] == "img:test"
    assert manifest["kind"] == "materialize"


def test_unknown_kind_fails_with_message(
    db: Db,
    insert_job: Callable[..., UUID],
    postgres_container: PostgresContainer,
    tmp_path: Path,
) -> None:
    job_id = insert_job(db["api"], kind="evaluate", queue="inference")
    assert run_once(_ctx(postgres_container, tmp_path, "inf_role"), "inference") is True
    row = _job(db, job_id)
    assert row["state"] == "FAILED"
    assert row["error"] == "no handler for kind evaluate"


def test_raising_handler_fails_job_and_keeps_manifest(
    db: Db,
    insert_job: Callable[..., UUID],
    postgres_container: PostgresContainer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(ctx: WorkerContext, conn: Any, lease: Lease, keeper: LeaseKeeper) -> None:
        raise ValueError("bad input")

    monkeypatch.setitem(handlers.HANDLERS, "evaluate", boom)
    job_id = insert_job(db["api"], kind="evaluate", queue="inference")
    run_once(_ctx(postgres_container, tmp_path, "inf_role"), "inference")
    row = _job(db, job_id)
    assert row["state"] == "FAILED"
    assert row["error"] == "ValueError: bad input"
    assert _manifest(db, job_id)["kind"] == "evaluate"


def test_lease_lost_never_finishes(
    db: Db,
    insert_job: Callable[..., UUID],
    postgres_container: PostgresContainer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_id = insert_job(db["api"], kind="evaluate", queue="inference")

    def steal(ctx: WorkerContext, conn: Any, lease: Lease, keeper: LeaseKeeper) -> None:
        db["super"].execute(
            "UPDATE core.jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = %s",
            (job_id,),
        )
        assert QueueClient(db["inf"]).claim("inference", "w2") is not None
        raise LeaseLost("stolen")

    monkeypatch.setitem(handlers.HANDLERS, "evaluate", steal)
    assert run_once(_ctx(postgres_container, tmp_path, "inf_role"), "inference") is True
    row = _job(db, job_id)
    assert row["state"] == "RUNNING"
    assert row["worker_id"] == "w2"


def test_run_exits_when_idle_after_draining(
    db: Db,
    insert_job: Callable[..., UUID],
    postgres_container: PostgresContainer,
    tmp_path: Path,
) -> None:
    ids = [
        insert_job(db["api"], kind="materialize", queue="experiment", spec_name=None)
        for _ in range(2)
    ]
    ctx = _ctx(postgres_container, tmp_path, "exp_role")
    run(ctx, "experiment", stop=threading.Event(), poll=0.01, exit_when_idle=True)
    assert [_job(db, i)["state"] for i in ids] == ["SUCCEEDED", "SUCCEEDED"]


def test_run_once_leaves_a_passed_connection_open(
    db: Db,
    insert_job: Callable[..., UUID],
    postgres_container: PostgresContainer,
    tmp_path: Path,
) -> None:
    job_id = insert_job(db["api"], kind="materialize", queue="experiment", spec_name=None)
    ctx = _ctx(postgres_container, tmp_path, "exp_role")
    with ctx.connect() as conn:
        assert run_once(ctx, "experiment", conn) is True
        assert not conn.closed
        assert run_once(ctx, "experiment", conn) is False
    assert _job(db, job_id)["state"] == "SUCCEEDED"


def test_run_reconnects_after_a_database_connection_error(
    db: Db,
    insert_job: Callable[..., UUID],
    postgres_container: PostgresContainer,
    tmp_path: Path,
) -> None:
    job_id = insert_job(db["api"], kind="materialize", queue="experiment", spec_name=None)
    real = _ctx(postgres_container, tmp_path, "exp_role")
    attempts: list[int] = []

    def flaky() -> psycopg.Connection[Any]:
        attempts.append(1)
        if len(attempts) == 1:
            raise psycopg.OperationalError("database down")
        return real.connect()  # type: ignore[no-any-return]

    ctx = dataclasses.replace(real, connect=flaky)
    run(ctx, "experiment", stop=threading.Event(), poll=0.01, exit_when_idle=True)
    assert _job(db, job_id)["state"] == "SUCCEEDED"
