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
from api_job_support import job_row, run_manifest, worker_ctx
from testcontainers.community.postgres import PostgresContainer

from peyto.features import InMemoryFeatureSource
from peyto.jobqueue import QueueClient
from peyto.jobqueue.client import Lease
from peyto.jobqueue.lease import LeaseKeeper, LeaseLost
from peyto.worker import handlers
from peyto.worker.context import WorkerContext
from peyto.worker.loop import run, run_once

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]


def _ctx(container: PostgresContainer, tmp_path: Path, user: str) -> WorkerContext:
    return worker_ctx(container, user, tmp_path, features=InMemoryFeatureSource())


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
    assert job_row(db["super"], job_id)["state"] == "SUCCEEDED"
    manifest = run_manifest(db["super"], job_id)
    assert manifest["materialize"] == "noop: plain feature source"
    assert manifest["worker"] == "w1"
    assert manifest["image_tag"] == "img:test"
    assert manifest["kind"] == "materialize"


def test_unknown_kind_fails_with_message(
    db: Db,
    insert_job: Callable[..., UUID],
    postgres_container: PostgresContainer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(handlers.HANDLERS, "evaluate")  # every real kind has a handler now
    job_id = insert_job(db["api"], kind="evaluate", queue="inference")
    assert run_once(_ctx(postgres_container, tmp_path, "inf_role"), "inference") is True
    row = job_row(db["super"], job_id)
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
    row = job_row(db["super"], job_id)
    assert row["state"] == "FAILED"
    assert row["error"] == "ValueError: bad input"
    assert run_manifest(db["super"], job_id)["kind"] == "evaluate"


def test_failure_on_a_dead_app_connection_is_recorded_through_a_fresh_one(
    db: Db,
    insert_job: Callable[..., UUID],
    postgres_container: PostgresContainer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def die(ctx: WorkerContext, conn: Any, lease: Lease, keeper: LeaseKeeper) -> None:
        conn.close()
        raise ValueError("connection died")

    monkeypatch.setitem(handlers.HANDLERS, "evaluate", die)
    job_id = insert_job(db["api"], kind="evaluate", queue="inference")
    ctx = _ctx(postgres_container, tmp_path, "inf_role")
    conn = ctx.connect()
    assert run_once(ctx, "inference", conn) is True
    assert conn.closed  # run() reconnects on its next iteration
    row = job_row(db["super"], job_id)
    assert row["state"] == "FAILED"
    assert row["error"] == "ValueError: connection died"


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
    row = job_row(db["super"], job_id)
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
    assert [job_row(db["super"], i)["state"] for i in ids] == ["SUCCEEDED", "SUCCEEDED"]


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
    assert job_row(db["super"], job_id)["state"] == "SUCCEEDED"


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
    assert job_row(db["super"], job_id)["state"] == "SUCCEEDED"
