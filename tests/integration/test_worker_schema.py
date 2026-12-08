"""Worker result tables and the fenced run-manifest function (migration 060)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest

from peyto.jobqueue import QueueClient

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]

ORIGIN = datetime(2026, 12, 1, tzinfo=UTC)
TABLES = ("adhoc_forecasts", "backtests", "backtest_cells")

INSERTS = {
    "adhoc_forecasts": (
        "INSERT INTO forecast.adhoc_forecasts (spec, origin, job_id, attempt, purpose,"
        " model_version, series_id, ds, h, yhat)"
        " VALUES ('s', %s, %s, 1, 'adhoc', 1, 'a', %s, 1, 1.0)"
    ),
    "backtests": (
        "INSERT INTO forecast.backtests (job_id, attempt, spec, spec_version, config_hash, plugin,"
        " plugin_version, origins, metrics) VALUES (%s, 1, 's', 1, 'h', 'p', '1', %s, '{}')"
    ),
    "backtest_cells": (
        "INSERT INTO forecast.backtest_cells (job_id, attempt, scored, origin, series_id, ds, h, y)"
        " VALUES (%s, 1, 'candidate', %s, 'a', %s, 1, 1.0)"
    ),
}


def _params(table: str) -> tuple[Any, ...]:
    job = uuid4()
    later = ORIGIN + timedelta(days=1)
    if table == "adhoc_forecasts":
        return (ORIGIN, job, later)
    if table == "backtests":
        return (job, [ORIGIN])
    return (job, ORIGIN, later)


def _insert(conn: psycopg.Connection[Any], table: str) -> None:
    conn.execute(INSERTS[table], _params(table))


@pytest.fixture(autouse=True)
def _clean(db: Db) -> None:
    for table in TABLES:
        db["super"].execute(f"TRUNCATE forecast.{table}")


@pytest.mark.parametrize(
    ("role", "table"),
    [("inf", "adhoc_forecasts"), ("exp", "backtests"), ("exp", "backtest_cells")],
)
def test_writer_can_insert_and_select(db: Db, role: str, table: str) -> None:
    _insert(db[role], table)
    assert db[role].execute(f"SELECT count(*) FROM forecast.{table}").fetchone() == (1,)


@pytest.mark.parametrize(
    ("role", "table"),
    [
        ("exp", "adhoc_forecasts"),
        ("inf", "backtests"),
        ("inf", "backtest_cells"),
        ("api", "adhoc_forecasts"),
        ("api", "backtests"),
        ("monitor", "backtest_cells"),
        ("console", "backtests"),
    ],
)
def test_non_writer_cannot_insert(db: Db, role: str, table: str) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        _insert(db[role], table)


@pytest.mark.parametrize("role", ["api", "console", "monitor"])
@pytest.mark.parametrize("table", TABLES)
def test_readers_can_select(db: Db, role: str, table: str) -> None:
    db[role].execute(f"SELECT * FROM forecast.{table}").fetchall()


@pytest.mark.parametrize("role", ["inf", "exp", "api", "monitor", "console"])
@pytest.mark.parametrize("table", TABLES)
def test_nobody_can_update_or_delete(db: Db, role: str, table: str) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db[role].execute(f"UPDATE forecast.{table} SET attempt = 2")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db[role].execute(f"DELETE FROM forecast.{table}")


def test_tables_owned_by_publisher(db: Db) -> None:
    rows = (
        db["super"]
        .execute(
            "SELECT tableowner FROM pg_tables WHERE schemaname = 'forecast'"
            " AND tablename = ANY(%s)",
            (list(TABLES),),
        )
        .fetchall()
    )
    assert rows == [("forecast_publisher",)] * 3


def _claim(db: Db, insert_job: Callable[..., UUID]) -> tuple[UUID, Any]:
    job_id = insert_job(db["api"], kind="backtest", queue="experiment", spec_name="s")
    lease = QueueClient(db["exp"]).claim("experiment", "w1")
    assert lease is not None
    return job_id, lease


def _manifest(db: Db, job_id: UUID, attempt: int) -> dict[str, Any]:
    row = (
        db["super"]
        .execute(
            "SELECT manifest FROM core.runs WHERE job_id = %s AND attempt = %s", (job_id, attempt)
        )
        .fetchone()
    )
    assert row is not None
    return dict(row[0])


def test_record_run_manifest_merges_for_holder(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id, lease = _claim(db, insert_job)
    call = "SELECT core.record_run_manifest(%s, %s, %s, %s::jsonb)"
    first = db["exp"].execute(call, (job_id, "w1", lease.attempt, '{"a": 1}')).fetchone()
    second = db["exp"].execute(call, (job_id, "w1", lease.attempt, '{"b": 2}')).fetchone()
    assert first == (True,)
    assert second == (True,)
    assert _manifest(db, job_id, lease.attempt) == {"a": 1, "b": 2}


def test_record_run_manifest_refuses_stale_attempt_or_other_worker(
    db: Db, insert_job: Callable[..., UUID]
) -> None:
    job_id, lease = _claim(db, insert_job)
    call = "SELECT core.record_run_manifest(%s, %s, %s, %s::jsonb)"
    assert db["exp"].execute(call, (job_id, "w1", lease.attempt + 1, '{"x": 1}')).fetchone() == (
        False,
    )
    assert db["exp"].execute(call, (job_id, "w2", lease.attempt, '{"x": 1}')).fetchone() == (False,)
    assert _manifest(db, job_id, lease.attempt) == {}


def test_record_run_manifest_refuses_finished_job(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id, lease = _claim(db, insert_job)
    db["exp"].execute(
        "SELECT core.finish_job(%s, 'SUCCEEDED', NULL, 'w1', %s)", (job_id, lease.attempt)
    )
    row = (
        db["exp"]
        .execute(
            "SELECT core.record_run_manifest(%s, 'w1', %s, '{\"x\": 1}')", (job_id, lease.attempt)
        )
        .fetchone()
    )
    assert row == (False,)


@pytest.mark.parametrize("role", ["exp", "inf", "monitor"])
def test_manifest_function_executable_by_workers(db: Db, role: str) -> None:
    row = (
        db[role].execute("SELECT core.record_run_manifest(%s, 'w', 1, '{}')", (uuid4(),)).fetchone()
    )
    assert row == (False,)


@pytest.mark.parametrize("role", ["api", "console"])
def test_manifest_function_not_executable_by_others(db: Db, role: str) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db[role].execute("SELECT core.record_run_manifest(%s, 'w', 1, '{}')", (uuid4(),))
