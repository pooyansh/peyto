"""Publishing permission fences: workers get fenced EXECUTE only — no DDL, no published writes."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from testcontainers.community.postgres import PostgresContainer

from peyto.jobqueue import QueueClient

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]

ORIGIN = datetime(2026, 12, 1, tzinfo=UTC)


@pytest.fixture
def serve(
    postgres_container: PostgresContainer, migrated_db: None
) -> Iterator[psycopg.Connection[Any]]:
    """serve_role connection (the shared db fixture only covers the queue roles)."""
    conn = psycopg.connect(
        host=postgres_container.get_container_host_ip(),
        port=int(postgres_container.get_exposed_port(5432)),
        user="serve_role",
        dbname="forecast_app",
        autocommit=True,
    )
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def spec_s1(db: Db) -> None:
    """Register spec 's1' (day granularity) with origin partitions around ORIGIN. Idempotent."""
    db["api"].execute("SELECT core.register_spec_partition('s1', 'day')")
    db["api"].execute(
        "SELECT core.ensure_origin_partitions('s1', %s, %s)",
        (ORIGIN, ORIGIN + timedelta(days=2)),
    )


def test_api_registers_spec_and_origin_partitions(db: Db) -> None:
    row = db["api"].execute("SELECT core.register_spec_partition('s1', 'day')").fetchone()
    assert row == ("forecasts_s1",)
    row = (
        db["api"]
        .execute(
            "SELECT core.ensure_origin_partitions('s1', %s, %s)",
            (ORIGIN, ORIGIN + timedelta(days=2)),
        )
        .fetchone()
    )
    assert row == (2,)


def test_inf_cannot_execute_registration_functions(db: Db) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["inf"].execute("SELECT core.register_spec_partition('s1', 'day')")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["inf"].execute(
            "SELECT core.ensure_origin_partitions('s1', %s, %s)",
            (ORIGIN, ORIGIN + timedelta(days=2)),
        )


def test_inf_cannot_touch_published_forecasts(db: Db, spec_s1: None) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["inf"].execute(
            "INSERT INTO forecast.forecasts"
            " (spec, origin, job_id, attempt, model_version, series_id, ds, h, yhat, q10, q50, q90)"
            " VALUES ('s1', %s, %s, 1, 1, 'a', %s, 1, 0.0, 0.0, 0.0, 0.0)",
            (ORIGIN, uuid4(), ORIGIN + timedelta(hours=1)),
        )
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["inf"].execute("UPDATE forecast.forecasts SET yhat = 0 WHERE spec = 's1'")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["inf"].execute("DELETE FROM forecast.forecasts WHERE spec = 's1'")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["inf"].execute("SELECT * FROM forecast.forecasts")


def test_inf_has_no_ddl(db: Db, spec_s1: None) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["inf"].execute("CREATE TABLE forecast.hack (x int)")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["inf"].execute("DROP TABLE forecast.forecasts_s1")


@pytest.mark.parametrize("role", ["exp", "monitor"])
@pytest.mark.parametrize(
    "call",
    [
        "SELECT core.create_staging(%s, 'w', 1)",
        "SELECT core.publish_forecast(%s, 'w', 1)",
        "SELECT core.discard_staging(%s, 'w', 1)",
    ],
)
def test_other_workers_cannot_execute_publish_functions(db: Db, role: str, call: str) -> None:
    # Privilege is checked before the function body runs, so a dummy job id suffices.
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db[role].execute(call, (uuid4(),))


@pytest.mark.parametrize("role", ["monitor", "api"])
def test_readers_can_select_forecasts_and_ledger(db: Db, role: str, spec_s1: None) -> None:
    db[role].execute("SELECT * FROM forecast.forecasts").fetchall()
    db[role].execute("SELECT * FROM forecast.published").fetchall()


def test_serve_reads_forecasts_and_logs_online_requests(
    db: Db, serve: psycopg.Connection[Any]
) -> None:
    serve.execute("SELECT * FROM forecast.forecasts").fetchall()
    serve.execute("SELECT * FROM forecast.published").fetchall()
    # INSERT only: no RETURNING (that would need SELECT, which serve deliberately lacks).
    serve.execute(
        "INSERT INTO forecast.online_requests (spec, origin, model_version, series_ids)"
        " VALUES ('s1', %s, 1, %s)",
        (ORIGIN, ["a", "b"]),
    )
    row = (
        db["super"]
        .execute(
            "SELECT series_ids FROM forecast.online_requests WHERE spec = 's1' AND origin = %s",
            (ORIGIN,),
        )
        .fetchone()
    )
    assert row == (["a", "b"],)
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        serve.execute(
            "INSERT INTO forecast.forecasts"
            " (spec, origin, job_id, attempt, model_version, series_id, ds, h, yhat, q10, q50, q90)"
            " VALUES ('s1', %s, %s, 1, 1, 'a', %s, 1, 0.0, 0.0, 0.0, 0.0)",
            (ORIGIN, uuid4(), ORIGIN + timedelta(hours=1)),
        )


def test_serve_logs_the_target_in_its_own_column_and_keeps_the_response_as_sent(
    db: Db, serve: psycopg.Connection[Any]
) -> None:
    target = datetime(2026, 12, 1, 7, 14, tzinfo=timezone(timedelta(hours=-5)))
    serve.execute(
        "INSERT INTO forecast.online_requests"
        " (spec, origin, model_version, series_ids, response, target)"
        " VALUES ('s_t', %s, 1, %s, %s::jsonb, %s)",
        (ORIGIN, ["a"], '{"h": 2}', target.astimezone(UTC)),
    )
    row = (
        db["super"]
        .execute("SELECT response, target FROM forecast.online_requests WHERE spec = 's_t'")
        .fetchone()
    )
    assert row == ({"h": 2}, datetime(2026, 12, 1, 12, 14, tzinfo=UTC))
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        serve.execute("SELECT target FROM forecast.online_requests")


def test_inf_staging_grant_path(db: Db, insert_job: Callable[..., UUID], spec_s1: None) -> None:
    job_id = insert_job(
        db["api"],
        kind="predict",
        purpose="official",
        spec_name="s1",
        origin=ORIGIN,
        model_version=1,
    )
    lease = QueueClient(db["inf"]).claim("inference", "w")
    assert lease is not None
    assert lease.job.id == job_id
    row = (
        db["inf"]
        .execute("SELECT core.create_staging(%s, %s, %s)", (job_id, lease.worker_id, lease.attempt))
        .fetchone()
    )
    assert row is not None
    stage = row[0]
    assert stage == f"forecast_stage.stage_{job_id.hex}_a{lease.attempt}"
    # The per-attempt GRANT lets inf INSERT (and read back) its own staging table; the CHECK
    # pins spec/origin/job_id/attempt to the claimed job.
    db["inf"].execute(
        f"INSERT INTO {stage}"
        " (spec, origin, job_id, attempt, model_version, series_id, ds, h, yhat, q10, q50, q90)"
        " VALUES ('s1', %s, %s, %s, 1, 'a', %s, 1, 1.0, 0.5, 1.0, 1.5)",
        (ORIGIN, job_id, lease.attempt, ORIGIN + timedelta(hours=1)),
    )
    assert db["inf"].execute(f"SELECT count(*) FROM {stage}").fetchone() == (1,)
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["inf"].execute("UPDATE forecast.forecasts SET yhat = 0")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["inf"].execute("DELETE FROM forecast.forecasts")
