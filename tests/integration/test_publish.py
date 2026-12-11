"""Publish lifecycle: staging, fenced publish, ledger uniqueness and lease fencing.

Worker protocol under test: claim -> LeaseKeeper -> create_staging -> insert_staged ->
STOP the keeper -> publish. Discard cleans up spent attempts; after a successful
publish it is a no-op and can never touch published rows.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID

import psycopg
import pytest
from psycopg.rows import dict_row
from testcontainers.community.postgres import PostgresContainer

from peyto.jobqueue import Lease, LeaseKeeper, QueueClient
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

ORIGIN = datetime(2026, 12, 1, tzinfo=UTC)

_COLUMNS = (
    "spec",
    "origin",
    "job_id",
    "attempt",
    "model_version",
    "series_id",
    "ds",
    "h",
    "yhat",
    "q10",
    "q50",
    "q90",
)


def _job(db: Db, job_id: UUID) -> dict[str, Any]:
    with db["super"].cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM core.jobs WHERE id = %s", (job_id,))
        row = cur.fetchone()
    assert row is not None
    return row


def _runs(db: Db, job_id: UUID) -> list[tuple[Any, ...]]:
    return (
        db["super"]
        .execute(
            "SELECT attempt, outcome FROM core.runs WHERE job_id = %s ORDER BY attempt", (job_id,)
        )
        .fetchall()
    )


def _stage_exists(db: Db, table: str) -> bool:
    row = db["super"].execute("SELECT to_regclass(%s)", (table,)).fetchone()
    assert row is not None
    return row[0] is not None


def _register(db: Db, spec: str) -> None:
    """Register a day-granularity spec with origin partitions covering ORIGIN."""
    assert register_spec(db["api"], spec, "day") == f"forecasts_{spec}"
    assert ensure_partitions(db["api"], spec, ORIGIN, ORIGIN + timedelta(days=2)) == 2


def _claim_official(
    db: Db,
    insert_job: Callable[..., UUID],
    spec: str,
    *,
    worker: str = "w1",
    lease_seconds: int = 120,
) -> Lease:
    job_id = insert_job(
        db["api"],
        kind="predict",
        purpose="official",
        spec_name=spec,
        origin=ORIGIN,
        model_version=1,
    )
    lease = QueueClient(db["inf"]).claim("inference", worker, lease_seconds=lease_seconds)
    assert lease is not None
    assert lease.job.id == job_id
    return lease


def _staged_rows(lease: Lease, n: int = 3) -> list[dict[str, Any]]:
    """Rows matching the staging CHECK: spec/origin/job_id/attempt pinned to the lease."""
    job = lease.job
    assert job.spec_name is not None
    assert job.origin is not None
    assert job.model_version is not None
    rows: list[dict[str, Any]] = []
    for i in range(n):
        yhat = float(i + 1)
        rows.append(
            {
                "spec": job.spec_name,
                "origin": job.origin,
                "job_id": job.id,
                "attempt": lease.attempt,
                "model_version": job.model_version,
                "series_id": "s0",
                "ds": job.origin + timedelta(hours=i + 1),
                "h": i + 1,
                "yhat": yhat,
                "q10": yhat - 0.5,
                "q50": yhat,
                "q90": yhat + 0.5,
            }
        )
    return rows


def test_publish_happy_path(db: Db, insert_job: Callable[..., UUID]) -> None:
    _register(db, "pub1")
    lease = _claim_official(db, insert_job, "pub1")
    stage = create_staging(db["inf"], lease)
    assert stage == f"forecast_stage.stage_{lease.job.id.hex}_a{lease.attempt}"
    rows = _staged_rows(lease)
    assert insert_staged(db["inf"], stage, rows) == 3
    assert publish(db["inf"], lease) == "published"

    job = _job(db, lease.job.id)
    assert job["state"] == "SUCCEEDED"
    assert job["finished_at"] is not None
    assert job["error"] is None
    assert _runs(db, lease.job.id) == [(1, "SUCCEEDED")]

    with db["super"].cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT * FROM forecast.published WHERE spec = 'pub1' AND origin = %s", (ORIGIN,)
        )
        ledger = cur.fetchone()
    assert ledger is not None
    assert ledger["job_id"] == lease.job.id
    assert ledger["attempt"] == lease.attempt
    assert ledger["model_version"] == 1
    assert ledger["n_rows"] == 3

    published = (
        db["super"]
        .execute(
            "SELECT spec, origin, job_id, attempt, model_version, series_id, ds, h,"
            " yhat, q10, q50, q90 FROM forecast.forecasts WHERE spec = 'pub1' ORDER BY h"
        )
        .fetchall()
    )
    assert len(published) == 3
    for got, want in zip(published, rows, strict=True):
        assert got == tuple(want[c] for c in _COLUMNS)
    assert not _stage_exists(db, stage)  # spent: the rows now live in forecasts


def test_second_official_job_same_origin_is_already_published(
    db: Db, insert_job: Callable[..., UUID]
) -> None:
    _register(db, "pub2")
    first = _claim_official(db, insert_job, "pub2")
    stage1 = create_staging(db["inf"], first)
    assert stage1 is not None
    assert insert_staged(db["inf"], stage1, _staged_rows(first)) == 3
    assert publish(db["inf"], first) == "published"

    # Same spec + origin, fresh idempotency key: a distinct job, but the ledger is taken.
    second = _claim_official(db, insert_job, "pub2", worker="w2")
    assert second.job.id != first.job.id
    stage2 = create_staging(db["inf"], second)
    assert stage2 is not None
    assert insert_staged(db["inf"], stage2, _staged_rows(second)) == 3
    assert publish(db["inf"], second) == "already_published"

    job = _job(db, second.job.id)
    assert job["state"] == "FAILED"
    assert "already published" in job["error"]
    assert _runs(db, second.job.id) == [(1, "FAILED")]

    row = (
        db["super"]
        .execute(
            "SELECT job_id, attempt, n_rows FROM forecast.published"
            " WHERE spec = 'pub2' AND origin = %s",
            (ORIGIN,),
        )
        .fetchone()
    )
    assert row == (first.job.id, first.attempt, 3)  # ledger still points at the first job
    rows = (
        db["super"].execute("SELECT job_id FROM forecast.forecasts WHERE spec = 'pub2'").fetchall()
    )
    assert rows == [(first.job.id,)] * 3  # exactly the first job's rows, nothing merged in
    # 030's conflict path finishes the loser FAILED and returns before the DROP, so its
    # staging survives publish; the worker cleans up the spent attempt via discard_staging.
    assert _stage_exists(db, stage2)
    assert discard_staging(db["inf"], second) is True
    assert not _stage_exists(db, stage2)


def test_lease_lost_fences_staging_publish_and_discard(
    db: Db, insert_job: Callable[..., UUID]
) -> None:
    _register(db, "pub3")
    inf = QueueClient(db["inf"])
    job_id = insert_job(
        db["api"],
        kind="predict",
        purpose="official",
        spec_name="pub3",
        origin=ORIGIN,
        model_version=1,
    )
    old = inf.claim("inference", "w1", lease_seconds=1)
    assert old is not None and old.job.id == job_id
    old_stage = create_staging(db["inf"], old)
    assert old_stage is not None

    db["super"].execute(
        "UPDATE core.jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = %s", (job_id,)
    )
    new = inf.claim("inference", "w2", lease_seconds=1)  # reaps w1's stale lease
    assert new is not None and new.attempt == old.attempt + 1

    assert create_staging(db["inf"], old) is None
    assert publish(db["inf"], old) == "lease_lost"
    assert _job(db, job_id)["state"] == "RUNNING"  # lease_lost does not finish the job

    new_stage = create_staging(db["inf"], new)
    assert new_stage is not None
    # The live attempt's staging is refused to the old worker (fenced on worker + attempt).
    impostor = Lease(new.job, old.worker_id, new.attempt, new.as_of)
    assert discard_staging(db["inf"], impostor) is False
    assert _stage_exists(db, new_stage)
    # The dead attempt's table is fair game for anyone: it can never hold published rows.
    assert discard_staging(db["inf"], old) is True
    assert not _stage_exists(db, old_stage)
    row = _job(db, job_id)
    assert row["worker_id"] == "w2"
    assert row["attempts"] == new.attempt


def test_unregistered_spec_fails_job(db: Db, insert_job: Callable[..., UUID]) -> None:
    lease = _claim_official(db, insert_job, "pub_unreg")  # never registered
    stage = create_staging(db["inf"], lease)
    assert stage is not None  # staging only needs a live official predict lease
    assert insert_staged(db["inf"], stage, _staged_rows(lease)) == 3
    assert publish(db["inf"], lease) == "spec_not_registered"

    job = _job(db, lease.job.id)
    assert job["state"] == "FAILED"
    assert job["error"] == "spec not registered"
    assert _runs(db, lease.job.id) == [(1, "FAILED")]
    assert db["super"].execute(
        "SELECT count(*) FROM forecast.published WHERE spec = 'pub_unreg'"
    ).fetchone() == (0,)
    assert db["super"].execute(
        "SELECT count(*) FROM forecast.forecasts WHERE spec = 'pub_unreg'"
    ).fetchone() == (0,)
    # publish returned before dropping staging; the worker cleans up its spent attempt.
    assert _stage_exists(db, stage)
    assert discard_staging(db["inf"], lease) is True
    assert not _stage_exists(db, stage)


@pytest.mark.parametrize(("kind", "purpose"), [("predict", "adhoc"), ("evaluate", "official")])
def test_create_staging_none_for_non_official_predict(
    db: Db, insert_job: Callable[..., UUID], kind: str, purpose: str
) -> None:
    job_id = insert_job(
        db["api"],
        kind=kind,
        purpose=purpose,
        spec_name="pub_nonofficial",
        origin=ORIGIN,
        model_version=1,
    )
    lease = QueueClient(db["inf"]).claim("inference", "w")
    assert lease is not None and lease.job.id == job_id
    assert create_staging(db["inf"], lease) is None


def test_holder_discards_own_staging(db: Db, insert_job: Callable[..., UUID]) -> None:
    _register(db, "pub_discard")
    lease = _claim_official(db, insert_job, "pub_discard")
    stage = create_staging(db["inf"], lease)
    assert stage is not None
    assert insert_staged(db["inf"], stage, _staged_rows(lease)) == 3
    assert discard_staging(db["inf"], lease) is True
    assert not _stage_exists(db, stage)
    assert _job(db, lease.job.id)["state"] == "RUNNING"  # discard does not finish the job


def test_discard_after_publish_is_noop(db: Db, insert_job: Callable[..., UUID]) -> None:
    _register(db, "pub_after")
    lease = _claim_official(db, insert_job, "pub_after")
    stage = create_staging(db["inf"], lease)
    assert stage is not None
    rows = _staged_rows(lease)
    assert insert_staged(db["inf"], stage, rows) == 3
    assert publish(db["inf"], lease) == "published"
    assert discard_staging(db["inf"], lease) is True  # table already gone: no-op
    published = (
        db["super"]
        .execute(
            "SELECT spec, origin, job_id, attempt, model_version, series_id, ds, h,"
            " yhat, q10, q50, q90 FROM forecast.forecasts WHERE spec = 'pub_after' ORDER BY h"
        )
        .fetchall()
    )
    assert len(published) == 3
    for got, want in zip(published, rows, strict=True):
        assert got == tuple(want[c] for c in _COLUMNS)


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


def test_keeper_stopped_before_publish(
    db: Db, insert_job: Callable[..., UUID], postgres_container: PostgresContainer
) -> None:
    _register(db, "pub_keeper")
    inf = QueueClient(db["inf"])
    lease = _claim_official(db, insert_job, "pub_keeper", lease_seconds=60)
    keeper = LeaseKeeper(_keeper_connect(postgres_container), lease, interval=0.2)
    keeper.start()
    try:
        stage = create_staging(db["inf"], lease)
        assert stage is not None
        assert insert_staged(db["inf"], stage, _staged_rows(lease)) == 3
        time.sleep(0.5)  # let a few heartbeats land while "computing"
        assert keeper.lost is False
    finally:
        keeper.stop()  # protocol: heartbeats cease before publish
    assert publish(db["inf"], lease) == "published"
    time.sleep(0.5)  # any late heartbeat would have landed by now
    assert _job(db, lease.job.id)["state"] == "SUCCEEDED"
    assert keeper.lost is False
    # A heartbeat after SUCCEEDED reports lost — the stopped keeper never sends one.
    assert inf.heartbeat(lease) is False
    assert _job(db, lease.job.id)["state"] == "SUCCEEDED"


class _NoSQLConnection:
    """Any attribute access fails: proves validation happens before any SQL runs."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"insert_staged touched the connection ({name}) before validating")


@pytest.mark.parametrize(
    "table",
    [
        "forecast.forecasts",
        "public.stage_x",
        "forecast_stage.stage_ZZZ_a1",
        "forecast_stage.stage_" + "A" * 32 + "_a1",  # uppercase hex
        "forecast_stage.stage_" + "0" * 31 + "_a1",  # short hex
        "forecast_stage.stage_" + "0" * 32 + "_aX",  # non-numeric attempt
        "forecast_stage.stage_" + "0" * 32 + "_a1; DROP TABLE forecast.forecasts",
        "stage_" + "0" * 32 + "_a1",  # unqualified
    ],
)
def test_insert_staged_rejects_bad_table_names(table: str) -> None:
    conn = cast("psycopg.Connection[Any]", _NoSQLConnection())
    with pytest.raises(ValueError):
        insert_staged(conn, table, [{"spec": "x"}])


def test_insert_staged_empty_rows_is_noop() -> None:
    conn = cast("psycopg.Connection[Any]", _NoSQLConnection())
    assert insert_staged(conn, "forecast_stage.stage_" + "0" * 32 + "_a1", []) == 0


def test_a_released_predict_attempt_leaves_no_staging_table(
    db: Db, insert_job: Callable[..., UUID]
) -> None:
    _register(db, "pubrel")
    lease = _claim_official(db, insert_job, "pubrel")
    stage = create_staging(db["inf"], lease)
    assert stage is not None
    assert insert_staged(db["inf"], stage, _staged_rows(lease)) == 3
    assert _stage_exists(db, stage)
    assert QueueClient(db["inf"]).release(lease, "worker stopping") == "released"
    assert not _stage_exists(db, stage)
    assert _job(db, lease.job.id)["state"] == "PENDING"
