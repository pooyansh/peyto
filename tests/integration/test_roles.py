"""Permission fences: workers read-only, API control plane, consumers EXECUTE-only."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import UUID

import psycopg
import pytest

pytestmark = pytest.mark.integration

WORKERS = ("exp", "inf", "monitor")


def test_workers_cannot_update_jobs(
    db: dict[str, psycopg.Connection[Any]], insert_job: Callable[..., UUID]
) -> None:
    job_id = insert_job(db["api"])
    for role in WORKERS:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            db[role].execute("UPDATE core.jobs SET state = 'SUCCEEDED' WHERE id = %s", (job_id,))
    row = db["super"].execute("SELECT state FROM core.jobs WHERE id = %s", (job_id,)).fetchone()
    assert row == ("PENDING",)


def test_workers_cannot_insert_jobs(db: dict[str, psycopg.Connection[Any]]) -> None:
    for role in WORKERS:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            db[role].execute(
                "INSERT INTO core.jobs (queue, kind, spec_name) VALUES ('experiment', 'train', 's')"
            )


def test_api_can_insert_chain_and_job(
    db: dict[str, psycopg.Connection[Any]], insert_job: Callable[..., UUID]
) -> None:
    chain_row = (
        db["api"]
        .execute(
            "INSERT INTO core.chains (spec_name, origin, steps)"
            " VALUES ('test_spec', now(), %s) RETURNING id",
            (["predict"],),
        )
        .fetchone()
    )
    assert chain_row is not None
    job_id = insert_job(db["api"], chain_id=chain_row[0])
    row = (
        db["api"]
        .execute("SELECT state, chain_id FROM core.jobs WHERE id = %s", (job_id,))
        .fetchone()
    )
    assert row == ("PENDING", chain_row[0])


def test_consumers_can_execute_queue_functions(db: dict[str, psycopg.Connection[Any]]) -> None:
    for role in WORKERS:
        rows = db[role].execute("SELECT core.claim_job('w', 'experiment', NULL, 120, 3)").fetchall()
        assert rows == []


def test_api_cannot_claim(db: dict[str, psycopg.Connection[Any]]) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["api"].execute("SELECT core.claim_job('w', 'experiment', NULL, 120, 3)")


def test_workers_cannot_execute_cancel(
    db: dict[str, psycopg.Connection[Any]], insert_job: Callable[..., UUID]
) -> None:
    job_id = insert_job(db["api"])
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["exp"].execute("SELECT core.cancel_job(%s)", (job_id,))
