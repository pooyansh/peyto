"""release_job: a preemption hands the job back without spending an attempt."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import UUID

import psycopg
import pytest
from api_job_support import job_row
from psycopg.rows import dict_row

from peyto.jobqueue import Lease, QueueClient
from peyto.jobqueue.chains import reset_dead_jobs

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]


def _expire(db: Db, job_id: UUID) -> None:
    db["super"].execute(
        "UPDATE core.jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = %s", (job_id,)
    )


def test_release_returns_the_job_to_pending_and_keeps_the_budget(
    db: Db, insert_job: Callable[..., UUID]
) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w1")
    assert lease is not None
    assert inf.release(lease, "worker stopping") == "released"
    row = job_row(db["super"], job_id)
    assert (row["state"], row["worker_id"], row["heartbeat_at"]) == ("PENDING", None, None)
    assert (row["attempts"], row["deferrals"], row["preemptions"]) == (1, 1, 1)
    assert row["error"] == "worker stopping"
    run = (
        db["super"]
        .execute(
            "SELECT outcome, preempted, finished_at FROM core.runs WHERE job_id = %s", (job_id,)
        )
        .fetchone()
    )
    assert run is not None and run[0] == "preempted" and run[1] is True and run[2] is not None


def test_a_released_job_is_claimable_again_with_a_higher_attempt(
    db: Db, insert_job: Callable[..., UUID]
) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    first = inf.claim("inference", "w1")
    assert first is not None and first.attempt == 1
    assert inf.release(first, "worker stopping") == "released"
    second = inf.claim("inference", "w2")
    assert second is not None and second.job.id == job_id and second.attempt == 2
    assert inf.heartbeat(first) is False  # the released token is fenced out
    assert inf.heartbeat(second) is True


def test_preemptions_never_exhaust_max_attempts(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    for _ in range(5):  # more releases than max_attempts = 3
        lease = inf.claim("inference", "w", max_attempts=3)
        assert lease is not None
        assert inf.release(lease, "worker stopping") == "released"
    # Real lease expiries still spend the budget: two requeues, then the third exhausts it.
    for _ in range(2):
        lease = inf.claim("inference", "w", max_attempts=3)
        assert lease is not None
        _expire(db, job_id)
        assert [
            r[1] for r in db["inf"].execute("SELECT * FROM core.reap_jobs(120, 3)").fetchall()
        ] == ["requeued"]
    lease = inf.claim("inference", "w", max_attempts=3)
    assert lease is not None
    _expire(db, job_id)
    reaped = db["inf"].execute("SELECT * FROM core.reap_jobs(120, 3)").fetchall()
    assert [r[1] for r in reaped] == ["exhausted"]
    assert job_row(db["super"], job_id)["state"] == "FAILED"


def test_the_preemption_cap_fails_the_job_and_propagates(
    db: Db, insert_job: Callable[..., UUID]
) -> None:
    job_id = insert_job(db["api"])
    child = insert_job(db["api"], depends_on=[job_id])
    inf = QueueClient(db["inf"])
    for _ in range(2):
        lease = inf.claim("inference", "w")
        assert lease is not None
        assert inf.release(lease, "worker stopping", max_preemptions=2) == "released"
    lease = inf.claim("inference", "w")
    assert lease is not None
    assert inf.release(lease, "worker stopping", max_preemptions=2) == "failed"
    row = job_row(db["super"], job_id)
    assert (row["state"], row["error"]) == ("FAILED", "preempted too many times")
    assert job_row(db["super"], child)["state"] == "UPSTREAM_FAILED"


def test_a_wrong_fence_gets_lease_lost_and_changes_nothing(
    db: Db, insert_job: Callable[..., UUID]
) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    lease = inf.claim("inference", "w1")
    assert lease is not None
    impostor = Lease(lease.job, "w2", lease.attempt, lease.as_of)
    stale = Lease(lease.job, "w1", lease.attempt + 1, lease.as_of)
    assert inf.release(impostor, "x") == "lease_lost"
    assert inf.release(stale, "x") == "lease_lost"
    row = job_row(db["super"], job_id)
    assert (row["state"], row["worker_id"], row["preemptions"]) == ("RUNNING", "w1", 0)
    assert inf.release(lease, "x") == "released"
    assert inf.release(lease, "x") == "lease_lost"  # already released


def test_the_old_workers_finish_is_refused_after_a_release(
    db: Db, insert_job: Callable[..., UUID]
) -> None:
    job_id = insert_job(db["api"])
    inf = QueueClient(db["inf"])
    old = inf.claim("inference", "w1")
    assert old is not None
    assert inf.release(old, "worker stopping") == "released"
    assert inf.finish(old, "SUCCEEDED") is False
    assert job_row(db["super"], job_id)["state"] == "PENDING"
    new = inf.claim("inference", "w2")
    assert new is not None
    assert inf.finish(old, "SUCCEEDED") is False  # still fenced after a re-claim
    assert inf.finish(new, "SUCCEEDED") is True


def test_a_resend_resets_the_preemption_count(db: Db, insert_job: Callable[..., UUID]) -> None:
    job_id = insert_job(db["api"], state="FAILED", preemptions=10)
    with db["api"].cursor(row_factory=dict_row) as cur:
        assert reset_dead_jobs(cur, [job_id]) == [job_id]
    assert job_row(db["super"], job_id)["preemptions"] == 0


@pytest.mark.parametrize("role", ["api", "console"])
def test_api_and_console_cannot_execute_release_job(
    db: Db, insert_job: Callable[..., UUID], role: str
) -> None:
    job_id = insert_job(db["api"])
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db[role].execute("SELECT core.release_job(%s, 'w', 1, 'r', 10)", (job_id,))


@pytest.mark.parametrize("role", ["exp", "inf", "monitor"])
def test_workers_can_execute_release_job(db: Db, role: str) -> None:
    row = db[role].execute("SELECT core.release_job(gen_random_uuid(), 'w', 1, 'r', 10)").fetchone()
    assert row == ("lease_lost",)
