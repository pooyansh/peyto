"""Console queries against a database seeded through the real queue/publish APIs."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from console_seed import ORIGIN, XSS_ERROR, Db, Seeded, seed

from peyto.console import queries
from peyto.jobqueue.client import DEFAULT_LEASE_SECONDS

pytestmark = pytest.mark.integration


@pytest.fixture
def seeded(db: Db) -> Iterator[Seeded]:
    yield seed(db)


def test_queue_summary_counts_by_queue_and_state(db: Db, seeded: Seeded) -> None:
    s = queries.queue_summary(db["console"])
    by_queue = {q.queue: q for q in s.queues}
    assert by_queue["inference"].count("SUCCEEDED") == 1
    assert by_queue["inference"].count("FAILED") == 1
    assert by_queue["inference"].count("PENDING") == 1  # cs3 predict waits on train
    assert by_queue["monitoring"].count("RUNNING") == 1
    assert by_queue["experiment"].count("PENDING") == 1
    assert by_queue["experiment"].deferred == 1
    assert s.deferred == 1
    # the only PENDING jobs are a deferred train and a predict blocked on it: nothing runnable
    assert s.oldest_pending_age_s is None
    assert s.oldest_blocked_age_s is not None and s.oldest_blocked_age_s >= 0


def test_queue_summary_on_empty_database(db: Db) -> None:
    s = queries.queue_summary(db["console"])
    assert s.deferred == 0 and s.oldest_pending_age_s is None
    assert {q.queue for q in s.queues} == {"experiment", "inference", "monitoring"}


def test_active_leases_reports_heartbeat_age_and_expiry(db: Db, seeded: Seeded) -> None:
    (lease,) = queries.active_leases(db["console"])
    assert lease.job_id == seeded.running_job
    assert lease.worker_id == "mon-1" and lease.attempt == 1
    assert lease.heartbeat_age_s is not None and 0 <= lease.heartbeat_age_s < 30
    assert lease.expires_in_s == pytest.approx(DEFAULT_LEASE_SECONDS - lease.heartbeat_age_s)


def test_recent_chains_in_step_order_with_status(db: Db, seeded: Seeded) -> None:
    chains = {c.id: c for c in queries.recent_chains(db["console"])}
    c1 = chains[seeded.chain1]
    assert [j.kind for j in c1.jobs] == ["predict", "evaluate"]
    assert [j.state for j in c1.jobs] == ["SUCCEEDED", "RUNNING"]
    assert c1.status == "RUNNING" and c1.spec_name == "cs1" and c1.origin == ORIGIN
    c2 = chains[seeded.chain2]
    assert c2.status == "FAILED" and c2.jobs[0].error == XSS_ERROR
    c3 = chains[seeded.chain3]
    assert [j.state for j in c3.jobs] == ["PENDING", "PENDING"]
    assert c3.jobs[0].deferrals == 1


def test_recent_chains_filters_by_spec_and_caps_limit(db: Db, seeded: Seeded) -> None:
    assert [c.id for c in queries.recent_chains(db["console"], spec="cs2")] == [seeded.chain2]
    assert len(queries.recent_chains(db["console"], limit=1)) == 1
    assert len(queries.recent_chains(db["console"], limit=10**9)) == 3
    assert len(queries.recent_chains(db["console"], limit=-5)) == 1


def test_chain_lookup(db: Db, seeded: Seeded) -> None:
    found = queries.chain(db["console"], seeded.chain1)
    assert found is not None and found.id == seeded.chain1
    assert queries.chain(db["console"], uuid.uuid4()) is None


def test_recent_runs_include_outcome_and_duration(db: Db, seeded: Seeded) -> None:
    runs = {r.job_id: r for r in queries.recent_runs(db["console"])}
    assert runs[seeded.published_job].outcome == "SUCCEEDED"
    assert runs[seeded.published_job].duration_s is not None
    assert runs[seeded.failed_job].outcome == "FAILED"
    assert runs[seeded.running_job].outcome is None
    assert runs[seeded.running_job].duration_s is None
    assert runs[seeded.deferred_job].outcome == "deferred"
    assert runs[seeded.published_job].kind == "predict"
    assert runs[seeded.published_job].spec_name == "cs1"
    only = queries.recent_runs(db["console"], job_id=seeded.failed_job)
    assert [r.job_id for r in only] == [seeded.failed_job]


def test_publications_and_filter(db: Db, seeded: Seeded) -> None:
    (pub,) = queries.publications(db["console"])
    assert (pub.spec, pub.origin, pub.n_rows, pub.job_id) == (
        "cs1",
        ORIGIN,
        3,
        seeded.published_job,
    )
    assert queries.publications(db["console"], spec="nope") == ()


def test_forecast_preview_rows_and_limit(db: Db, seeded: Seeded) -> None:
    rows = queries.forecast_preview(db["console"], "cs1", ORIGIN)
    assert [r.h for r in rows] == [1, 2, 3]
    assert rows[0].yhat == 1.0 and rows[0].series_id == "s0"
    assert len(queries.forecast_preview(db["console"], "cs1", ORIGIN, limit=2)) == 2
    assert queries.forecast_preview(db["console"], "cs2", ORIGIN) == ()


def test_promotions_newest_first_with_gate_flag(db: Db, seeded: Seeded) -> None:
    rows = queries.promotions(db["console"])
    assert {r.to_version for r in rows} == {1, 2, 3, 4}
    assert all(r.gate_passed is True for r in rows)
    assert queries.promotions(db["console"], model="other") == ()
    assert len(queries.promotions(db["console"], model="m1", limit=2)) == 2


def test_champions_use_only_done_rows(db: Db, seeded: Seeded) -> None:
    (champ,) = queries.champions(db["console"])
    assert (champ.model_name, champ.champion, champ.previous) == ("m1", 2, 1)


def test_champions_follow_a_rollback(db: Db, seeded: Seeded) -> None:
    db["api"].execute(
        "INSERT INTO core.promotions (model_name, from_version, to_version, kind, actor, state,"
        " finished_at) VALUES ('m1', 2, 1, 'rollback', 'bob', 'DONE', now())"
    )
    (champ,) = queries.champions(db["console"])
    assert (champ.champion, champ.previous) == (1, None)


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO core.promotions (model_name, to_version, kind, actor)"
        " VALUES ('x', 1, 'promote', 'a')",
        "UPDATE core.jobs SET state = 'CANCELLED'",
        "DELETE FROM core.runs",
        "DELETE FROM core.chains",
        "UPDATE forecast.published SET n_rows = 0",
        "DELETE FROM forecast.forecasts",
        "INSERT INTO forecast.published VALUES ('x', now(), gen_random_uuid(), 1, 1, 1, now())",
        "SELECT core.cancel_job(gen_random_uuid())",
        "SELECT count(*) FROM forecast.online_requests",
    ],
)
def test_console_role_is_read_only(db: Db, statement: str) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["console"].execute(statement)


def test_console_role_can_select_but_owns_nothing(db: Db) -> None:
    row: Any = (
        db["console"]
        .execute(
            "SELECT count(*) FROM pg_class c JOIN pg_roles r ON r.oid = c.relowner"
            " WHERE r.rolname = 'console_role'"
        )
        .fetchone()
    )
    assert row == (0,)


def test_publication_lookup_by_primary_key(db: Db, seeded: Seeded) -> None:
    found = queries.publication(db["console"], "cs1", ORIGIN)
    assert found is not None and found.job_id == seeded.published_job
    assert queries.publication(db["console"], "cs1", ORIGIN.replace(year=2020)) is None
    assert queries.publication(db["console"], "nope", ORIGIN) is None


def test_oldest_pending_ignores_deferred_and_blocked_jobs(
    db: Db, insert_job: Callable[..., uuid.UUID]
) -> None:
    sup = db["super"]
    old = "now() - interval '10 days'"
    blocker = insert_job(sup, state="RUNNING")
    deferred = insert_job(sup, not_before=datetime.now(UTC) + timedelta(hours=1))
    blocked = insert_job(sup, depends_on=[blocker])
    runnable = insert_job(sup)
    for job in (deferred, blocked):
        sup.execute(f"UPDATE core.jobs SET created_at = {old} WHERE id = %s", (job,))
    sup.execute(
        "UPDATE core.jobs SET created_at = now() - interval '1 hour' WHERE id = %s", (runnable,)
    )
    row = {q.queue: q for q in queries.queue_summary(db["console"]).queues}["inference"]
    assert row.oldest_pending_age_s is not None and 3000 < row.oldest_pending_age_s < 7200
    assert row.oldest_blocked_age_s is not None and row.oldest_blocked_age_s > 9 * 86400
    assert row.deferred == 1


def test_oldest_pending_of_retried_job_counts_from_last_run_end(
    db: Db, insert_job: Callable[..., uuid.UUID]
) -> None:
    sup = db["super"]
    job = insert_job(sup, attempts=1)
    sup.execute(
        "UPDATE core.jobs SET created_at = now() - interval '10 days' WHERE id = %s", (job,)
    )
    sup.execute(
        "INSERT INTO core.runs (job_id, attempt, worker_id, as_of, started_at, finished_at,"
        " outcome) VALUES (%s, 1, 'w', now(), now() - interval '2 hours',"
        " now() - interval '1 hour', 'FAILED')",
        (job,),
    )
    s = queries.queue_summary(db["console"])
    assert s.oldest_pending_age_s is not None and 3000 < s.oldest_pending_age_s < 4200


def test_runs_for_jobs_fetches_all_given_jobs_once(db: Db, seeded: Seeded) -> None:
    ids = [seeded.published_job, seeded.failed_job]
    runs = queries.runs_for_jobs(db["console"], ids, limit=50)
    assert {r.job_id for r in runs} == set(ids) and len(runs) == 2


def test_champion_since_ignores_a_noop_repromote(db: Db, seeded: Seeded) -> None:
    (before,) = queries.champions(db["console"])
    db["api"].execute(
        "INSERT INTO core.promotions (model_name, from_version, to_version, kind, actor, state,"
        " finished_at) VALUES ('m1', 1, 2, 'promote', 'bob', 'DONE', now() + interval '1 hour')"
    )
    (after,) = queries.champions(db["console"])
    assert (after.champion, after.previous) == (2, 1)
    assert after.since == before.since
