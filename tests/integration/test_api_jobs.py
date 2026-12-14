"""GET /v1/jobs, GET /v1/jobs/{id}, POST /v1/jobs/{id}:cancel."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import UUID

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401

from peyto.api._specs_access import encode_cursor

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
UNKNOWN = "00000000-0000-0000-0000-000000000000"


def test_jobs_page_newest_first_without_gaps_or_repeats(
    api_client: ApiClientFactory, db: Db, insert_job: Callable[..., UUID]
) -> None:
    ids = [str(insert_job(db["api"], spec_name="p")) for _ in range(5)]
    insert_job(db["api"], spec_name="other")
    viewer = api_client()
    seen: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        params: dict[str, Any] = {"spec": "p", "limit": 2}
        if cursor:
            params["cursor"] = cursor
        body = viewer.get("/v1/jobs", params=params).json()
        pages += 1
        seen += [j["id"] for j in body["items"]]
        cursor = body["next_cursor"]
        if cursor is None:
            break
    assert pages == 3
    assert seen == list(reversed(ids))


def test_jobs_filter_by_state_and_validation(
    api_client: ApiClientFactory, db: Db, insert_job: Callable[..., UUID]
) -> None:
    insert_job(db["api"], spec_name="s")
    failed = insert_job(db["api"], spec_name="s", state="FAILED", error="x")
    viewer = api_client()
    body = viewer.get("/v1/jobs", params={"state": "FAILED"}).json()
    assert [j["id"] for j in body["items"]] == [str(failed)]
    assert body["next_cursor"] is None
    assert viewer.get("/v1/jobs", params={"state": "BOGUS"}).status_code == 422
    assert viewer.get("/v1/jobs", params={"limit": 0}).status_code == 422
    assert viewer.get("/v1/jobs", params={"cursor": "!!"}).status_code == 422


def test_get_job_fields_and_404(
    api_client: ApiClientFactory, db: Db, insert_job: Callable[..., UUID]
) -> None:
    job = insert_job(db["api"], spec_name="s", purpose="adhoc", model_version=2)
    viewer = api_client()
    body = viewer.get(f"/v1/jobs/{job}").json()
    assert (body["state"], body["purpose"], body["model_version"], body["kind"]) == (
        "PENDING",
        "adhoc",
        2,
        "predict",
    )
    assert viewer.get(f"/v1/jobs/{UNKNOWN}").status_code == 404
    assert api_client(roles=None).get(f"/v1/jobs/{job}").status_code == 401


def test_cancel_pending_adhoc_job_by_modeler(
    api_client: ApiClientFactory, db: Db, insert_job: Callable[..., UUID]
) -> None:
    job = insert_job(db["api"], spec_name="s", purpose="adhoc", model_version=1)
    dependent = insert_job(db["api"], spec_name="s", depends_on=[job])
    modeler = api_client(roles=("modeler",))
    r = modeler.post(f"/v1/jobs/{job}:cancel")
    assert r.status_code == 200 and r.json() == {"job_id": str(job), "state": "CANCELLED"}
    assert api_client().get(f"/v1/jobs/{dependent}").json()["state"] == "UPSTREAM_FAILED"
    again = modeler.post(f"/v1/jobs/{job}:cancel")
    assert again.status_code == 409 and "CANCELLED" in again.json()["detail"]


def test_running_job_is_not_cancellable(
    api_client: ApiClientFactory, db: Db, insert_job: Callable[..., UUID]
) -> None:
    job = insert_job(db["api"], spec_name="s", purpose="adhoc", model_version=1)
    db["super"].execute("UPDATE core.jobs SET state = 'RUNNING' WHERE id = %s", (job,))
    r = api_client(roles=("modeler",)).post(f"/v1/jobs/{job}:cancel")
    assert r.status_code == 409 and "RUNNING" in r.json()["detail"]


def test_cancel_roles_and_unknown(
    api_client: ApiClientFactory, db: Db, insert_job: Callable[..., UUID]
) -> None:
    official = insert_job(db["api"], spec_name="s")
    adhoc = insert_job(db["api"], spec_name="s", purpose="adhoc", model_version=1)
    assert api_client(roles=("viewer",)).post(f"/v1/jobs/{adhoc}:cancel").status_code == 403
    assert api_client(roles=("service",)).post(f"/v1/jobs/{adhoc}:cancel").status_code == 403
    assert api_client(roles=("modeler",)).post(f"/v1/jobs/{official}:cancel").status_code == 403
    assert api_client(roles=("modeler",)).post(f"/v1/jobs/{UNKNOWN}:cancel").status_code == 404
    assert api_client(roles=("service",)).post(f"/v1/jobs/{official}:cancel").status_code == 200
    assert api_client(roles=("admin",)).post(f"/v1/jobs/{adhoc}:cancel").status_code == 200
    assert api_client(roles=None).post(f"/v1/jobs/{adhoc}:cancel").status_code == 401


@pytest.mark.parametrize(
    "parts",
    [
        ["nope", UNKNOWN],
        ["2026-12-07T12:00:00", UNKNOWN],
        ["2026-12-07T12:00:00Z", "not-a-uuid"],
        [1, 2],
    ],
)
def test_tampered_jobs_cursor_is_422(api_client: ApiClientFactory, parts: list[Any]) -> None:
    r = api_client().get("/v1/jobs", params={"cursor": encode_cursor(*parts)})
    assert r.status_code == 422


def test_job_reports_the_run_of_its_latest_attempt(
    api_client: ApiClientFactory, db: Db, insert_job: Callable[..., UUID]
) -> None:
    job = insert_job(db["api"], spec_name="r")
    viewer = api_client()
    assert viewer.get(f"/v1/jobs/{job}").json()["run_id"] is None

    def add_run(attempt: int) -> str:
        row = (
            db["super"]
            .execute(
                "INSERT INTO core.runs (job_id, attempt, worker_id, as_of)"
                " VALUES (%s, %s, 'w', now())"
                " RETURNING id",
                (job, attempt),
            )
            .fetchone()
        )
        assert row is not None
        return str(row[0])

    add_run(1)
    second = add_run(2)
    assert viewer.get(f"/v1/jobs/{job}").json()["run_id"] == second
    without = insert_job(db["api"], spec_name="r")
    listed = viewer.get("/v1/jobs", params={"spec": "r"}).json()["items"]
    assert {j["id"]: j["run_id"] for j in listed} == {str(job): second, str(without): None}
