"""``/v1/model-images``: record, list and retire model images."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401

from peyto.plugins.seasonal_naive import SeasonalNaive

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
DIGEST = "d" * 64
REPOSITORY = "localhost:5000/peyto/models"
REF = f"{REPOSITORY}@sha256:{DIGEST}"
CAPABILITIES = SeasonalNaive.capabilities.to_json()


def _body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "ref": REF,
        "repository": REPOSITORY,
        "lock_hash": "l" * 64,
        "plugin": "needs_extra_dep",
        "plugin_version": "1.0.0",
        "capabilities": CAPABILITIES,
        "params_schema": {"type": "object"},
        "retrain_strategies": ["full"],
        "contract": "1.0",
        "python": "3.12.8",
        "peyto_version": "0.1.0",
        "conformance": "passed",
        "requirements": ["tabulate==0.9.0"],
    }
    body.update(overrides)
    return body


@pytest.fixture(autouse=True)
def _clean(db: Db) -> Iterator[None]:
    db["super"].execute("DELETE FROM core.model_images")
    yield
    db["super"].execute("DELETE FROM core.model_images")


def test_post_requires_admin(api_client: ApiClientFactory) -> None:
    assert api_client(roles=("modeler",)).post("/v1/model-images", json=_body()).status_code == 403
    assert api_client(roles=None).post("/v1/model-images", json=_body()).status_code == 401
    created = api_client(roles=("admin",), principal="ci").post("/v1/model-images", json=_body())
    assert created.status_code == 201, created.text
    assert created.json()["created_by"] == "ci"
    assert created.json()["ref"] == REF


def test_post_rejects_unqualified_or_tag_ref(api_client: ApiClientFactory) -> None:
    admin = api_client(roles=("admin",))
    for ref in (
        f"peyto/models@sha256:{DIGEST}",
        f"{REPOSITORY}:latest",
        f"{REPOSITORY}@sha256:abc",
    ):
        reply = admin.post("/v1/model-images", json=_body(ref=ref))
        assert reply.status_code == 422, ref


def test_post_rejects_a_repository_that_is_not_the_refs(
    api_client: ApiClientFactory,
) -> None:
    reply = api_client(roles=("admin",)).post(
        "/v1/model-images", json=_body(repository="localhost:5000/other")
    )
    assert reply.status_code == 422


def test_post_rejects_unsupported_contract(api_client: ApiClientFactory) -> None:
    admin = api_client(roles=("admin",))
    assert admin.post("/v1/model-images", json=_body(contract="2.0")).status_code == 422
    assert admin.post("/v1/model-images", json=_body(contract="x")).status_code == 422


def test_post_rejects_incomplete_capabilities(api_client: ApiClientFactory) -> None:
    reply = api_client(roles=("admin",)).post(
        "/v1/model-images", json=_body(capabilities={"requires_fit": True})
    )
    assert reply.status_code == 422


def test_post_twice_is_a_conflict(api_client: ApiClientFactory) -> None:
    admin = api_client(roles=("admin",))
    assert admin.post("/v1/model-images", json=_body()).status_code == 201
    assert admin.post("/v1/model-images", json=_body()).status_code == 409


def test_get_lists_active(api_client: ApiClientFactory) -> None:
    admin = api_client(roles=("admin",))
    other = f"{REPOSITORY}@sha256:{'e' * 64}"
    admin.post("/v1/model-images", json=_body())
    admin.post("/v1/model-images", json=_body(ref=other, plugin="other", lock_hash="m" * 64))

    viewer = api_client(roles=("viewer",))
    everything = viewer.get("/v1/model-images")
    only = viewer.get("/v1/model-images", params={"plugin": "other"})

    assert everything.status_code == 200
    assert sorted(r["plugin"] for r in everything.json()["items"]) == ["needs_extra_dep", "other"]
    assert [r["ref"] for r in only.json()["items"]] == [other]
    assert api_client(roles=None).get("/v1/model-images").status_code == 401


def test_retire_hides_from_newest(api_client: ApiClientFactory) -> None:
    admin = api_client(roles=("admin",))
    admin.post("/v1/model-images", json=_body())

    assert api_client(roles=("modeler",)).post(f"/v1/model-images/{REF}/retire").status_code == 403
    retired = admin.post(f"/v1/model-images/{REF}/retire")

    assert retired.status_code == 200, retired.text
    assert retired.json()["retired_at"] is not None
    assert api_client(roles=("viewer",)).get("/v1/model-images").json()["items"] == []
    assert admin.post(f"/v1/model-images/{REF}/retire").status_code == 404


def test_retire_unknown_ref_is_not_found(api_client: ApiClientFactory) -> None:
    reply = api_client(roles=("admin",)).post(f"/v1/model-images/{REF}/retire")
    assert reply.status_code == 404


def test_post_rejects_hosts_the_database_would_refuse(
    api_client: ApiClientFactory,
) -> None:
    admin = api_client(roles=("admin",))
    for host in ("Registry.Example.com", "my_reg.example.com"):
        repository = f"{host}/peyto/models"
        ref = f"{repository}@sha256:{DIGEST}"
        reply = admin.post("/v1/model-images", json=_body(ref=ref, repository=repository))
        assert reply.status_code == 422, host


def test_get_survives_a_row_of_an_unsupported_contract(
    api_client: ApiClientFactory,
    db: Db,
) -> None:
    db["super"].execute(
        "INSERT INTO core.model_images (ref, repository, lock_hash, plugin, plugin_version,"
        " capabilities, params_schema, contract, python, peyto_version, conformance, requirements,"
        " created_by) VALUES (%s, %s, 'l', 'old', '1', '{}', '{}', '9.0', '3.12', '0.1.0',"
        " 'passed', '{}', 'ci')",
        (REF, REPOSITORY),
    )

    reply = api_client(roles=("viewer",)).get("/v1/model-images")

    assert reply.status_code == 200
    assert [r["contract"] for r in reply.json()["items"]] == ["9.0"]


def test_get_can_include_retired_images(api_client: ApiClientFactory) -> None:
    admin = api_client(roles=("admin",))
    admin.post("/v1/model-images", json=_body())
    admin.post(f"/v1/model-images/{REF}/retire")

    listed = admin.get("/v1/model-images", params={"include_retired": "true"})

    assert [r["ref"] for r in listed.json()["items"]] == [REF]
    assert listed.json()["items"][0]["retired_at"] is not None


def test_get_pages_newest_first_without_gaps(api_client: ApiClientFactory) -> None:
    admin = api_client(roles=("admin",))
    refs = [f"{REPOSITORY}@sha256:{c * 64}" for c in "abc"]
    for ref in refs:
        assert admin.post("/v1/model-images", json=_body(ref=ref)).status_code == 201
    seen: list[str] = []
    params: dict[str, Any] = {"limit": 2}
    for _ in range(5):
        body = admin.get("/v1/model-images", params=params).json()
        assert len(body["items"]) <= 2
        seen += [r["ref"] for r in body["items"]]
        if body["next_cursor"] is None:
            break
        params["cursor"] = body["next_cursor"]
    assert sorted(seen) == sorted(refs)
    assert seen == list(reversed(refs))  # created in order, listed newest first
    assert admin.get("/v1/model-images", params={"cursor": "x"}).status_code == 422


@pytest.mark.parametrize(
    "cursor",
    [
        "garbage",
        # urlsafe-base64 JSON lists: a naive timestamp, and a non-timestamp string
        "WyIyMDI2LTEyLTA3VDEyOjAwOjAwIiwgInIiXQ==",
        "WyJub3QtYS1kYXRlIiwgInIiXQ==",
    ],
)
def test_get_with_a_malformed_cursor_is_422(api_client: ApiClientFactory, cursor: str) -> None:
    assert api_client().get("/v1/model-images", params={"cursor": cursor}).status_code == 422
