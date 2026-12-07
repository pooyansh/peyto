"""API-key authentication and role checks."""

from __future__ import annotations

import hashlib

import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401

pytestmark = pytest.mark.integration

ADMIN_ROUTE = ("POST", "/v1/keys")


def _create(client, roles: list[str]):  # type: ignore[no-untyped-def]
    return client.post("/v1/keys", json={"principal": "p", "roles": roles})


def test_no_key_is_401(api_client: ApiClientFactory) -> None:
    r = api_client(roles=None).get("/v1/plugins")
    assert r.status_code == 401
    assert r.json() == {"detail": "missing or unknown API key"}


def test_unknown_key_is_401(api_client: ApiClientFactory) -> None:
    client = api_client(roles=None)
    r = client.get("/v1/plugins", headers={"X-API-Key": "pk_nope"})
    assert r.status_code == 401


def test_viewer_can_read_but_not_admin_route(api_client: ApiClientFactory) -> None:
    client = api_client(roles=("viewer",))
    assert client.get("/v1/plugins").status_code == 200
    assert _create(client, ["viewer"]).status_code == 403


@pytest.mark.parametrize("role", ["viewer", "modeler", "approver", "service", "admin"])
def test_any_authenticated_role_can_read(api_client: ApiClientFactory, role: str) -> None:
    client = api_client(roles=(role,))
    assert client.get("/v1/plugins").status_code == 200
    assert client.get("/v1/specs").status_code == 200


def test_write_roles_are_not_implied_by_other_roles(api_client: ApiClientFactory) -> None:
    body = {"principal": "p", "roles": ["viewer"]}
    for role in ("viewer", "modeler", "approver", "service"):
        assert api_client(roles=(role,)).post("/v1/keys", json=body).status_code == 403
    assert api_client(roles=("viewer",)).post("/v1/specs", json={}).status_code == 403
    assert api_client(roles=("approver",)).post("/v1/specs", json={}).status_code == 403


def test_admin_satisfies_every_role(api_client: ApiClientFactory) -> None:
    admin = api_client(roles=("admin",))
    assert admin.get("/v1/plugins").status_code == 200
    assert admin.get("/v1/grids").status_code == 200
    assert _create(admin, ["viewer"]).status_code == 201


def test_created_key_works_and_revoke_makes_it_401(api_client: ApiClientFactory) -> None:
    admin = api_client(roles=("admin",))
    r = _create(admin, ["viewer", "modeler"])
    assert r.status_code == 201
    body = r.json()
    assert body["principal"] == "p" and body["roles"] == ["viewer", "modeler"]
    key = body["key"]
    fresh = api_client(roles=None)
    assert fresh.get("/v1/plugins", headers={"X-API-Key": key}).status_code == 200
    digest = hashlib.sha256(key.encode()).hexdigest()
    assert admin.delete(f"/v1/keys/{digest}").status_code == 204
    assert fresh.get("/v1/plugins", headers={"X-API-Key": key}).status_code == 401
    assert admin.delete(f"/v1/keys/{digest}").status_code == 404


def test_key_validation_errors_are_422(api_client: ApiClientFactory) -> None:
    admin = api_client(roles=("admin",))
    assert _create(admin, ["root"]).status_code == 422
    assert _create(admin, []).status_code == 422
    assert admin.delete("/v1/keys/zz").status_code == 422
    assert admin.delete(f"/v1/keys/{' ' * 64}").status_code == 422
    assert admin.delete(f"/v1/keys/{'aa' * 15}  {'bb' * 16}").status_code == 422
