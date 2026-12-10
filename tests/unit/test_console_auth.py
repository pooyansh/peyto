"""Console sign-in through a trusted proxy: header parsing, role mapping, and the off switch."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers

from peyto.console.app import create_app
from peyto.console.auth import (
    AuthMode,
    AuthRejectedError,
    Role,
    RoleGroups,
    auth_mode_from_env,
    principal_from_headers,
)

USER = "X-Auth-Request-User"
EMAIL = "X-Auth-Request-Email"
GROUPS = "X-Auth-Request-Groups"
DEFAULT = RoleGroups.from_env({})


def _headers(user: str | None = "ada", groups: str | None = "peyto-viewer") -> Headers:
    found = {USER: user, EMAIL: "ada@example.org", GROUPS: groups}
    return Headers({k: v for k, v in found.items() if v is not None})


@pytest.mark.parametrize(
    ("groups", "role"),
    [
        ("peyto-viewer", Role.VIEWER),
        ("peyto-approver", Role.APPROVER),
        ("peyto-admin", Role.ADMIN),
        ("peyto-viewer,peyto-admin", Role.ADMIN),  # the highest role wins
        (" other , peyto-approver ,peyto-viewer", Role.APPROVER),
    ],
)
def test_groups_map_to_the_highest_matching_role(groups: str, role: Role) -> None:
    principal = principal_from_headers(_headers(groups=groups), DEFAULT)
    assert principal.role is role
    assert principal.user == "ada" and principal.email == "ada@example.org"


def test_group_names_come_from_env_and_may_hold_several_values() -> None:
    mapping = RoleGroups.from_env(
        {"PEYTO_CONSOLE_ADMIN_GROUPS": "ops, platform", "PEYTO_CONSOLE_VIEWER_GROUPS": "all"}
    )
    assert principal_from_headers(_headers(groups="platform"), mapping).role is Role.ADMIN
    assert principal_from_headers(_headers(groups="all"), mapping).role is Role.VIEWER
    with pytest.raises(AuthRejectedError):  # the default names no longer apply to viewers
        principal_from_headers(_headers(groups="peyto-viewer"), mapping)


def test_role_order_lets_a_higher_role_satisfy_a_lower_one() -> None:
    assert Role.ADMIN.at_least(Role.APPROVER) and Role.APPROVER.at_least(Role.VIEWER)
    assert not Role.VIEWER.at_least(Role.APPROVER)


def test_a_missing_user_header_is_unauthorized() -> None:
    with pytest.raises(AuthRejectedError) as caught:
        principal_from_headers(_headers(user=None), DEFAULT)
    assert caught.value.status_code == 401


@pytest.mark.parametrize("groups", [None, "", "strangers"])
def test_a_user_without_a_known_group_is_forbidden(groups: str | None) -> None:
    with pytest.raises(AuthRejectedError) as caught:
        principal_from_headers(_headers(groups=groups), DEFAULT)
    assert caught.value.status_code == 403


def test_auth_mode_defaults_to_none_and_rejects_unknown_values() -> None:
    assert auth_mode_from_env({}) is AuthMode.NONE
    assert auth_mode_from_env({"PEYTO_CONSOLE_AUTH": " Proxy "}) is AuthMode.PROXY
    with pytest.raises(ValueError, match="PEYTO_CONSOLE_AUTH"):
        auth_mode_from_env({"PEYTO_CONSOLE_AUTH": "oidc"})


def test_empty_group_list_in_env_is_rejected() -> None:
    with pytest.raises(ValueError, match="PEYTO_CONSOLE_ADMIN_GROUPS"):
        RoleGroups.from_env({"PEYTO_CONSOLE_ADMIN_GROUPS": " , "})


@pytest.fixture
def proxied() -> TestClient:
    return TestClient(create_app(None, auth_mode=AuthMode.PROXY, role_groups=DEFAULT))


def test_proxy_mode_without_headers_answers_401(proxied: TestClient) -> None:
    for path in ("/", "/time", "/runs"):
        assert proxied.get(path).status_code == 401


def test_proxy_mode_with_an_unknown_group_answers_403(proxied: TestClient) -> None:
    assert proxied.get("/time", headers=_headers(groups="strangers")).status_code == 403


def test_proxy_mode_shows_the_email_and_role_of_the_signed_in_user(proxied: TestClient) -> None:
    r = proxied.get("/time", headers=_headers(user="opaque-id", groups="peyto-approver"))
    assert r.status_code == 200
    assert "ada@example.org &middot; approver" in r.text


def test_proxy_mode_falls_back_to_the_user_name_without_an_email(proxied: TestClient) -> None:
    headers = {
        k: v for k, v in _headers(user="grace").items() if k != EMAIL.lower()
    }  # Headers lower-cases names
    assert "grace &middot; viewer" in proxied.get("/time", headers=headers).text


def test_proxy_mode_escapes_the_user_name(proxied: TestClient) -> None:
    headers = {
        k: v for k, v in _headers(user="<b>x</b>").items() if k != EMAIL.lower()
    }  # Headers lower-cases names
    r = proxied.get("/time", headers=headers)
    assert "<b>x</b>" not in r.text and "&lt;b&gt;x&lt;/b&gt;" in r.text


def test_proxy_mode_keeps_healthz_open_for_container_probes(proxied: TestClient) -> None:
    assert proxied.get("/healthz").status_code == 200


def test_auth_off_ignores_forged_headers_and_shows_no_user() -> None:
    client = TestClient(create_app(None, auth_mode=AuthMode.NONE))
    r = client.get("/time", headers=_headers(user="mallory", groups="peyto-admin"))
    assert r.status_code == 200
    assert "mallory" not in r.text and 'class="who"' not in r.text


def test_env_switches_proxy_mode_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PEYTO_CONSOLE_AUTH", "proxy")
    assert TestClient(create_app(None)).get("/time").status_code == 401
    monkeypatch.delenv("PEYTO_CONSOLE_AUTH")
    assert TestClient(create_app(None)).get("/time").status_code == 200
