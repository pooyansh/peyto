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
    check_proxy_secret,
    principal_from_headers,
)

USER = "X-Auth-Request-User"
EMAIL = "X-Auth-Request-Email"
GROUPS = "X-Auth-Request-Groups"
DEFAULT = RoleGroups.from_env({})
SECRET = "s3cret-shared-with-the-proxy"
SECRET_HEADER = "X-Peyto-Proxy-Secret"


def _headers(user: str | None = "ada", groups: str | None = "peyto-viewer") -> Headers:
    found = {USER: user, EMAIL: "ada@example.org", GROUPS: groups}
    return Headers({k: v for k, v in found.items() if v is not None})


def _proxied_headers(**kwargs: str | None) -> dict[str, str]:
    """Identity headers plus the proxy secret, as Caddy sends them."""
    return {**dict(_headers(**kwargs).items()), SECRET_HEADER: SECRET}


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


def test_auth_mode_has_no_default_and_rejects_unknown_values() -> None:
    for unset in ({}, {"PEYTO_CONSOLE_AUTH": ""}, {"PEYTO_CONSOLE_AUTH": "  "}):
        with pytest.raises(ValueError, match="PEYTO_CONSOLE_AUTH is not set"):
            auth_mode_from_env(unset)
    assert auth_mode_from_env({"PEYTO_CONSOLE_AUTH": "none"}) is AuthMode.NONE
    assert auth_mode_from_env({"PEYTO_CONSOLE_AUTH": " Proxy "}) is AuthMode.PROXY
    with pytest.raises(ValueError, match="PEYTO_CONSOLE_AUTH"):
        auth_mode_from_env({"PEYTO_CONSOLE_AUTH": "oidc"})


def test_empty_group_list_in_env_is_rejected() -> None:
    with pytest.raises(ValueError, match="PEYTO_CONSOLE_ADMIN_GROUPS"):
        RoleGroups.from_env({"PEYTO_CONSOLE_ADMIN_GROUPS": " , "})


@pytest.fixture
def proxied() -> TestClient:
    return TestClient(
        create_app(None, auth_mode=AuthMode.PROXY, role_groups=DEFAULT, proxy_secret=SECRET)
    )


def test_proxy_mode_with_the_secret_but_without_identity_answers_401(proxied: TestClient) -> None:
    for path in ("/", "/time", "/runs"):
        assert proxied.get(path, headers={SECRET_HEADER: SECRET}).status_code == 401


def test_proxy_mode_with_an_unknown_group_answers_403(proxied: TestClient) -> None:
    assert proxied.get("/time", headers=_proxied_headers(groups="strangers")).status_code == 403


def test_proxy_mode_shows_the_email_and_role_of_the_signed_in_user(proxied: TestClient) -> None:
    r = proxied.get("/time", headers=_proxied_headers(user="opaque-id", groups="peyto-approver"))
    assert r.status_code == 200
    assert "ada@example.org &middot; approver" in r.text


def test_proxy_mode_falls_back_to_the_user_name_without_an_email(proxied: TestClient) -> None:
    headers = {
        k: v for k, v in _proxied_headers(user="grace").items() if k != EMAIL.lower()
    }  # Headers lower-cases names
    assert "grace &middot; viewer" in proxied.get("/time", headers=headers).text


def test_proxy_mode_escapes_the_user_name(proxied: TestClient) -> None:
    headers = {
        k: v for k, v in _proxied_headers(user="<b>x</b>").items() if k != EMAIL.lower()
    }  # Headers lower-cases names
    r = proxied.get("/time", headers=headers)
    assert "<b>x</b>" not in r.text and "&lt;b&gt;x&lt;/b&gt;" in r.text


@pytest.mark.parametrize("path", ["/", "/time", "/runs"])
def test_proxy_mode_rejects_forged_identity_without_the_secret(
    proxied: TestClient, path: str
) -> None:
    forged = dict(_headers(user="mallory", groups="peyto-admin").items())
    r = proxied.get(path, headers=forged)
    assert r.status_code == 403 and "mallory" not in r.text


@pytest.mark.parametrize("wrong", ["", "wrong", SECRET + "x", SECRET[:-1], SECRET.upper()])
def test_proxy_mode_rejects_a_wrong_secret_even_with_valid_identity(
    proxied: TestClient, wrong: str
) -> None:
    headers = {**_proxied_headers(groups="peyto-admin"), SECRET_HEADER: wrong}
    assert proxied.get("/time", headers=headers).status_code == 403


def test_a_non_ascii_secret_header_is_rejected_not_a_server_error() -> None:
    headers = Headers(raw=[(SECRET_HEADER.lower().encode(), "é".encode("latin-1"))])
    with pytest.raises(AuthRejectedError) as caught:
        check_proxy_secret(headers, SECRET)
    assert caught.value.status_code == 403


def test_proxy_mode_checks_the_secret_before_looking_at_identity(proxied: TestClient) -> None:
    # no user header at all: with the secret that is a 401, without it a 403 (not "sign in")
    assert proxied.get("/time").status_code == 403
    assert proxied.get("/time", headers={SECRET_HEADER: SECRET}).status_code == 401


def test_proxy_mode_accepts_the_right_secret_with_a_valid_identity(proxied: TestClient) -> None:
    assert proxied.get("/time", headers=_proxied_headers()).status_code == 200


def test_proxy_mode_without_a_configured_secret_refuses_to_start() -> None:
    with pytest.raises(ValueError, match="PEYTO_CONSOLE_PROXY_TOKEN"):
        create_app(None, auth_mode=AuthMode.PROXY, role_groups=DEFAULT)
    with pytest.raises(ValueError, match="PEYTO_CONSOLE_PROXY_TOKEN"):
        create_app(None, auth_mode=AuthMode.PROXY, role_groups=DEFAULT, proxy_secret="")


def test_proxy_mode_keeps_healthz_open_for_container_probes(proxied: TestClient) -> None:
    assert proxied.get("/healthz").status_code == 200


def test_auth_off_ignores_forged_headers_and_shows_no_user() -> None:
    client = TestClient(create_app(None, auth_mode=AuthMode.NONE))
    r = client.get("/time", headers=_headers(user="mallory", groups="peyto-admin"))
    assert r.status_code == 200
    assert "mallory" not in r.text and 'class="who"' not in r.text


def test_env_switches_proxy_mode_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PEYTO_CONSOLE_AUTH", "proxy")
    monkeypatch.setenv("PEYTO_CONSOLE_PROXY_TOKEN", SECRET)
    client = TestClient(create_app(None))
    assert client.get("/time").status_code == 403
    assert client.get("/time", headers={SECRET_HEADER: SECRET}).status_code == 401
    monkeypatch.delenv("PEYTO_CONSOLE_AUTH")
    with pytest.raises(ValueError, match="PEYTO_CONSOLE_AUTH is not set"):
        create_app(None)  # fails closed: no variable, no console
    monkeypatch.setenv("PEYTO_CONSOLE_AUTH", "none")
    assert TestClient(create_app(None)).get("/time").status_code == 200


def test_explicit_none_logs_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="peyto.console.app"):
        create_app(None, auth_mode=AuthMode.NONE)
    assert "anyone who can reach it" in caplog.text
