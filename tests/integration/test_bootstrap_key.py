"""peyto-api bootstrap-key and core.register_api_key."""

from __future__ import annotations

import secrets
from typing import Any

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from testcontainers.community.postgres import PostgresContainer

from peyto.api.app import main
from peyto.api.deps import hash_key

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]


def _new_key() -> str:
    return "pk_" + secrets.token_hex(32)


@pytest.fixture
def super_dsn(postgres_container: PostgresContainer, migrated_db: None) -> str:
    host = postgres_container.get_container_host_ip()
    port = postgres_container.get_exposed_port(5432)
    return f"postgresql://postgres@{host}:{port}/forecast_app"


def _bootstrap(dsn: str, *extra: str) -> None:
    main(["bootstrap-key", "--dsn", dsn, *extra])


def test_bootstrapped_key_authenticates_as_admin(
    api_client: ApiClientFactory,  # noqa: F811
    super_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = _new_key()
    monkeypatch.setenv("PEYTO_BOOTSTRAP_KEY", key)
    _bootstrap(super_dsn)
    client = api_client(roles=None)
    r = client.post(
        "/v1/keys",
        headers={"X-API-Key": key},
        json={"principal": "someone", "roles": ["viewer"]},
    )
    assert r.status_code == 201


def test_principal_comes_from_the_environment(
    db: Db, super_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _new_key()
    monkeypatch.setenv("PEYTO_BOOTSTRAP_KEY", key)
    monkeypatch.setenv("PEYTO_BOOTSTRAP_PRINCIPAL", "ops")
    _bootstrap(super_dsn)
    row = (
        db["super"]
        .execute(
            "SELECT principal, roles FROM core.api_keys WHERE key_sha256 = %s", (hash_key(key),)
        )
        .fetchone()
    )
    assert row == ("ops", ["admin"])


def test_a_second_run_changes_nothing(
    db: Db, super_dsn: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key = _new_key()
    monkeypatch.setenv("PEYTO_BOOTSTRAP_KEY", key)
    _bootstrap(super_dsn)
    _bootstrap(super_dsn)
    count = (
        db["super"]
        .execute("SELECT count(*) FROM core.api_keys WHERE key_sha256 = %s", (hash_key(key),))
        .fetchone()
    )
    assert count == (1,)
    assert key not in capsys.readouterr().out


def test_the_same_key_with_other_roles_exits_2(
    super_dsn: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key = _new_key()
    monkeypatch.setenv("PEYTO_BOOTSTRAP_KEY", key)
    _bootstrap(super_dsn)
    with pytest.raises(SystemExit) as err:
        _bootstrap(super_dsn, "--roles", "viewer")
    assert err.value.code == 2
    out = capsys.readouterr()
    assert key not in out.out + out.err


def test_a_revoked_key_is_not_registered_again(
    db: Db, super_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _new_key()
    monkeypatch.setenv("PEYTO_BOOTSTRAP_KEY", key)
    _bootstrap(super_dsn)
    db["super"].execute("SELECT core.revoke_api_key(%s)", (hash_key(key),))
    with pytest.raises(SystemExit) as err:
        _bootstrap(super_dsn)
    assert err.value.code == 2


def test_an_expired_key_is_not_registered_again_and_the_message_says_so(
    db: Db, super_dsn: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key = _new_key()
    monkeypatch.setenv("PEYTO_BOOTSTRAP_KEY", key)
    _bootstrap(super_dsn)
    db["super"].execute(
        "UPDATE core.api_keys SET expires_at = now() - interval '1 second' WHERE key_sha256 = %s",
        (hash_key(key),),
    )
    with pytest.raises(SystemExit) as err:
        _bootstrap(super_dsn)
    assert err.value.code == 2
    msg = capsys.readouterr().err
    assert "expired" in msg and "new bootstrap secret" in msg and key not in msg


@pytest.mark.parametrize("roles", ["", " , "])
def test_empty_roles_exit_2(
    roles: str, super_dsn: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PEYTO_BOOTSTRAP_KEY", _new_key())
    with pytest.raises(SystemExit) as err:
        _bootstrap(super_dsn, "--roles", roles)
    assert err.value.code == 2
    assert "roles" in capsys.readouterr().err


@pytest.mark.parametrize("roles", ["ARRAY[]::text[]", "NULL::text[]"])
def test_register_api_key_rejects_empty_or_null_roles(db: Db, roles: str) -> None:
    digest = hash_key(_new_key()).hex()
    with pytest.raises(psycopg.errors.RaiseException):
        db["super"].execute(f"SELECT core.register_api_key(%s, 'x', {roles})", (digest,))


@pytest.mark.parametrize("bad", ["", "pk_short", "pk_" + "G" * 64, "x" * 67, "pk_" + "A" * 64])
def test_a_malformed_key_exits_2_without_echoing_it(
    bad: str,
    super_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PEYTO_BOOTSTRAP_KEY", bad)
    with pytest.raises(SystemExit) as err:
        _bootstrap(super_dsn)
    assert err.value.code == 2
    out = capsys.readouterr()
    assert (bad == "" or bad not in out.out + out.err) and "PEYTO_BOOTSTRAP_KEY" in out.err


def test_a_missing_variable_exits_2(
    super_dsn: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("PEYTO_BOOTSTRAP_KEY", raising=False)
    with pytest.raises(SystemExit) as err:
        _bootstrap(super_dsn)
    assert err.value.code == 2
    assert "PEYTO_BOOTSTRAP_KEY" in capsys.readouterr().err


def test_key_can_come_from_a_file(
    db: Db, super_dsn: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import os

    key = _new_key()
    (tmp_path / "k").write_text(key + "\n")
    monkeypatch.setenv("PEYTO_BOOTSTRAP_KEY_FILE", str(tmp_path / "k"))
    try:
        _bootstrap(super_dsn)
    finally:
        os.environ.pop("PEYTO_BOOTSTRAP_KEY", None)
    assert (
        db["super"]
        .execute("SELECT 1 FROM core.api_keys WHERE key_sha256 = %s", (hash_key(key),))
        .fetchone()
    )


def test_only_the_superuser_path_can_register_keys(db: Db) -> None:
    digest = hash_key(_new_key()).hex()
    for role in ("api", "console"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            db[role].execute("SELECT core.register_api_key(%s, 'x', ARRAY['admin'])", (digest,))
