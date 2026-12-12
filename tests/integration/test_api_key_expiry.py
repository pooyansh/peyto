"""Key expiry (core.api_keys.expires_at) and rotation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from api_fixtures import (  # noqa: F401
    ApiClientFactory,
    api_client,
    api_dsn,
    api_settings,
    make_key,
)

from peyto.api.app import main
from peyto.api.deps import hash_key

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]


def _expire(db: Db, key: str, at: datetime | None) -> None:
    db["super"].execute(
        "UPDATE core.api_keys SET expires_at = %s WHERE key_sha256 = %s", (at, hash_key(key))
    )


def _expires_at(db: Db, key: str) -> datetime | None:
    row = (
        db["super"]
        .execute("SELECT expires_at FROM core.api_keys WHERE key_sha256 = %s", (hash_key(key),))
        .fetchone()
    )
    assert row is not None
    value: datetime | None = row[0]
    return value


def _status(client: Any, key: str) -> int:
    code: int = client.get("/v1/plugins", headers={"X-API-Key": key}).status_code
    return code


def test_an_expired_key_is_401_like_an_unknown_key(
    api_client: ApiClientFactory,
    db: Db,
) -> None:
    key = make_key(db["api"], "exp1", ["viewer"])
    client = api_client(roles=None)
    assert _status(client, key) == 200
    _expire(db, key, datetime.now(UTC) - timedelta(seconds=1))
    expired = client.get("/v1/plugins", headers={"X-API-Key": key})
    unknown = client.get("/v1/plugins", headers={"X-API-Key": "pk_" + "0" * 64})
    assert expired.status_code == 401 and expired.json() == unknown.json()


def test_a_future_expiry_still_works(api_client: ApiClientFactory, db: Db) -> None:
    key = make_key(db["api"], "exp2", ["viewer"])
    _expire(db, key, datetime.now(UTC) + timedelta(hours=1))
    assert _status(api_client(roles=None), key) == 200


def test_post_keys_accepts_expires_in(api_client: ApiClientFactory, db: Db) -> None:
    admin = api_client(roles=("admin",))
    r = admin.post("/v1/keys", json={"principal": "tmp", "roles": ["viewer"], "expires_in": "24h"})
    assert r.status_code == 201
    when = _expires_at(db, r.json()["key"])
    assert when is not None
    assert timedelta(hours=23) < when - datetime.now(UTC) <= timedelta(hours=24)
    assert r.json()["expires_at"] is not None


@pytest.mark.parametrize("bad", ["0h", "-1h", "soon", "10"])
def test_post_keys_rejects_a_bad_expires_in(
    api_client: ApiClientFactory,
    bad: str,
) -> None:
    r = api_client(roles=("admin",)).post(
        "/v1/keys", json={"principal": "tmp", "roles": ["viewer"], "expires_in": bad}
    )
    assert r.status_code == 422


def test_post_keys_without_expires_in_never_expires(
    api_client: ApiClientFactory,
    db: Db,
) -> None:
    r = api_client(roles=("admin",)).post("/v1/keys", json={"principal": "t", "roles": ["viewer"]})
    assert r.status_code == 201 and _expires_at(db, r.json()["key"]) is None
    assert r.json()["expires_at"] is None


def test_rotation_keeps_both_keys_during_the_grace_period_then_drops_the_old_one(
    api_client: ApiClientFactory,
    db: Db,
    api_dsn: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    old = make_key(db["api"], "rot1", ["service", "viewer"])
    main(["rotate-key", "--principal", "rot1", "--grace", "24h", "--dsn", api_dsn])
    new = capsys.readouterr().out.strip()
    assert new.startswith("pk_") and new != old
    client = api_client(roles=None)
    assert _status(client, old) == 200 and _status(client, new) == 200
    when = _expires_at(db, old)
    assert when is not None and timedelta(hours=23) < when - datetime.now(UTC) <= timedelta(
        hours=24
    )
    assert _expires_at(db, new) is None
    roles = (
        db["super"]
        .execute("SELECT roles FROM core.api_keys WHERE key_sha256 = %s", (hash_key(new),))
        .fetchone()
    )
    assert roles is not None and sorted(roles[0]) == ["service", "viewer"]
    _expire(db, old, datetime.now(UTC) - timedelta(seconds=1))
    assert _status(client, old) == 401 and _status(client, new) == 200


def test_a_second_rotation_does_not_extend_an_earlier_expiry(
    db: Db, api_dsn: str, capsys: pytest.CaptureFixture[str]
) -> None:
    old = make_key(db["api"], "rot2", ["viewer"])
    main(["rotate-key", "--principal", "rot2", "--grace", "1h", "--dsn", api_dsn])
    first = _expires_at(db, old)
    main(["rotate-key", "--principal", "rot2", "--grace", "48h", "--dsn", api_dsn])
    assert _expires_at(db, old) == first


def test_rotating_a_principal_without_an_active_key_exits_2(
    api_dsn: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as err:
        main(["rotate-key", "--principal", "nobody-here", "--grace", "1h", "--dsn", api_dsn])
    assert err.value.code == 2
    assert "nobody-here" in capsys.readouterr().err


def test_a_bad_grace_is_rejected(api_dsn: str) -> None:
    with pytest.raises(SystemExit) as err:
        main(["rotate-key", "--principal", "p", "--grace", "0h", "--dsn", api_dsn])
    assert err.value.code == 2


def _roles_of(db: Db, key: str) -> list[str]:
    row = (
        db["super"]
        .execute("SELECT roles FROM core.api_keys WHERE key_sha256 = %s", (hash_key(key),))
        .fetchone()
    )
    assert row is not None
    return sorted(row[0])


def test_rotation_gives_the_new_key_the_lifetime_of_the_newest_active_key(
    db: Db, api_dsn: str, capsys: pytest.CaptureFixture[str]
) -> None:
    old = make_key(db["api"], "rot3", ["viewer"])
    _expire(db, old, datetime.now(UTC) + timedelta(days=30))
    main(["rotate-key", "--principal", "rot3", "--grace", "1h", "--dsn", api_dsn])
    new = capsys.readouterr().out.strip()
    when = _expires_at(db, new)
    assert when is not None
    # one minute of slack: the database clock can run slightly ahead of the host clock
    assert timedelta(days=29) < when - datetime.now(UTC) <= timedelta(days=30, minutes=1)


def test_rotation_expires_in_overrides_the_inherited_lifetime(
    db: Db, api_dsn: str, capsys: pytest.CaptureFixture[str]
) -> None:
    make_key(db["api"], "rot4", ["viewer"])
    main(
        [
            "rotate-key",
            "--principal",
            "rot4",
            "--grace",
            "1h",
            "--expires-in",
            "7d",
            "--dsn",
            api_dsn,
        ]
    )
    new = capsys.readouterr().out.strip()
    when = _expires_at(db, new)
    assert when is not None
    assert timedelta(days=6) < when - datetime.now(UTC) <= timedelta(days=7)


def test_rotation_with_different_role_sets_exits_2_naming_the_principal(
    db: Db, api_dsn: str, capsys: pytest.CaptureFixture[str]
) -> None:
    make_key(db["api"], "rot5", ["viewer"])
    make_key(db["api"], "rot5", ["admin"])
    with pytest.raises(SystemExit) as err:
        main(["rotate-key", "--principal", "rot5", "--grace", "1h", "--dsn", api_dsn])
    assert err.value.code == 2
    assert "rot5" in capsys.readouterr().err


def test_rotation_with_explicit_roles_resolves_the_conflict(
    db: Db, api_dsn: str, capsys: pytest.CaptureFixture[str]
) -> None:
    make_key(db["api"], "rot6", ["viewer"])
    make_key(db["api"], "rot6", ["admin"])
    main(
        ["rotate-key", "--principal", "rot6", "--grace", "1h", "--roles", "admin", "--dsn", api_dsn]
    )
    assert _roles_of(db, capsys.readouterr().out.strip()) == ["admin"]


def test_rotation_with_the_same_roles_in_another_order_is_not_a_conflict(
    db: Db, api_dsn: str, capsys: pytest.CaptureFixture[str]
) -> None:
    make_key(db["api"], "rot7", ["viewer", "admin"])
    make_key(db["api"], "rot7", ["admin", "viewer"])
    main(["rotate-key", "--principal", "rot7", "--grace", "1h", "--dsn", api_dsn])
    assert _roles_of(db, capsys.readouterr().out.strip()) == ["admin", "viewer"]


@pytest.mark.parametrize("roles", ["ARRAY[]::text[]", "NULL::text[]"])
def test_create_api_key_with_expiry_rejects_empty_or_null_roles(db: Db, roles: str) -> None:
    with pytest.raises(psycopg.errors.RaiseException):
        db["api"].execute(f"SELECT core.create_api_key('x', {roles}, NULL)")
