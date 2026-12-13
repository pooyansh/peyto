"""peyto-api revoke-key / list-keys, the audit trail and bootstrap key supersession."""

from __future__ import annotations

import secrets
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
from testcontainers.community.postgres import PostgresContainer

from peyto.api.app import main
from peyto.api.deps import hash_key

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
ID_LEN = 16


def _kid(key: str) -> str:
    return hash_key(key).hex()[:ID_LEN]


def _status(client: Any, key: str) -> int:
    code: int = client.get("/v1/plugins", headers={"X-API-Key": key}).status_code
    return code


def _events(db: Db, key: str) -> list[tuple[str, str, str]]:
    rows = (
        db["super"]
        .execute(
            "SELECT action, principal, actor FROM core.api_key_events"
            " WHERE key_sha256 = %s ORDER BY id",
            (hash_key(key),),
        )
        .fetchall()
    )
    return [(r[0], r[1], r[2]) for r in rows]


def _expires_at(db: Db, key: str) -> datetime | None:
    row = (
        db["super"]
        .execute("SELECT expires_at FROM core.api_keys WHERE key_sha256 = %s", (hash_key(key),))
        .fetchone()
    )
    assert row is not None
    value: datetime | None = row[0]
    return value


def _end_now(db: Db, key: str) -> None:
    db["super"].execute(
        "UPDATE core.api_keys SET expires_at = now() - interval '1 second' WHERE key_sha256 = %s",
        (hash_key(key),),
    )


def test_revoke_by_prefix_gives_401_at_once_and_keeps_the_row_and_an_audit_event(
    api_client: ApiClientFactory, db: Db, api_dsn: str
) -> None:
    make_key(db["api"], "other", ["admin"])
    key = make_key(db["api"], "rv1", ["viewer"])
    client = api_client(roles=None)
    assert _status(client, key) == 200
    main(["revoke-key", _kid(key), "--dsn", api_dsn])
    assert _status(client, key) == 401
    row = (
        db["super"]
        .execute("SELECT revoked_at FROM core.api_keys WHERE key_sha256 = %s", (hash_key(key),))
        .fetchone()
    )
    assert row is not None and row[0] is not None
    [(action, principal, actor)] = _events(db, key)
    assert (action, principal) == ("revoke", "rv1") and actor.startswith("cli:")


def test_revoke_by_the_full_id(db: Db, api_dsn: str) -> None:
    key = make_key(db["api"], "rv2", ["viewer"])
    main(["revoke-key", hash_key(key).hex(), "--dsn", api_dsn])
    assert [e[0] for e in _events(db, key)] == ["revoke"]


@pytest.mark.parametrize("bad", ["abc", "XYZXYZXYZXYZ", "0" * 65])
def test_a_malformed_id_exits_2(api_dsn: str, bad: str) -> None:
    with pytest.raises(SystemExit) as err:
        main(["revoke-key", bad, "--dsn", api_dsn])
    assert err.value.code == 2


def test_an_unknown_id_exits_2(api_dsn: str) -> None:
    with pytest.raises(SystemExit) as err:
        main(["revoke-key", "f" * 20, "--dsn", api_dsn])
    assert err.value.code == 2


def test_an_ambiguous_prefix_exits_2_and_revokes_nothing(db: Db, api_dsn: str) -> None:
    for tail in ("1", "2"):
        db["super"].execute(
            "INSERT INTO core.api_keys (key_sha256, principal, roles)"
            " VALUES (decode(%s, 'hex'), 'amb', ARRAY['viewer'])",
            ("ab" * 31 + "c" + tail + "00",),
        )
    with pytest.raises(SystemExit) as err:
        main(["revoke-key", "ab" * 4, "--dsn", api_dsn])
    assert err.value.code == 2
    row = (
        db["super"]
        .execute(
            "SELECT count(*) FROM core.api_keys WHERE principal = 'amb' AND revoked_at IS NULL"
        )
        .fetchone()
    )
    assert row is not None and row[0] == 2


def test_revoking_with_grace_keeps_the_key_until_it_ends(
    api_client: ApiClientFactory, db: Db, api_dsn: str
) -> None:
    make_key(db["api"], "other2", ["admin"])
    key = make_key(db["api"], "rv3", ["viewer"])
    main(["revoke-key", _kid(key), "--grace", "1h", "--dsn", api_dsn])
    client = api_client(roles=None)
    assert _status(client, key) == 200
    when = _expires_at(db, key)
    assert when is not None
    assert timedelta(minutes=59) < when - datetime.now(UTC) <= timedelta(hours=1, minutes=1)
    _end_now(db, key)
    assert _status(client, key) == 401
    assert [e[0] for e in _events(db, key)] == ["schedule_revoke"]


def test_revoking_at_a_time_sets_that_expiry(db: Db, api_dsn: str) -> None:
    make_key(db["api"], "other3", ["admin"])
    key = make_key(db["api"], "rv4", ["viewer"])
    target = (datetime.now(UTC) + timedelta(days=2)).replace(microsecond=0)
    main(["revoke-key", _kid(key), "--at", target.isoformat(), "--dsn", api_dsn])
    assert _expires_at(db, key) == target


def test_grace_and_at_together_are_rejected(api_dsn: str) -> None:
    argv = ["revoke-key", "a" * 12, "--grace", "1h", "--at", "2030-01-01T00:00:00Z"]
    with pytest.raises(SystemExit):
        main([*argv, "--dsn", api_dsn])


def test_the_last_active_admin_key_needs_force(
    api_client: ApiClientFactory, db: Db, api_dsn: str
) -> None:
    db["super"].execute("UPDATE core.api_keys SET revoked_at = now() WHERE 'admin' = ANY(roles)")
    only = make_key(db["api"], "adm1", ["admin"])
    with pytest.raises(SystemExit) as err:
        main(["revoke-key", _kid(only), "--dsn", api_dsn])
    assert err.value.code == 2
    assert _status(api_client(roles=None), only) == 200
    main(["revoke-key", _kid(only), "--force", "--dsn", api_dsn])
    assert _status(api_client(roles=None), only) == 401


def test_one_of_two_admin_keys_can_be_revoked_without_force(db: Db, api_dsn: str) -> None:
    make_key(db["api"], "adm2", ["admin"])
    second = make_key(db["api"], "adm2", ["admin"])
    main(["revoke-key", _kid(second), "--dsn", api_dsn])
    assert [e[0] for e in _events(db, second)] == ["revoke"]


def test_revoking_a_key_that_already_ended_exits_2(db: Db, api_dsn: str) -> None:
    make_key(db["api"], "other4", ["admin"])
    key = make_key(db["api"], "rv5", ["viewer"])
    main(["revoke-key", _kid(key), "--dsn", api_dsn])
    with pytest.raises(SystemExit) as err:
        main(["revoke-key", _kid(key), "--dsn", api_dsn])
    assert err.value.code == 2


def test_the_http_delete_is_audited_too(api_client: ApiClientFactory, db: Db) -> None:
    key = make_key(db["api"], "rv6", ["viewer"])
    r = api_client(roles=("admin",)).delete(f"/v1/keys/{hash_key(key).hex()}")
    assert r.status_code == 204
    [(action, principal, actor)] = _events(db, key)
    assert (action, principal) == ("revoke", "rv6") and actor.startswith("api:")


def test_the_http_delete_refuses_to_revoke_the_last_active_admin_key(
    api_client: ApiClientFactory, db: Db
) -> None:
    client = api_client(roles=("admin",), principal="only-admin")
    own = client.headers["X-API-Key"]
    db["super"].execute(
        "UPDATE core.api_keys SET revoked_at = now()"
        " WHERE 'admin' = ANY (roles) AND revoked_at IS NULL AND key_sha256 <> %s",
        (hash_key(own),),
    )
    assert client.delete(f"/v1/keys/{hash_key(own).hex()}").status_code == 409
    assert client.get("/v1/plugins").status_code == 200  # still active


def test_the_http_delete_of_an_already_revoked_or_unknown_key_is_404(
    api_client: ApiClientFactory, db: Db
) -> None:
    client = api_client(roles=("admin",))
    key = make_key(db["api"], "rv7", ["viewer"])
    assert client.delete(f"/v1/keys/{hash_key(key).hex()}").status_code == 204
    assert client.delete(f"/v1/keys/{hash_key(key).hex()}").status_code == 404
    assert client.delete(f"/v1/keys/{'0' * 64}").status_code == 404
    assert client.delete(f"/v1/keys/{hash_key(key).hex().upper()}").status_code == 404


def test_list_keys_shows_ids_and_states_but_never_a_key(
    db: Db, api_dsn: str, capsys: pytest.CaptureFixture[str]
) -> None:
    key = make_key(db["api"], "lk1", ["viewer"])
    main(["list-keys", "--principal", "lk1", "--dsn", api_dsn])
    out = capsys.readouterr().out
    assert hash_key(key).hex()[:12] in out and "active" in out and key not in out


@pytest.fixture
def super_dsn(postgres_container: PostgresContainer, migrated_db: None) -> str:
    host = postgres_container.get_container_host_ip()
    port = postgres_container.get_exposed_port(5432)
    return f"postgresql://postgres@{host}:{port}/forecast_app"


def _bootstrap(
    dsn: str, key: str, mp: pytest.MonkeyPatch, *extra: str, principal: str, roles: str = "admin"
) -> None:
    mp.setenv("PEYTO_BOOTSTRAP_KEY", key)
    main(["bootstrap-key", "--dsn", dsn, "--principal", principal, "--roles", roles, *extra])


def _new_key() -> str:
    return "pk_" + secrets.token_hex(32)


def test_a_new_bootstrap_key_retires_the_old_one_after_the_grace_period(
    api_client: ApiClientFactory,
    db: Db,
    super_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old, new = _new_key(), _new_key()
    _bootstrap(super_dsn, old, monkeypatch, "--grace", "1h", principal="rot-a")
    _bootstrap(super_dsn, new, monkeypatch, "--grace", "1h", principal="rot-a")
    client = api_client(roles=None)
    assert _status(client, old) == 200 and _status(client, new) == 200
    when = _expires_at(db, old)
    assert when is not None and timedelta(minutes=59) < when - datetime.now(UTC)
    assert _expires_at(db, new) is None
    assert [e[0] for e in _events(db, old)] == ["bootstrap_supersede"]
    _end_now(db, old)  # the grace period has passed
    assert _status(client, old) == 401 and _status(client, new) == 200


def test_the_default_grace_is_a_day(
    db: Db, super_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    old, new = _new_key(), _new_key()
    monkeypatch.delenv("PEYTO_BOOTSTRAP_GRACE", raising=False)
    _bootstrap(super_dsn, old, monkeypatch, principal="rot-b")
    _bootstrap(super_dsn, new, monkeypatch, principal="rot-b")
    when = _expires_at(db, old)
    assert when is not None
    assert timedelta(hours=23) < when - datetime.now(UTC) <= timedelta(hours=24, minutes=1)


def test_rerunning_the_bootstrap_changes_nothing(
    db: Db, super_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    old, new = _new_key(), _new_key()
    _bootstrap(super_dsn, old, monkeypatch, "--grace", "1h", principal="rot-c")
    _bootstrap(super_dsn, new, monkeypatch, "--grace", "1h", principal="rot-c")
    first = _expires_at(db, old)
    _bootstrap(super_dsn, new, monkeypatch, "--grace", "48h", principal="rot-c")
    assert _expires_at(db, old) == first and len(_events(db, old)) == 1


def test_only_bootstrap_keys_of_the_same_principal_are_retired(
    db: Db, super_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    manual = make_key(db["api"], "rot-d", ["admin"])
    sibling = _new_key()
    _bootstrap(super_dsn, sibling, monkeypatch, principal="rot-d-other")
    _bootstrap(super_dsn, _new_key(), monkeypatch, principal="rot-d")
    _bootstrap(super_dsn, _new_key(), monkeypatch, principal="rot-d")
    assert _expires_at(db, manual) is None and _expires_at(db, sibling) is None


def test_a_bad_bootstrap_grace_exits_2(super_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit) as err:
        _bootstrap(super_dsn, _new_key(), monkeypatch, "--grace", "0h", principal="rot-e")
    assert err.value.code == 2


def test_scheduling_one_admin_then_revoking_the_other_cannot_leave_no_admin(
    db: Db, api_dsn: str
) -> None:
    db["super"].execute("UPDATE core.api_keys SET revoked_at = now() WHERE 'admin' = ANY(roles)")
    a = make_key(db["api"], "adm3", ["admin"])
    b = make_key(db["api"], "adm3", ["admin"])
    main(["revoke-key", _kid(a), "--grace", "1h", "--dsn", api_dsn])
    with pytest.raises(SystemExit) as err:
        main(["revoke-key", _kid(b), "--dsn", api_dsn])
    assert err.value.code == 2
    assert _events(db, b) == []


def test_scheduling_the_end_of_the_only_admin_key_needs_force(db: Db, api_dsn: str) -> None:
    db["super"].execute("UPDATE core.api_keys SET revoked_at = now() WHERE 'admin' = ANY(roles)")
    only = make_key(db["api"], "adm4", ["admin"])
    with pytest.raises(SystemExit):
        main(["revoke-key", _kid(only), "--grace", "1h", "--dsn", api_dsn])
    assert _expires_at(db, only) is None


def test_a_scheduled_revoke_that_changes_nothing_writes_no_event(db: Db, api_dsn: str) -> None:
    make_key(db["api"], "other5", ["admin"])
    key = make_key(db["api"], "rv7", ["viewer"])
    main(["revoke-key", _kid(key), "--grace", "1h", "--dsn", api_dsn])
    first = _expires_at(db, key)
    main(["revoke-key", _kid(key), "--grace", "48h", "--dsn", api_dsn])
    assert _expires_at(db, key) == first and len(_events(db, key)) == 1


def test_re_registering_an_unmarked_key_marks_it_so_a_later_bootstrap_retires_it(
    db: Db, super_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _new_key()
    db["super"].execute(
        "INSERT INTO core.api_keys (key_sha256, principal, roles)"
        " VALUES (%s, 'rot-f', ARRAY['admin'])",
        (hash_key(old),),
    )
    _bootstrap(super_dsn, old, monkeypatch, principal="rot-f", roles="admin")
    _bootstrap(super_dsn, _new_key(), monkeypatch, "--grace", "1h", principal="rot-f")
    assert [e[0] for e in _events(db, old)] == ["bootstrap_supersede"]


def test_a_bad_bootstrap_grace_in_the_environment_is_named(
    super_dsn: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PEYTO_BOOTSTRAP_GRACE", "soon")
    with pytest.raises(SystemExit):
        _bootstrap(super_dsn, _new_key(), monkeypatch, principal="rot-g")
    assert "PEYTO_BOOTSTRAP_GRACE" in capsys.readouterr().err


def test_a_rotated_out_admin_key_is_not_cover_for_revoking_the_new_one(
    api_client: ApiClientFactory, db: Db
) -> None:
    client = api_client(roles=("admin",), principal="rot-admin")
    own = client.headers["X-API-Key"]
    db["super"].execute(
        "UPDATE core.api_keys SET revoked_at = now()"
        " WHERE 'admin' = ANY (roles) AND revoked_at IS NULL AND key_sha256 <> %s",
        (hash_key(own),),
    )
    row = db["api"].execute("SELECT core.rotate_api_key('rot-admin', interval '1 hour')").fetchone()
    assert row is not None
    new_key: str = row[0]
    # the old key now ends within the hour, so it is no cover for the new one
    assert client.delete(f"/v1/keys/{hash_key(new_key).hex()}").status_code == 409
