"""170: key notifications, the dropped two-argument create, definer owners and search_path."""

from __future__ import annotations

from typing import Any

import psycopg
import pytest
from api_fixtures import make_key

from peyto.api.deps import hash_key

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
CHANNEL = "peyto_api_keys"
WAIT_S = 3.0


def _payloads(listener: psycopg.Connection[Any]) -> list[str]:
    got = [n.payload for n in listener.notifies(timeout=WAIT_S, stop_after=1)]
    got += [n.payload for n in listener.notifies(timeout=0.3)]
    return got


@pytest.fixture
def listener(db: Db, connect_as: Any) -> psycopg.Connection[Any]:
    conn: psycopg.Connection[Any] = connect_as("postgres")
    conn.execute(f"LISTEN {CHANNEL}")
    return conn


def test_revoke_at_notifies_the_key_hash(db: Db, listener: psycopg.Connection[Any]) -> None:
    make_key(db["api"], "n1", ["admin"])
    key = make_key(db["api"], "n1", ["viewer"])
    listener.execute("SELECT 1")
    list(listener.notifies(timeout=0.2))
    digest = hash_key(key).hex()
    db["api"].execute("SELECT core.revoke_api_key_at(%s, NULL, NULL, 't')", (digest,))
    assert _payloads(listener) == [digest]


def test_a_scheduled_end_notifies_too(db: Db, listener: psycopg.Connection[Any]) -> None:
    key = make_key(db["api"], "n2", ["viewer"])
    list(listener.notifies(timeout=0.2))
    digest = hash_key(key).hex()
    db["api"].execute("SELECT core.revoke_api_key_at(%s, NULL, interval '1 hour', 't')", (digest,))
    assert _payloads(listener) == [digest]


def test_rotate_sends_an_empty_payload(db: Db, listener: psycopg.Connection[Any]) -> None:
    make_key(db["api"], "n3", ["viewer"])
    list(listener.notifies(timeout=0.2))
    db["api"].execute("SELECT core.rotate_api_key('n3', interval '1 hour')")
    assert _payloads(listener) == [""]


def test_bootstrap_supersede_notifies_the_old_key(
    db: Db, listener: psycopg.Connection[Any]
) -> None:
    old, new = "a" * 64, "b" * 64
    db["super"].execute("SELECT core.register_api_key(%s, 'n4', ARRAY['admin'])", (old,))
    list(listener.notifies(timeout=0.2))
    db["super"].execute(
        "SELECT core.register_api_key(%s, 'n4', ARRAY['admin'], interval '1 hour')", (new,)
    )
    assert _payloads(listener) == [old]


def test_the_two_argument_create_is_gone_and_empty_roles_are_refused(db: Db) -> None:
    with pytest.raises(psycopg.errors.UndefinedFunction):
        db["api"].execute("SELECT core.create_api_key('x', ARRAY['viewer'])")
    with pytest.raises(psycopg.errors.RaiseException):
        db["api"].execute("SELECT core.create_api_key('x', ARRAY[]::text[], NULL)")


def test_no_definer_function_is_owned_by_a_login_role(db: Db) -> None:
    rows = (
        db["super"]
        .execute(
            "SELECT p.oid::regprocedure::text, r.rolname FROM pg_proc p"
            " JOIN pg_roles r ON r.oid = p.proowner"
            " WHERE p.prosecdef AND r.rolcanlogin AND p.pronamespace::regnamespace::text"
            " IN ('core', 'monitoring', 'forecast', 'forecast_stage')"
        )
        .fetchall()
    )
    assert rows == []


def test_every_definer_search_path_ends_with_pg_temp(db: Db) -> None:
    rows = (
        db["super"]
        .execute(
            "SELECT p.oid::regprocedure::text FROM pg_proc p"
            " WHERE p.prosecdef AND p.pronamespace::regnamespace::text"
            " IN ('core', 'monitoring', 'forecast', 'forecast_stage')"
            " AND NOT EXISTS (SELECT 1 FROM unnest(coalesce(p.proconfig, '{}')) c"
            "                  WHERE c LIKE 'search_path=%%pg_temp')"
        )
        .fetchall()
    )
    assert rows == []


def test_cron_retrain_functions_still_work_under_the_new_owner(db: Db) -> None:
    row = (
        db["super"]
        .execute(
            "SELECT r.rolname, r.rolcanlogin FROM pg_proc p JOIN pg_roles r ON r.oid = p.proowner"
            " WHERE p.proname = 'record_cron_retrain'"
        )
        .fetchone()
    )
    assert row == ("monitor_owner", False)
