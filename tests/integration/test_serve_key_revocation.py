"""Serve rejects a revoked key within about a second, through the notification listener."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from api_fixtures import make_key
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool
from testcontainers.community.postgres import PostgresContainer

from peyto.api.deps import MODELER, Principal, hash_key, require_role
from peyto.serve.auth import PRINCIPAL_TTL_S, PrincipalCache, get_principal
from peyto.serve.key_events import KeyEventListener

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
DEADLINE_S = 2.0
LONG_TTL_S = 600.0  # so only a notification, not the TTL, can explain a rejection


@pytest.fixture
def serve_dsn(postgres_container: PostgresContainer, migrated_db: None) -> str:
    host = postgres_container.get_container_host_ip()
    port = postgres_container.get_exposed_port(5432)
    return f"postgresql://serve_role@{host}:{port}/forecast_app"


@pytest.fixture
def client(serve_dsn: str) -> Iterator[TestClient]:
    app = FastAPI()
    cache = PrincipalCache(ttl=LONG_TTL_S)
    pool: ConnectionPool[Any] = ConnectionPool(serve_dsn, min_size=1, max_size=2, open=True)
    app.state.pool = pool
    app.state.principals = cache
    listener = KeyEventListener(serve_dsn, cache, retry_s=0.2)

    @app.get("/who")
    def who(p: Principal = Depends(require_role(MODELER, resolver=get_principal))) -> str:
        return p.name

    listener.start()
    try:
        with TestClient(app) as c:
            time.sleep(0.5)  # let LISTEN begin
            yield c
    finally:
        listener.stop()
        pool.close()


def _wait_for(client: TestClient, key: str, status: int) -> float:
    started = time.monotonic()
    while time.monotonic() - started < DEADLINE_S:
        if client.get("/who", headers={"X-API-Key": key}).status_code == status:
            return time.monotonic() - started
        time.sleep(0.05)
    raise AssertionError(f"still not {status} after {DEADLINE_S}s")


def test_the_default_ttl_is_a_short_backstop() -> None:
    assert PRINCIPAL_TTL_S <= 5.0


def test_a_revoked_key_is_rejected_within_a_second(client: TestClient, db: Db) -> None:
    make_key(db["api"], "sk1", ["admin"])
    key = make_key(db["api"], "sk1", ["modeler"])
    assert client.get("/who", headers={"X-API-Key": key}).status_code == 200  # now cached
    db["api"].execute("SELECT core.revoke_api_key_at(%s, NULL, NULL, 't')", (hash_key(key).hex(),))
    assert _wait_for(client, key, 401) < 1.0


def test_a_rotated_key_loses_its_cached_entry(client: TestClient, db: Db) -> None:
    key = make_key(db["api"], "sk2", ["modeler"])
    assert client.get("/who", headers={"X-API-Key": key}).status_code == 200
    db["api"].execute("SELECT core.rotate_api_key('sk2', interval '1 second')")
    assert _wait_for(client, key, 401) < DEADLINE_S  # grace of 1 s, then expired


def test_a_malformed_key_never_reaches_the_database(client: TestClient) -> None:
    assert client.get("/who", headers={"X-API-Key": "nope"}).status_code == 401


def test_the_listener_works_again_after_a_stop_and_start(serve_dsn: str, db: Db) -> None:
    cache = PrincipalCache(ttl=LONG_TTL_S)
    listener = KeyEventListener(serve_dsn, cache, retry_s=0.2)
    for _ in range(2):  # two lifespans of one app
        listener.start()
        time.sleep(0.5)
        key = make_key(db["api"], "sk3", ["viewer"])
        digest = hash_key(key)
        cache.put(digest, Principal("sk3", frozenset({"viewer"})))
        make_key(db["api"], "sk3", ["admin"])  # so revoking is not the last admin (none anyway)
        db["api"].execute("SELECT core.revoke_api_key_at(%s, NULL, NULL, 't')", (digest.hex(),))
        deadline = time.monotonic() + DEADLINE_S
        while cache.get(digest) is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert cache.get(digest) is None
        listener.stop()
