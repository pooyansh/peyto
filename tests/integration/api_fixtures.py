"""Shared API fixtures; import them in API test modules (``from api_fixtures import ...``)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from testcontainers.community.postgres import PostgresContainer

from peyto.api.app import create_app
from peyto.api.settings import ApiSettings
from peyto.registry import FilesystemRegistry

__all__ = ["ApiClientFactory", "api_client", "api_dsn", "api_settings", "make_key"]

ApiClientFactory = Callable[..., TestClient]
Db = dict[str, psycopg.Connection[Any]]


def make_key(conn: psycopg.Connection[Any], principal: str, roles: list[str]) -> str:
    """Create an API key through ``core.create_api_key`` (conn must be api_role, autocommit)."""
    row = conn.execute("SELECT core.create_api_key(%s, %s, NULL)", (principal, roles)).fetchone()
    assert row is not None
    key: str = row[0]
    return key


@pytest.fixture
def api_dsn(postgres_container: PostgresContainer, migrated_db: None) -> str:
    host = postgres_container.get_container_host_ip()
    port = postgres_container.get_exposed_port(5432)
    return f"postgresql://api_role@{host}:{port}/forecast_app"


@pytest.fixture
def api_settings(api_dsn: str, tmp_path: Path) -> ApiSettings:
    return ApiSettings(dsn=api_dsn, registry="filesystem", registry_root=str(tmp_path / "reg"))


@pytest.fixture
def api_client(db: Db, api_settings: ApiSettings) -> Iterator[ApiClientFactory]:
    """Factory ``api_client(roles=("viewer",), principal="tester")`` -> TestClient with the key set.

    ``api_client(roles=None)`` returns a client with no key. All clients share one app.
    """
    app = create_app(api_settings, registry=FilesystemRegistry(api_settings.registry_root or ""))
    with ExitStack() as stack:
        stack.enter_context(TestClient(app))  # runs lifespan (startup reconcile)

        def factory(
            roles: tuple[str, ...] | None = ("viewer",), principal: str = "tester"
        ) -> TestClient:
            headers = {}
            if roles is not None:
                headers["X-API-Key"] = make_key(db["api"], principal, list(roles))
            client = stack.enter_context(TestClient(app, headers=headers))
            return client

        yield factory
