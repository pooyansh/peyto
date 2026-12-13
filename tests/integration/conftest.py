"""Integration infrastructure: throwaway postgres:16, migrations, per-role connections.

Trust auth (POSTGRES_HOST_AUTH_METHOD=trust) lets the cluster roles from 001_roles.sql
log in without passwords. Unit tests never import this module's fixtures, so the unit
suite stays runnable without Docker.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
import pytest
from testcontainers.community.postgres import PostgresContainer

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "db" / "migrations"
APP_DB = "forecast_app"
ROLE_USERS = {
    "api": "api_role",
    "exp": "exp_role",
    "inf": "inf_role",
    "monitor": "monitor_role",
    "console": "console_role",
    "super": "postgres",
}


def _connect(
    container: PostgresContainer, user: str, dbname: str, *, autocommit: bool = True
) -> psycopg.Connection[Any]:
    return psycopg.connect(
        host=container.get_container_host_ip(),
        port=int(container.get_exposed_port(5432)),
        user=user,
        dbname=dbname,
        autocommit=autocommit,
    )


def _mountable_docker_socket() -> None:
    """Docker Desktop's ~/.docker/run/docker.sock cannot be bind-mounted into the ryuk
    reaper ("mkdir /host_mnt/... operation not supported"); /var/run/docker.sock is a
    symlink to it that the VM accepts. Only override when nothing else is configured.
    """
    if (
        not os.environ.get("TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE")
        and not os.environ.get("DOCKER_HOST")
        and Path("/var/run/docker.sock").exists()
    ):
        os.environ["TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE"] = "/var/run/docker.sock"


OPT_IN = {
    "docker_build": ("PEYTO_TEST_DOCKER_BUILD", "build and push images"),
    "docker_executor": ("PEYTO_TEST_DOCKER_EXECUTOR", "run model containers"),
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Image builds and model containers are slow: opt in with the variable of their marker."""
    for marker, (variable, what) in OPT_IN.items():
        if os.environ.get(variable) == "1":
            continue
        skip = pytest.mark.skip(reason=f"set {variable}=1 to {what}")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def _docker_socket() -> None:
    """Every integration test, including ones that start their own container."""
    _mountable_docker_socket()


@pytest.fixture(scope="session")
def postgres_container() -> Iterator[PostgresContainer]:
    container = PostgresContainer(
        "postgres:16", username="postgres", password="postgres", dbname="postgres"
    )
    container.with_env("POSTGRES_HOST_AUTH_METHOD", "trust")
    with container:
        yield container


@pytest.fixture(scope="session")
def migrated_db(postgres_container: PostgresContainer) -> Iterator[None]:
    """Create forecast_app and apply db/migrations/*.sql in sorted order, one transaction each."""
    with _connect(postgres_container, "postgres", "postgres") as conn:
        conn.execute(f"CREATE DATABASE {APP_DB}")
    with _connect(postgres_container, "postgres", APP_DB, autocommit=False) as conn:
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            with conn.transaction():
                conn.execute(path.read_text(encoding="utf-8"))
    yield


@pytest.fixture
def db(
    postgres_container: PostgresContainer, migrated_db: None
) -> Iterator[dict[str, psycopg.Connection[Any]]]:
    """Per-role autocommit connections to forecast_app, with empty queue tables."""
    conns: dict[str, psycopg.Connection[Any]] = {}
    try:
        for key, user in ROLE_USERS.items():
            conns[key] = _connect(postgres_container, user, APP_DB)
        conns["super"].execute("TRUNCATE core.runs, core.jobs, core.chains CASCADE")
        yield conns
    finally:
        for conn in conns.values():
            conn.close()


@pytest.fixture
def connect_as(
    postgres_container: PostgresContainer, migrated_db: None
) -> Iterator[Callable[..., psycopg.Connection[Any]]]:
    """Factory: ``connect_as("monitor_role")`` opens an autocommit connection to forecast_app
    as that cluster role; every connection it opened is closed at teardown. For code under test
    that wants its own connections, pass ``lambda: connect_as("monitor_role")``."""
    opened: list[psycopg.Connection[Any]] = []

    def connect(role: str, *, autocommit: bool = True) -> psycopg.Connection[Any]:
        conn = _connect(postgres_container, role, APP_DB, autocommit=autocommit)
        opened.append(conn)
        return conn

    yield connect
    for conn in opened:
        conn.close()


def _insert_job(conn: psycopg.Connection[Any], **overrides: Any) -> UUID:
    """Insert a minimal valid core.jobs row (connect as api_role) and return its id.

    Defaults: kind='predict', queue='inference', spec_name='test_spec', origin=now,
    idempotency_key=gen_random_uuid()::text (unique per call). Any column can be overridden.
    """
    values: dict[str, Any] = {
        "kind": "predict",
        "queue": "inference",
        "spec_name": "test_spec",
        "origin": datetime.now(UTC),
        **overrides,
    }
    columns = ", ".join(values)
    placeholders = ", ".join(["%s"] * len(values))
    if "idempotency_key" not in values:
        columns += ", idempotency_key"
        placeholders += ", gen_random_uuid()::text"
    row = conn.execute(
        f"INSERT INTO core.jobs ({columns}) VALUES ({placeholders}) RETURNING id",
        tuple(values.values()),
    ).fetchone()
    assert row is not None
    return row[0]


@pytest.fixture
def insert_job() -> Callable[..., UUID]:
    """Test helper: insert_job(conn, **overrides) -> job id (see _insert_job)."""
    return _insert_job


FEATURES_DIR = Path(__file__).resolve().parents[2] / "db" / "features"
FEATURES_DB = "peyto_features"


@pytest.fixture(scope="session")
def features_db(postgres_container: PostgresContainer) -> Iterator[str]:
    """Create peyto_features in the shared container and apply db/features/*.sql."""
    with _connect(postgres_container, "postgres", "postgres") as conn:
        conn.execute(f"CREATE DATABASE {FEATURES_DB}")
    with _connect(postgres_container, "postgres", FEATURES_DB, autocommit=False) as conn:
        for path in sorted(FEATURES_DIR.glob("*.sql")):
            with conn.transaction():
                conn.execute(path.read_text(encoding="utf-8"))
    yield FEATURES_DB


@pytest.fixture
def features_conns(
    postgres_container: PostgresContainer, features_db: str
) -> Iterator[dict[str, psycopg.Connection[Any]]]:
    """Autocommit connections to the feature DB as reader, loader and superuser."""
    users = {"reader": "feature_reader", "loader": "feature_loader", "super": "postgres"}
    conns = {k: _connect(postgres_container, u, features_db) for k, u in users.items()}
    try:
        yield conns
    finally:
        for conn in conns.values():
            conn.close()


@pytest.fixture(scope="session")
def feast_dsn(postgres_container: PostgresContainer, features_db: str) -> Any:
    """DsnParts for the `feast` role (trust auth, so no password)."""
    from peyto.feast_repo.config import DsnParts

    return DsnParts(
        host=postgres_container.get_container_host_ip(),
        port=int(postgres_container.get_exposed_port(5432)),
        database=features_db,
        user="feast",
    )


@pytest.fixture(scope="session")
def feast_store(feast_dsn: Any) -> Any:
    """A FeatureStore with the peyto repo applied.

    Session scoped: FeatureStore.teardown() leaves feature_view_version_history behind, so a
    later re-apply of the same view would hit a unique-key violation.
    """
    from feast import FeatureStore

    from peyto.feast_repo import apply_repo
    from peyto.feast_repo.config import repo_config
    from peyto.feast_repo.grants import grant_worker_writes

    store = FeatureStore(config=repo_config(feast_dsn))
    apply_repo(store)
    with psycopg.connect(**feast_dsn.connect_kwargs(), autocommit=True) as conn:
        grant_worker_writes(conn)
    return store


@pytest.fixture
def feast_source_for(feast_store: Any, feast_dsn: Any, features_db: str) -> Callable[..., Any]:
    """Factory: ``feast_source_for(role, store=None)`` is a FeastFeatureSource reading as ``role``.

    The offline-store connection logs in as ``role`` (trust auth); ``store`` defaults to the
    session's applied ``feast_store``.
    """
    from dataclasses import replace

    from peyto.features.feast import FeastFeatureSource

    def build(role: str, store: Any = None) -> Any:
        kwargs = replace(feast_dsn, user=role).connect_kwargs()

        def connect() -> psycopg.Connection[Any]:
            return psycopg.connect(**kwargs, autocommit=True)

        return FeastFeatureSource(store if store is not None else feast_store, connect)

    return build


@pytest.fixture
def lineage_dir(tmp_path: Path) -> Path:
    """Where a test's ``FileEmitter`` writes its events (see ``api_job_support.lineage_events``)."""
    return tmp_path / "lineage"
