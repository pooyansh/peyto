"""peyto-migrate --managed: the statements that prepare a server whose admin is not a superuser."""

from __future__ import annotations

from typing import Any

import psycopg
import pytest
from psycopg import sql

from peyto import migrate


class Result:
    def __init__(self, row: tuple[int] | None) -> None:
        self._row = row

    def fetchone(self) -> tuple[int] | None:
        return self._row


class RecordingConn:
    """Records executed statements; ``existing`` names the roles and databases already there."""

    def __init__(self, existing: set[str] | None = None) -> None:
        self.existing = existing or set()
        self.statements: list[str] = []

    def execute(self, query: Any, params: tuple[str, ...] | None = None) -> Result:
        text = query.as_string() if isinstance(query, sql.Composable) else str(query)
        self.statements.append(text)
        if params and text.startswith("SELECT 1 FROM pg_"):
            return Result((1,) if params[0] in self.existing else None)
        return Result(None)

    def __enter__(self) -> RecordingConn:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def test_migrations_alias_creates_owner_roles_and_the_mlflow_database() -> None:
    conn = RecordingConn()
    migrate.managed_bootstrap(conn, "migrations")  # type: ignore[arg-type]
    created = [s for s in conn.statements if s.startswith("CREATE")]
    assert created == [
        'CREATE ROLE "queue_owner" NOLOGIN',
        'CREATE ROLE "forecast_publisher" NOLOGIN',
        'CREATE ROLE "mlflow_role" LOGIN',
        'CREATE DATABASE "mlflow"',
    ]
    grants = [s for s in conn.statements if s.startswith("GRANT")]
    assert grants[0] == 'GRANT "queue_owner" TO CURRENT_USER WITH INHERIT TRUE, SET TRUE'
    assert len(grants) == 3


def test_features_alias_creates_feast_only() -> None:
    conn = RecordingConn()
    migrate.managed_bootstrap(conn, "features")  # type: ignore[arg-type]
    created = [s for s in conn.statements if s.startswith("CREATE")]
    assert created == ['CREATE ROLE "feast" LOGIN']


def test_a_second_run_creates_nothing_but_still_grants_membership() -> None:
    conn = RecordingConn({"queue_owner", "forecast_publisher", "mlflow_role", "mlflow"})
    migrate.managed_bootstrap(conn, "migrations")  # type: ignore[arg-type]
    assert not [s for s in conn.statements if s.startswith("CREATE")]
    assert len([s for s in conn.statements if s.startswith("GRANT")]) == 3


def test_a_custom_directory_needs_no_bootstrap() -> None:
    conn = RecordingConn()
    migrate.managed_bootstrap(conn, "some/other/dir")  # type: ignore[arg-type]
    assert conn.statements == []


def test_the_flag_runs_the_bootstrap_before_the_migrations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    monkeypatch.setattr(psycopg, "connect", lambda dsn, **_: RecordingConn())
    monkeypatch.setattr(
        migrate,
        "managed_bootstrap",
        lambda conn, alias: order.append(alias),
    )

    def fake_apply(conn: object, directory: object) -> int:
        order.append("apply")
        return 0

    monkeypatch.setattr(migrate, "apply_directory", fake_apply)
    assert migrate.main(["--dsn", "host=x", "--dir", "db/migrations", "--managed"]) == 0
    assert order == ["db/migrations", "apply"]


def test_without_the_flag_nothing_is_prepared(monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []
    monkeypatch.setattr(psycopg, "connect", lambda dsn, **_: RecordingConn())
    monkeypatch.setattr(
        migrate,
        "managed_bootstrap",
        lambda conn, alias: order.append(alias),
    )
    monkeypatch.setattr(migrate, "apply_directory", lambda conn, directory: 0)
    assert migrate.main(["--dsn", "host=x", "--dir", "migrations"]) == 0
    assert order == []
