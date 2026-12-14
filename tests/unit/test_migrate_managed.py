"""peyto-migrate --managed: the statements that prepare a server whose admin is not a superuser."""

from __future__ import annotations

import contextlib
import re
import types
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg import sql

from peyto import migrate

REPO_DB = Path(__file__).resolve().parents[2] / "db"


class Result:
    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self._row = row

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._row


class RecordingConn:
    """Records executed statements; ``existing`` names the roles and databases already there."""

    def __init__(
        self,
        existing: set[str] | None = None,
        version: str = "160004",
        duplicates: tuple[type[Exception], ...] = (),
    ) -> None:
        self.existing = existing or set()
        self.version = version
        self.duplicates = duplicates
        self.statements: list[str] = []

    def execute(self, query: Any, params: tuple[str, ...] | None = None) -> Result:
        text = query.as_string() if isinstance(query, sql.Composable) else str(query)
        self.statements.append(text)
        if text == "SHOW server_version_num":
            return Result((self.version,))
        if self.duplicates and text.startswith("CREATE"):
            raise self.duplicates[0]("already exists")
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
        'CREATE ROLE "monitor_role" LOGIN',
        'CREATE ROLE "monitor_owner" NOLOGIN',
        'CREATE ROLE "mlflow_role" LOGIN',
        'CREATE DATABASE "mlflow"',
    ]
    grants = [s for s in conn.statements if s.startswith("GRANT")]
    assert grants[0] == 'GRANT "queue_owner" TO CURRENT_USER WITH INHERIT TRUE, SET TRUE'
    assert len(grants) == 5


def test_features_alias_creates_feast_only() -> None:
    conn = RecordingConn()
    migrate.managed_bootstrap(conn, "features")  # type: ignore[arg-type]
    created = [s for s in conn.statements if s.startswith("CREATE")]
    assert created == ['CREATE ROLE "feast" LOGIN']


def test_a_second_run_creates_nothing_but_still_grants_membership() -> None:
    conn = RecordingConn(
        {
            "queue_owner",
            "forecast_publisher",
            "monitor_role",
            "monitor_owner",
            "mlflow_role",
            "mlflow",
        }
    )
    migrate.managed_bootstrap(conn, "migrations")  # type: ignore[arg-type]
    assert not [s for s in conn.statements if s.startswith("CREATE")]
    assert len([s for s in conn.statements if s.startswith("GRANT")]) == 5


def test_an_unknown_alias_is_refused_naming_the_known_ones() -> None:
    conn = RecordingConn()
    with pytest.raises(migrate.ManagedBootstrapError, match="migrations, features"):
        migrate.managed_bootstrap(conn, "other")  # type: ignore[arg-type]
    assert conn.statements == []


def test_every_owner_role_of_the_migrations_is_covered() -> None:
    """Parses OWNER TO and FOR ROLE targets, so a new migration cannot drift past --managed."""
    covered = {
        "migrations": set(migrate.MANAGED_ROLES["migrations"]),
        "features": set(migrate.MANAGED_ROLES["features"]),
    }
    pattern = re.compile(r"(?:OWNER\s+TO|FOR\s+ROLE)\s+([a-z_][a-z0-9_]*)", re.IGNORECASE)
    for alias, roles in covered.items():
        found = set()
        for path in (REPO_DB / alias).glob("*.sql"):
            found |= {m.lower() for m in pattern.findall(path.read_text(encoding="utf-8"))}
        assert found, alias
        assert found <= roles, f"{alias}: {sorted(found - roles)} not in MANAGED_ROLES"


def test_the_bootstrap_runs_under_the_advisory_lock() -> None:
    conn = RecordingConn()
    migrate.managed_bootstrap(conn, "features")  # type: ignore[arg-type]
    assert conn.statements[0].startswith("SELECT pg_advisory_lock")
    assert conn.statements[-1].startswith("SELECT pg_advisory_unlock")
    assert "SHOW server_version_num" in conn.statements[:2]


def test_the_lock_is_released_when_a_statement_fails() -> None:
    conn = RecordingConn(version="150000")
    with pytest.raises(migrate.ManagedBootstrapError):
        migrate.managed_bootstrap(conn, "features")  # type: ignore[arg-type]
    assert conn.statements[-1].startswith("SELECT pg_advisory_unlock")


def test_a_server_older_than_16_is_refused_with_the_required_version() -> None:
    conn = RecordingConn(version="150012")
    with pytest.raises(migrate.ManagedBootstrapError, match="PostgreSQL 16"):
        migrate.managed_bootstrap(conn, "migrations")  # type: ignore[arg-type]
    assert not [s for s in conn.statements if s.startswith(("CREATE", "GRANT"))]


@pytest.mark.parametrize(
    "error", [psycopg.errors.DuplicateObject, psycopg.errors.DuplicateDatabase]
)
def test_a_concurrent_create_that_already_happened_is_done(error: type[Exception]) -> None:
    conn = RecordingConn(duplicates=(error,))
    migrate.managed_bootstrap(conn, "migrations")  # type: ignore[arg-type]
    assert len([s for s in conn.statements if s.startswith("GRANT")]) == 5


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

    def fake_apply(conn: object, directory: object, owners: tuple[str, ...] = ()) -> int:
        order.append("apply")
        assert owners == tuple(migrate.MANAGED_ROLES["migrations"])  # lent CREATE per file
        return 0

    monkeypatch.setattr(migrate, "apply_directory", fake_apply)
    assert migrate.main(["--dsn", "host=x", "--dir", "db/migrations", "--managed"]) == 0
    assert order == ["migrations", "apply"]


def test_without_the_flag_nothing_is_prepared(monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []
    monkeypatch.setattr(psycopg, "connect", lambda dsn, **_: RecordingConn())
    monkeypatch.setattr(
        migrate,
        "managed_bootstrap",
        lambda conn, alias: order.append(alias),
    )
    monkeypatch.setattr(migrate, "apply_directory", lambda conn, directory, owners=(): 0)
    assert migrate.main(["--dsn", "host=x", "--dir", "migrations"]) == 0
    assert order == []


@pytest.fixture
def seen_alias(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(psycopg, "connect", lambda dsn, **_: RecordingConn())
    monkeypatch.setattr(migrate, "managed_bootstrap", lambda conn, alias: seen.append(alias))
    monkeypatch.setattr(migrate, "apply_directory", lambda conn, directory, owners=(): 0)
    return seen


def test_the_alias_comes_from_the_resolved_absolute_directory(
    tmp_path: Path, seen_alias: list[str]
) -> None:
    folder = tmp_path / "app" / "db" / "migrations"
    folder.mkdir(parents=True)
    assert migrate.main(["--dsn", "host=x", "--dir", str(folder), "--managed"]) == 0
    assert seen_alias == ["migrations"]


def test_the_alias_comes_from_a_relative_directory(
    tmp_path: Path, seen_alias: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "db" / "features").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert migrate.main(["--dsn", "host=x", "--dir", "./db/features", "--managed"]) == 0
    assert seen_alias == ["features"]


def test_managed_with_an_unknown_directory_exits_2_naming_the_known_ones(
    tmp_path: Path, seen_alias: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "custom").mkdir()
    assert migrate.main(["--dsn", "host=x", "--dir", str(tmp_path / "custom"), "--managed"]) == 2
    assert "migrations, features" in capsys.readouterr().err
    assert seen_alias == []


def test_an_old_server_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(psycopg, "connect", lambda dsn, **_: RecordingConn(version="150000"))
    assert migrate.main(["--dsn", "host=x", "--dir", "migrations", "--managed"]) == 2
    assert "PostgreSQL 16" in capsys.readouterr().err


class ApplyConn:
    """Records what ``apply_directory`` runs; ``missing`` is what the CREATE probe finds."""

    def __init__(self, missing: list[tuple[str, str]]) -> None:
        self.missing = missing
        self.statements: list[str] = []

    def transaction(self) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    def execute(self, query: Any, params: Any = None) -> Any:
        text = (
            query.decode()
            if isinstance(query, bytes)
            else (query.as_string() if isinstance(query, sql.Composable) else str(query))
        )
        self.statements.append(text.strip().split("\n")[0][:60])
        rows = self.missing if "pg_namespace" in text else []
        return types.SimpleNamespace(fetchall=lambda: rows, fetchone=lambda: None)


def _one_file(tmp_path: Path) -> Path:
    (tmp_path / "030_x.sql").write_text("ALTER FUNCTION core.f() OWNER TO forecast_publisher;\n")
    return tmp_path


def test_managed_apply_lends_create_on_a_schema_to_an_owner_for_one_file(tmp_path: Path) -> None:
    # ALTER ... OWNER TO needs CREATE on the schema for the new owner unless the caller is a
    # superuser, so the grant is lent inside the file's transaction and taken back at its end.
    conn = ApplyConn([("core", "forecast_publisher")])
    assert migrate.apply_directory(conn, _one_file(tmp_path), owners=("forecast_publisher",)) == 0  # type: ignore[arg-type]
    grant = next(i for i, s in enumerate(conn.statements) if s.startswith("GRANT CREATE ON SCHEMA"))
    file = next(i for i, s in enumerate(conn.statements) if s.startswith("ALTER FUNCTION"))
    revoke = next(
        i for i, s in enumerate(conn.statements) if s.startswith("REVOKE CREATE ON SCHEMA")
    )
    insert = next(i for i, s in enumerate(conn.statements) if s.startswith("INSERT INTO public"))
    assert grant < file < revoke < insert


def test_apply_without_owners_touches_no_privilege(tmp_path: Path) -> None:
    conn = ApplyConn([("core", "forecast_publisher")])
    assert migrate.apply_directory(conn, _one_file(tmp_path)) == 0  # type: ignore[arg-type]
    assert not [s for s in conn.statements if s.startswith(("GRANT", "REVOKE"))]
    assert not any("pg_namespace" in s for s in conn.statements)
