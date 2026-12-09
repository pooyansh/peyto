"""peyto-migrate --set-passwords against a throwaway Postgres."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from testcontainers.community.postgres import PostgresContainer

from peyto.migrate import main, scram_verifier

pytestmark = pytest.mark.integration

REPO_DB = Path(__file__).resolve().parents[2] / "db"
TRICKY = "p'w\"d" + chr(92) + ";--x"


@pytest.fixture
def env_db(postgres_container: PostgresContainer) -> Iterator[tuple[str, str]]:
    """A fresh database and a suffix for the names of its two throwaway roles."""
    suffix = uuid.uuid4().hex[:8]
    name = f"pw_{suffix}"
    host = postgres_container.get_container_host_ip()
    port = int(postgres_container.get_exposed_port(5432))
    base = f"host={host} port={port} user=postgres"
    with psycopg.connect(f"{base} dbname=postgres", autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
        for role in ("a", "b"):
            conn.execute(f'CREATE ROLE "pwt_{role}_{suffix}" LOGIN')
    try:
        yield f"{base} dbname={name}", suffix
    finally:
        with psycopg.connect(f"{base} dbname=postgres", autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            for role in ("a", "b"):
                conn.execute(f'DROP ROLE IF EXISTS "pwt_{role}_{suffix}"')


def _stored(dsn: str, role: str) -> str | None:
    with psycopg.connect(dsn) as conn:
        row = conn.execute("SELECT rolpassword FROM pg_authid WHERE rolname = %s", (role,))
        found = row.fetchone()
    assert found is not None
    return found[0]


def _parse(verifier: str | None) -> tuple[int, bytes, bytes, bytes]:
    """(iterations, salt, stored_key, server_key) of a ``SCRAM-SHA-256$...`` verifier."""
    assert verifier is not None and verifier.startswith("SCRAM-SHA-256$4096:")
    head, keys = verifier.removeprefix("SCRAM-SHA-256$").split("$")
    iterations, salt = head.split(":")
    stored, server = keys.split(":")
    return (
        int(iterations),
        base64.b64decode(salt),
        base64.b64decode(stored),
        base64.b64decode(server),
    )


def _verifies(verifier: str | None, password: str) -> bool:
    """Recompute StoredKey/ServerKey from the salt in ``verifier`` (RFC 5802, SASLprep skipped)."""
    iterations, salt, stored, server = _parse(verifier)
    salted = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    client_key = hmac.new(salted, b"Client Key", "sha256").digest()
    server_key = hmac.new(salted, b"Server Key", "sha256").digest()
    return hashlib.sha256(client_key).digest() == stored and server_key == server


def _args(dsn: str, *roles: str) -> list[str]:
    return ["--dsn", dsn, "--dir", str(REPO_DB / "migrations"), "--set-passwords", *roles]


def test_passwords_are_set_from_the_environment_with_safe_quoting(
    env_db: tuple[str, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dsn, suffix = env_db
    a, b = f"pwt_a_{suffix}", f"pwt_b_{suffix}"
    monkeypatch.setenv(f"PEYTO_ROLE_PASSWORD_{a.upper()}", TRICKY)
    monkeypatch.setenv(f"PEYTO_ROLE_PASSWORD_{b.upper()}", "second")
    assert main(_args(dsn, a, b)) == 0
    assert _verifies(_stored(dsn, a), TRICKY) and _verifies(_stored(dsn, b), "second")
    assert not _verifies(_stored(dsn, b), TRICKY)
    out = capsys.readouterr()
    assert TRICKY not in out.out + out.err and "second" not in out.out + out.err


def test_password_can_come_from_a_file(
    env_db: tuple[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dsn, suffix = env_db
    a = f"pwt_a_{suffix}"
    (tmp_path / "pw").write_text("from-file\n")
    monkeypatch.setenv(f"PEYTO_ROLE_PASSWORD_{a.upper()}_FILE", str(tmp_path / "pw"))
    try:
        assert main(_args(dsn, a)) == 0  # main resolves PEYTO_ROLE_PASSWORD_*_FILE itself
    finally:
        os.environ.pop(f"PEYTO_ROLE_PASSWORD_{a.upper()}", None)
    assert _verifies(_stored(dsn, a), "from-file")


def test_our_verifier_is_what_postgres_computes_for_the_same_salt(
    env_db: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cross-check against the server: it hashes ``p`` itself, we recompute with its salt."""
    dsn, suffix = env_db
    a, b = f"pwt_a_{suffix}", f"pwt_b_{suffix}"
    monkeypatch.setenv(f"PEYTO_ROLE_PASSWORD_{a.upper()}", TRICKY)
    assert main(_args(dsn, a)) == 0
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("SET password_encryption = 'scram-sha-256'")
        conn.execute(
            sql.SQL("ALTER ROLE {} PASSWORD {}").format(sql.Identifier(b), sql.Literal(TRICKY))
        )
    ours, theirs = _parse(_stored(dsn, a)), _parse(_stored(dsn, b))
    assert ours[1] != theirs[1] and len(ours[1]) == 16
    assert _verifies(_stored(dsn, b), TRICKY) and _verifies(_stored(dsn, a), TRICKY)
    assert scram_verifier(TRICKY, salt=theirs[1]) == _stored(dsn, b)


def test_a_missing_variable_exits_2_naming_role_and_variable_and_changes_nothing(
    env_db: tuple[str, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dsn, suffix = env_db
    a, b = f"pwt_a_{suffix}", f"pwt_b_{suffix}"
    monkeypatch.setenv(f"PEYTO_ROLE_PASSWORD_{a.upper()}", "x")
    monkeypatch.delenv(f"PEYTO_ROLE_PASSWORD_{b.upper()}", raising=False)
    assert main(_args(dsn, a, b)) == 2
    err = capsys.readouterr().err
    assert b in err and f"PEYTO_ROLE_PASSWORD_{b.upper()}" in err
    assert _stored(dsn, a) is None


def test_an_unknown_role_exits_2_and_rolls_back(
    env_db: tuple[str, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dsn, suffix = env_db
    a = f"pwt_a_{suffix}"
    monkeypatch.setenv(f"PEYTO_ROLE_PASSWORD_{a.upper()}", "x")
    monkeypatch.setenv("PEYTO_ROLE_PASSWORD_NO_SUCH_ROLE", "secret-value")
    assert main(_args(dsn, a, "no_such_role")) == 2
    err = capsys.readouterr().err
    assert "no_such_role" in err and "secret-value" not in err
    assert _stored(dsn, a) is None


def test_mlflow_role_exists_with_login_and_owns_the_mlflow_database(
    postgres_container: PostgresContainer, migrated_db: None
) -> None:
    host = postgres_container.get_container_host_ip()
    port = int(postgres_container.get_exposed_port(5432))
    base = f"host={host} port={port} user=postgres"
    migration = next((REPO_DB / "migrations").glob("*mlflow_role.sql")).read_text()
    with psycopg.connect(f"{base} dbname=postgres", autocommit=True) as conn:
        conn.execute("CREATE DATABASE mlflow")
    try:
        with psycopg.connect(f"{base} dbname=forecast_app", autocommit=True) as conn:
            conn.execute(migration)  # idempotent: runs again now that the database exists
            login = conn.execute(
                "SELECT rolcanlogin, rolsuper FROM pg_roles WHERE rolname = 'mlflow_role'"
            ).fetchone()
            owner = conn.execute(
                "SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname = 'mlflow'"
            ).fetchone()
        assert login == (True, False) and owner == ("mlflow_role",)
        with psycopg.connect(f"{base.replace('postgres', 'mlflow_role', 1)} dbname=mlflow") as c:
            c.execute("CREATE TABLE t (i int)")  # MLflow creates its own tables
    finally:
        with psycopg.connect(f"{base} dbname=postgres", autocommit=True) as conn:
            conn.execute("DROP DATABASE IF EXISTS mlflow WITH (FORCE)")
