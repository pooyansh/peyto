"""peyto-migrate: apply SQL migration files in order, tracked by name and sha256.

``peyto-migrate --dsn DSN --dir migrations|features|PATH``. Each file runs in its own
transaction; a file that was already applied but whose content changed aborts with exit 3.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import hmac
import os
import re
import secrets
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from peyto.config.secrets import resolve_or_exit

__all__ = [
    "EXIT_BAD_CONFIG",
    "EXIT_CHECKSUM",
    "EXIT_FAILED",
    "ManagedBootstrapError",
    "main",
    "managed_bootstrap",
    "resolve_dir",
    "scram_verifier",
]

EXIT_FAILED = 1
EXIT_BAD_CONFIG = 2
EXIT_CHECKSUM = 3
ALIASES = ("migrations", "features")
DSN_ENV_BY_ALIAS = {
    "migrations": "PEYTO_MIGRATE_APP_DSN",
    "features": "PEYTO_MIGRATE_FEATURES_DSN",
}
ROLE_NAME = re.compile(r"[a-z_][a-z0-9_]*")
LOCK_KEY = 0x7065_7974  # advisory lock: concurrent migrators on one database serialize

TRACKING_DDL = """
CREATE TABLE IF NOT EXISTS public.peyto_schema_migrations (
  name       text PRIMARY KEY,
  sha256     text NOT NULL,
  applied_at timestamptz NOT NULL DEFAULT now()
)
"""


def _db_roots() -> list[Path]:
    """Installed package data first, then the repository's ``db/`` when running from source."""
    return [Path(__file__).resolve().parent / "_db", Path(__file__).resolve().parents[2] / "db"]


def resolve_dir(value: str) -> Path:
    """Resolve ``--dir``: an existing path, or ``migrations``/``features`` (optionally ``db/``-
    prefixed) looked up in the packaged ``peyto/_db`` and then the source tree's ``db/``.

    Raises:
        FileNotFoundError: If nothing matches.
    """
    direct = Path(value)
    if direct.is_dir():
        return direct
    alias = value.removeprefix("db/").strip("/")
    if alias in ALIASES:
        for root in _db_roots():
            if (root / alias).is_dir():
                return root / alias
    raise FileNotFoundError(f"migration directory not found: {value}")


# Roles the migrations hand ownership to (ALTER ... OWNER TO, ALTER DEFAULT PRIVILEGES FOR ROLE,
# SECURITY DEFINER functions). A non-superuser admin may only do that for roles it is a member
# of, so --managed creates them first, with the attributes of the migration that would create
# them, and grants the admin membership. On PostgreSQL 16 the creator of a role holds ADMIN
# OPTION on it, which allows the self-grant. The membership also lets the admin run
# core.register_api_key (owned by queue_owner, EXECUTE granted to nobody else).
# Covers every OWNER TO and FOR ROLE target in db/migrations and db/features: queue_owner,
# forecast_publisher, monitor_role (100), monitor_owner (170) and mlflow_role (110), and feast
# (features 010-015).
# A unit test parses the migrations, so a new owner role cannot be forgotten.
MANAGED_ROLES: dict[str, dict[str, str]] = {
    "migrations": {
        "queue_owner": "NOLOGIN",
        "forecast_publisher": "NOLOGIN",
        "monitor_role": "LOGIN",
        "monitor_owner": "NOLOGIN",
        "mlflow_role": "LOGIN",
    },
    "features": {"feast": "LOGIN"},
}
# deploy/postgres-init.sql creates the mlflow database on the local stack.
MANAGED_DATABASES: dict[str, tuple[str, ...]] = {"migrations": ("mlflow",), "features": ()}


MIN_MANAGED_VERSION = 160000  # GRANT ... WITH INHERIT TRUE, SET TRUE is PostgreSQL 16 syntax
_ALREADY_THERE = (psycopg.errors.DuplicateObject, psycopg.errors.DuplicateDatabase)


class ManagedBootstrapError(RuntimeError):
    """The server cannot be prepared for ``--managed``; the message says why."""


def _create(conn: psycopg.Connection[Any], statement: sql.Composed) -> None:
    """Run a CREATE; a concurrent migrator that got there first counts as done."""
    with contextlib.suppress(*_ALREADY_THERE):  # autocommit: nothing to roll back
        conn.execute(statement)


def managed_bootstrap(conn: psycopg.Connection[Any], alias: str) -> None:
    """Prepare a managed server (RDS and alike) for ``alias``'s migrations. Idempotent.

    Holds the migration advisory lock, so two migrators cannot race on the same objects.

    Args:
        conn: Autocommit connection of the admin (``CREATE DATABASE`` cannot run in a
            transaction).
        alias: ``migrations`` or ``features``.

    Raises:
        ManagedBootstrapError: Unknown alias, or a server older than PostgreSQL 16.
    """
    if alias not in MANAGED_ROLES:
        raise ManagedBootstrapError(f"--managed supports: {', '.join(MANAGED_ROLES)}")
    conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_KEY,))
    try:
        _check_version(conn)
        _prepare(conn, alias)
    finally:
        conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_KEY,))


def _check_version(conn: psycopg.Connection[Any]) -> None:
    row = conn.execute("SHOW server_version_num").fetchone()
    version = int(row[0]) if row else 0
    if version < MIN_MANAGED_VERSION:
        raise ManagedBootstrapError(
            "--managed needs PostgreSQL 16 or later (GRANT ... WITH INHERIT, SET)"
        )


def _prepare(conn: psycopg.Connection[Any], alias: str) -> None:
    for role, login in MANAGED_ROLES[alias].items():
        if conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone() is None:
            _create(conn, sql.SQL("CREATE ROLE {} {}").format(sql.Identifier(role), sql.SQL(login)))
        conn.execute(
            sql.SQL("GRANT {} TO CURRENT_USER WITH INHERIT TRUE, SET TRUE").format(
                sql.Identifier(role)
            )
        )
    for database in MANAGED_DATABASES[alias]:
        found = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (database,)).fetchone()
        if found is None:
            _create(conn, sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_MISSING_CREATE = """
SELECT n.nspname, o.rolname
FROM pg_namespace n CROSS JOIN pg_roles o
WHERE o.rolname = ANY(%s)
  AND n.nspname NOT LIKE 'pg\\_%%' AND n.nspname NOT IN ('information_schema', 'public')
  AND pg_has_role(current_user, n.nspowner, 'USAGE')
  AND NOT has_schema_privilege(o.oid, n.oid, 'CREATE')
ORDER BY 1, 2
"""


def _lend_create(conn: psycopg.Connection[Any], owners: Sequence[str]) -> list[tuple[str, str]]:
    """Give each owner role CREATE on the schemas the admin controls, where it has none.

    ``ALTER ... OWNER TO`` needs the new owner to hold CREATE on the object's schema unless the
    caller is a superuser, and a managed admin is not. The caller revokes the grants it got back
    in the same transaction, so no owner keeps a privilege a superuser migration would not give.
    """
    rows = conn.execute(_MISSING_CREATE, (list(owners),)).fetchall()
    lent = [(str(schema), str(role)) for schema, role in rows]
    for schema, role in lent:
        conn.execute(
            sql.SQL("GRANT CREATE ON SCHEMA {} TO {}").format(
                sql.Identifier(schema), sql.Identifier(role)
            )
        )
    return lent


def _take_back_create(conn: psycopg.Connection[Any], lent: Sequence[tuple[str, str]]) -> None:
    for schema, role in lent:
        conn.execute(
            sql.SQL("REVOKE CREATE ON SCHEMA {} FROM {}").format(
                sql.Identifier(schema), sql.Identifier(role)
            )
        )


def apply_directory(
    conn: psycopg.Connection[Any], directory: Path, owners: Sequence[str] = ()
) -> int:
    """Apply unapplied ``*.sql`` files in sorted order.

    Args:
        conn: Autocommit connection.
        directory: Folder of migrations.
        owners: ``--managed`` only. Owner roles that get CREATE on the schemas for the length of
            each file (see ``_lend_create``); empty for a superuser migration, which needs none.

    Returns:
        0 on success, ``EXIT_CHECKSUM`` if an applied file changed (nothing further is applied).
    """
    files = sorted(directory.glob("*.sql"))
    conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_KEY,))
    try:
        conn.execute(TRACKING_DDL)  # under the lock: concurrent CREATE IF NOT EXISTS can collide
        applied = dict(
            conn.execute("SELECT name, sha256 FROM public.peyto_schema_migrations").fetchall()
        )
        digests = {path: _sha256(path) for path in files}
        for path in files:
            if path.name in applied and applied[path.name] != digests[path]:
                print(f"peyto-migrate: {path.name} changed after being applied", file=sys.stderr)
                return EXIT_CHECKSUM
        for path in files:
            if path.name in applied:
                continue
            with conn.transaction():
                lent = _lend_create(conn, owners) if owners else []
                conn.execute(path.read_text(encoding="utf-8").encode())
                _take_back_create(conn, lent)
                conn.execute(
                    "INSERT INTO public.peyto_schema_migrations (name, sha256) VALUES (%s, %s)",
                    (path.name, digests[path]),
                )
            print(f"peyto-migrate: applied {path.name}")
    finally:
        conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_KEY,))
    return 0


def password_var(role: str) -> str:
    """Name of the variable holding the password of ``role``."""
    return f"PEYTO_ROLE_PASSWORD_{role.upper()}"


def read_passwords(roles: list[str]) -> dict[str, str]:
    """The password of each role from its environment variable.

    Raises:
        ValueError: A role name is malformed or its variable is missing or empty. The message
            names the role and the variable, never a value.
    """
    passwords: dict[str, str] = {}
    for role in roles:
        if not ROLE_NAME.fullmatch(role):
            raise ValueError(f"invalid role name {role!r}")
        value = os.environ.get(password_var(role))
        if not value:
            raise ValueError(f"no password for role {role}: set {password_var(role)}")
        passwords[role] = value
    return passwords


SCRAM_ITERATIONS = 4096  # PostgreSQL's default scram_iterations
SCRAM_SALT_BYTES = 16


def scram_verifier(
    password: str, *, salt: bytes | None = None, iterations: int = SCRAM_ITERATIONS
) -> str:
    """The ``SCRAM-SHA-256$...`` verifier of ``password``; the plaintext never reaches the server.

    SASLprep normalisation is skipped: it only differs from plain UTF-8 for non-ASCII input, and
    the passwords peyto generates are ASCII.

    Args:
        password: The plaintext password.
        salt: Salt bytes; 16 random bytes when omitted (tests pass one to compare with Postgres).
        iterations: PBKDF2 iteration count.

    Returns:
        ``SCRAM-SHA-256$<iterations>:<b64 salt>$<b64 StoredKey>:<b64 ServerKey>``.
    """
    salt = secrets.token_bytes(SCRAM_SALT_BYTES) if salt is None else salt
    salted = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    client_key = hmac.new(salted, b"Client Key", "sha256").digest()
    stored_key = hashlib.sha256(client_key).digest()
    server_key = hmac.new(salted, b"Server Key", "sha256").digest()
    parts = [base64.b64encode(raw).decode("ascii") for raw in (salt, stored_key, server_key)]
    return f"SCRAM-SHA-256${iterations}:{parts[0]}${parts[1]}:{parts[2]}"


def set_passwords(conn: psycopg.Connection[Any], passwords: dict[str, str]) -> int:
    """``ALTER ROLE ... PASSWORD`` for every role in one transaction; returns an exit code.

    Sends a SCRAM-SHA-256 verifier, not the plaintext, so it cannot appear in server logs or
    ``pg_stat_activity``. Never prints a password. A role that does not exist exits 2 before
    anything changes.
    """
    found = conn.execute(
        "SELECT rolname FROM pg_roles WHERE rolname = ANY(%s)", (list(passwords),)
    ).fetchall()
    missing = sorted(set(passwords) - {row[0] for row in found})
    if missing:
        print(f"peyto-migrate: bad config: no such role: {', '.join(missing)}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    with conn.transaction():
        for role, password in passwords.items():
            stmt = sql.SQL("ALTER ROLE {} PASSWORD {}").format(
                sql.Identifier(role), sql.Literal(scram_verifier(password))
            )
            conn.execute(stmt)
    print(f"peyto-migrate: set passwords for {', '.join(passwords)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns 0 ok, 1 failed file, 2 bad config, 3 checksum mismatch."""
    resolve_or_exit()
    parser = argparse.ArgumentParser(prog="peyto-migrate", description=__doc__)
    parser.add_argument(
        "--dsn", help="database DSN; default $PEYTO_MIGRATE_APP_DSN or $PEYTO_MIGRATE_FEATURES_DSN"
    )
    parser.add_argument("--dir", required=True, dest="directory")
    parser.add_argument(
        "--set-passwords",
        nargs="+",
        metavar="ROLE",
        default=[],
        help="after migrating, ALTER ROLE each ROLE from $PEYTO_ROLE_PASSWORD_<ROLE> (also _FILE)",
    )
    parser.add_argument(
        "--managed",
        action="store_true",
        help="prepare a managed server where the admin is not a superuser (RDS, Azure, Cloud SQL)",
    )
    args = parser.parse_args(argv)
    dsn = args.dsn or os.environ.get(DSN_ENV_BY_ALIAS.get(args.directory, ""))
    if not dsn:
        parser.error("--dsn is required (or set the DSN variable for --dir migrations|features)")
    try:
        passwords = read_passwords(args.set_passwords)
    except ValueError as exc:
        print(f"peyto-migrate: bad config: {exc}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    try:
        directory = resolve_dir(args.directory)
    except FileNotFoundError as exc:
        print(f"peyto-migrate: bad config: {exc}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    if args.managed and directory.name not in MANAGED_ROLES:
        known = ", ".join(MANAGED_ROLES)
        print(
            f"peyto-migrate: bad config: --managed needs a directory named one of: {known}",
            file=sys.stderr,
        )
        return EXIT_BAD_CONFIG
    try:
        conn = psycopg.connect(dsn, autocommit=True)
    except psycopg.OperationalError as exc:
        print(f"peyto-migrate: bad config: {exc}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    try:
        with conn:
            if args.managed:
                managed_bootstrap(conn, directory.name)
            if args.managed:
                code = apply_directory(conn, directory, owners=tuple(MANAGED_ROLES[directory.name]))
            else:
                code = apply_directory(conn, directory)
            return code if code or not passwords else set_passwords(conn, passwords)
    except ManagedBootstrapError as exc:
        print(f"peyto-migrate: bad config: {exc}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    except psycopg.Error as exc:
        print(f"peyto-migrate: failed: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
