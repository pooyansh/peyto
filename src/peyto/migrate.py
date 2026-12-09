"""peyto-migrate: apply SQL migration files in order, tracked by name and sha256.

``peyto-migrate --dsn DSN --dir migrations|features|PATH``. Each file runs in its own
transaction; a file that was already applied but whose content changed aborts with exit 3.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import psycopg

from peyto.config.secrets import resolve_or_exit

__all__ = ["EXIT_BAD_CONFIG", "EXIT_CHECKSUM", "EXIT_FAILED", "main", "resolve_dir"]

EXIT_FAILED = 1
EXIT_BAD_CONFIG = 2
EXIT_CHECKSUM = 3
ALIASES = ("migrations", "features")
DSN_ENV_BY_ALIAS = {
    "migrations": "PEYTO_MIGRATE_APP_DSN",
    "features": "PEYTO_MIGRATE_FEATURES_DSN",
}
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_directory(conn: psycopg.Connection[Any], directory: Path) -> int:
    """Apply unapplied ``*.sql`` files in sorted order.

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
                conn.execute(path.read_text(encoding="utf-8").encode())
                conn.execute(
                    "INSERT INTO public.peyto_schema_migrations (name, sha256) VALUES (%s, %s)",
                    (path.name, digests[path]),
                )
            print(f"peyto-migrate: applied {path.name}")
    finally:
        conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_KEY,))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns 0 ok, 1 failed file, 2 bad config, 3 checksum mismatch."""
    resolve_or_exit()
    parser = argparse.ArgumentParser(prog="peyto-migrate", description=__doc__)
    parser.add_argument(
        "--dsn", help="database DSN; default $PEYTO_MIGRATE_APP_DSN or $PEYTO_MIGRATE_FEATURES_DSN"
    )
    parser.add_argument("--dir", required=True, dest="directory")
    args = parser.parse_args(argv)
    dsn = args.dsn or os.environ.get(DSN_ENV_BY_ALIAS.get(args.directory, ""))
    if not dsn:
        parser.error("--dsn is required (or set the DSN variable for --dir migrations|features)")
    try:
        directory = resolve_dir(args.directory)
        conn = psycopg.connect(dsn, autocommit=True)
    except (FileNotFoundError, psycopg.OperationalError) as exc:
        print(f"peyto-migrate: bad config: {exc}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    try:
        with conn:
            return apply_directory(conn, directory)
    except psycopg.Error as exc:
        print(f"peyto-migrate: failed: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
