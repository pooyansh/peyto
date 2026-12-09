"""Operator commands for API keys: ``bootstrap-key`` (and ``rotate-key``).

They run on the host or in a one-shot container with a database DSN, not through the HTTP API.
Messages name the variable, never the key.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any

import psycopg

from peyto.api.deps import connect, hash_key
from peyto.timegrid import parse_duration

__all__ = ["EXIT_BAD_CONFIG", "KEY_FORMAT", "bootstrap_key", "valid_key"]

EXIT_BAD_CONFIG = 2
KEY_ENV = "PEYTO_BOOTSTRAP_KEY"
KEY_FORMAT = re.compile(r"pk_[0-9a-f]{64}")  # what core.create_api_key issues


def valid_key(key: str) -> bool:
    """True when ``key`` has the shape of an issued key: ``pk_`` plus 64 lowercase hex digits."""
    return KEY_FORMAT.fullmatch(key) is not None


def _fail(message: str) -> SystemExit:
    print(f"peyto-api: {message}", file=sys.stderr)
    return SystemExit(EXIT_BAD_CONFIG)


def bootstrap_key(dsn: str, principal: str, roles: list[str]) -> bool:
    """Register the key in ``$PEYTO_BOOTSTRAP_KEY`` for ``principal``.

    Returns:
        True if the key was stored, False if it was already stored the same way.

    Raises:
        SystemExit: Code 2 for a missing or malformed key, a conflicting stored key, or a
            database that cannot be reached.
    """
    key = os.environ.get(KEY_ENV, "")
    if not key:
        raise _fail(f"{KEY_ENV} is not set")
    if not valid_key(key):
        raise _fail(f"{KEY_ENV} must be 'pk_' followed by 64 lowercase hex digits")
    try:
        with connect(dsn) as conn:
            created = _register(conn, hash_key(key).hex(), principal, roles)
    except psycopg.errors.UniqueViolation as exc:
        raise _fail(f"the key in {KEY_ENV} is already registered differently or revoked") from exc
    except psycopg.Error as exc:
        raise _fail(f"cannot register the key: {type(exc).__name__}") from exc
    return created


def _register(conn: psycopg.Connection[Any], digest: str, principal: str, roles: list[str]) -> bool:
    row = conn.execute(
        "SELECT core.register_api_key(%s, %s, %s)", (digest, principal, roles)
    ).fetchone()
    conn.commit()
    assert row is not None
    return bool(row[0])


def rotate_key(dsn: str, principal: str, grace: str) -> str:
    """Issue a new key for ``principal`` and let its other active keys expire after ``grace``.

    Returns:
        The new plaintext key (shown once by the caller).

    Raises:
        SystemExit: Code 2 for a bad grace, a principal without an active key, or a database
            that cannot be reached.
    """
    try:
        delta = parse_duration(grace)
    except ValueError as exc:
        raise _fail(f"--grace: {exc}") from exc
    try:
        with connect(dsn) as conn:
            row = conn.execute("SELECT core.rotate_api_key(%s, %s)", (principal, delta)).fetchone()
            conn.commit()
    except psycopg.errors.NoDataFound as exc:
        raise _fail(f"principal {principal!r} has no active key to rotate") from exc
    except psycopg.Error as exc:
        raise _fail(f"cannot rotate the key: {type(exc).__name__}") from exc
    assert row is not None
    key: str = row[0]
    return key
