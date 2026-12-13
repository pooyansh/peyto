"""Operator commands for API keys: ``bootstrap-key``, ``rotate-key``, ``revoke-key``, ``list-keys``.

They run on the host or in a one-shot container with a database DSN, not through the HTTP API.
Messages name the variable, never the key.
"""

from __future__ import annotations

import getpass
import os
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg

from peyto.api.deps import connect, hash_key
from peyto.timegrid import parse_duration

__all__ = [
    "DEFAULT_BOOTSTRAP_GRACE",
    "EXIT_BAD_CONFIG",
    "KEY_FORMAT",
    "KeyInfo",
    "bootstrap_key",
    "list_keys",
    "revoke_key",
    "rotate_key",
    "valid_key",
]

EXIT_BAD_CONFIG = 2
KEY_ENV = "PEYTO_BOOTSTRAP_KEY"
GRACE_ENV = "PEYTO_BOOTSTRAP_GRACE"
DEFAULT_BOOTSTRAP_GRACE = "24h"
KEY_ID_FORMAT = re.compile(r"[0-9a-f]{8,64}")
KEY_ID_SHOWN = 12
KEY_FORMAT = re.compile(r"pk_[0-9a-f]{64}")  # what core.create_api_key issues


def valid_key(key: str) -> bool:
    """True when ``key`` has the shape of an issued key: ``pk_`` plus 64 lowercase hex digits."""
    return KEY_FORMAT.fullmatch(key) is not None


def _fail(message: str) -> SystemExit:
    print(f"peyto-api: {message}", file=sys.stderr)
    return SystemExit(EXIT_BAD_CONFIG)


def bootstrap_key(dsn: str, principal: str, roles: list[str], grace: str | None = None) -> bool:
    """Register the key in ``$PEYTO_BOOTSTRAP_KEY`` for ``principal``.

    When the key is new, the other active bootstrap keys of ``principal`` end after ``grace``
    (default ``$PEYTO_BOOTSTRAP_GRACE`` or 24h) and each is audited. Re-running is a no-op.

    Returns:
        True if the key was stored, False if it was already stored the same way.

    Raises:
        SystemExit: Code 2 for a missing or malformed key, a conflicting stored key, or a
            database that cannot be reached.
    """
    if not roles:
        raise _fail("roles must not be empty")
    if grace:
        delta = _parse_grace(grace, "--grace")
    else:
        delta = _parse_grace(os.environ.get(GRACE_ENV) or DEFAULT_BOOTSTRAP_GRACE, GRACE_ENV)
    key = os.environ.get(KEY_ENV, "")
    if not key:
        raise _fail(f"{KEY_ENV} is not set")
    if not valid_key(key):
        raise _fail(f"{KEY_ENV} must be 'pk_' followed by 64 lowercase hex digits")
    try:
        with connect(dsn) as conn:
            created = _register(conn, hash_key(key).hex(), principal, roles, delta)
    except psycopg.errors.UniqueViolation as exc:
        if "expired" in (exc.diag.message_primary or ""):
            raise _fail(
                f"the key in {KEY_ENV} is already registered and has expired; "
                "set a new bootstrap secret (or rotate the key) and run again"
            ) from exc
        raise _fail(f"the key in {KEY_ENV} is already registered differently or revoked") from exc
    except psycopg.Error as exc:
        raise _fail(f"cannot register the key: {type(exc).__name__}") from exc
    return created


def _parse_grace(text: str, name: str) -> timedelta:
    try:
        return parse_duration(text)
    except ValueError as exc:
        raise _fail(f"{name}: {exc}") from exc


def _register(
    conn: psycopg.Connection[Any],
    digest: str,
    principal: str,
    roles: list[str],
    grace: timedelta,
) -> bool:
    row = conn.execute(
        "SELECT core.register_api_key(%s, %s, %s, %s)", (digest, principal, roles, grace)
    ).fetchone()
    conn.commit()
    assert row is not None
    return bool(row[0])


def rotate_key(
    dsn: str,
    principal: str,
    grace: str,
    expires_in: str | None = None,
    roles: list[str] | None = None,
) -> str:
    """Issue a new key for ``principal`` and let its other active keys expire after ``grace``.

    The new key keeps the lifetime of the principal's newest active key unless ``expires_in``
    is given, and takes the roles shared by the principal's active keys unless ``roles`` is given.

    Returns:
        The new plaintext key (shown once by the caller).

    Raises:
        SystemExit: Code 2 for a bad grace or expiry, empty roles, a principal without an active
            key, active keys with different roles (and no ``roles``), or an unreachable database.
    """
    try:
        delta = parse_duration(grace)
    except ValueError as exc:
        raise _fail(f"--grace: {exc}") from exc
    try:
        lifetime = parse_duration(expires_in) if expires_in is not None else None
    except ValueError as exc:
        raise _fail(f"--expires-in: {exc}") from exc
    if roles is not None and not roles:
        raise _fail("--roles must not be empty")
    try:
        with connect(dsn) as conn:
            row = conn.execute(
                "SELECT core.rotate_api_key(%s, %s, %s, %s)", (principal, delta, lifetime, roles)
            ).fetchone()
            conn.commit()
    except psycopg.errors.NoDataFound as exc:
        raise _fail(f"principal {principal!r} has no active key to rotate") from exc
    except psycopg.errors.InvalidParameterValue as exc:
        raise _fail(
            f"the active keys of principal {principal!r} have different roles; pass --roles"
        ) from exc
    except psycopg.Error as exc:
        raise _fail(f"cannot rotate the key: {type(exc).__name__}") from exc
    assert row is not None
    key: str = row[0]
    return key


def revoke_key(
    dsn: str,
    key_id: str,
    grace: str | None = None,
    at: datetime | None = None,
    force: bool = False,
) -> datetime:
    """Revoke the key whose sha256 hex starts with ``key_id``; the row and an audit event stay.

    Without ``grace`` or ``at`` the key stops working now; otherwise it ends at that time (an
    earlier end already set is kept). The last active admin key is refused unless ``force``.

    Returns:
        The moment the key stops working.

    Raises:
        SystemExit: Code 2 for a bad id, grace or time, an unknown, ambiguous or already ended
            key, the last active admin key, or an unreachable database.
    """
    if KEY_ID_FORMAT.fullmatch(key_id) is None:
        raise _fail("key id must be 8 to 64 lowercase hex digits (see list-keys)")
    if grace is not None and at is not None:
        raise _fail("use --grace or --at, not both")
    delta = None if grace is None else _parse_grace(grace, "--grace")
    if at is not None and at.tzinfo is None:
        raise _fail("--at needs a time zone, e.g. 2026-12-20T00:00:00Z")
    actor = f"cli:{getpass.getuser()}"
    try:
        with connect(dsn) as conn:
            row = conn.execute(
                "SELECT core.revoke_api_key_at(%s, %s::timestamptz, %s::interval, %s, %s)",
                (key_id, at, delta, actor, force),
            ).fetchone()
            conn.commit()
    except psycopg.errors.NoDataFound as exc:
        raise _fail(f"no key with id {key_id}") from exc
    except psycopg.errors.TooManyRows as exc:
        raise _fail(f"key id {key_id} matches more than one key; give more digits") from exc
    except psycopg.errors.ObjectNotInPrerequisiteState as exc:
        raise _fail(f"key {key_id} has already ended") from exc
    except psycopg.errors.RestrictViolation as exc:
        raise _fail(
            f"key {key_id} is the last active admin key; pass --force to revoke it"
        ) from exc
    except psycopg.Error as exc:
        raise _fail(f"cannot revoke the key: {type(exc).__name__}") from exc
    assert row is not None
    ended: datetime = row[0]
    return ended


@dataclass(frozen=True)
class KeyInfo:
    """One stored key as shown by ``list-keys``; the plaintext is never stored."""

    key_id: str
    principal: str
    roles: list[str]
    created_at: datetime
    expires_at: datetime | None
    revoked_at: datetime | None
    bootstrap: bool

    @property
    def state(self) -> str:
        """``revoked``, ``expired`` or ``active``."""
        if self.revoked_at is not None:
            return "revoked"
        if self.expires_at is not None and self.expires_at <= datetime.now(UTC):
            return "expired"
        return "active"


def list_keys(dsn: str, principal: str | None = None) -> list[KeyInfo]:
    """List stored keys (newest first), optionally of one principal.

    Raises:
        SystemExit: Code 2 when the database cannot be reached.
    """
    sql = (
        "SELECT encode(key_sha256, 'hex'), principal, roles, created_at, expires_at, revoked_at,"
        " bootstrap FROM core.api_keys WHERE (%s::text IS NULL OR principal = %s)"
        " ORDER BY created_at DESC, key_sha256"
    )
    try:
        with connect(dsn) as conn:
            rows = conn.execute(sql, (principal, principal)).fetchall()
    except psycopg.Error as exc:
        raise _fail(f"cannot list the keys: {type(exc).__name__}") from exc
    return [KeyInfo(r[0][:KEY_ID_SHOWN], r[1], sorted(r[2]), r[3], r[4], r[5], r[6]) for r in rows]
