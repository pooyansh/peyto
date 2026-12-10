"""FastAPI dependencies: settings, per-request connection, registry and API-key principals."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg
from fastapi import Depends, HTTPException, Request

from peyto.api.settings import ApiSettings
from peyto.registry import DepsPolicy, ModelRegistry

__all__ = [
    "ADMIN",
    "API_KEY_HEADER",
    "APPROVER",
    "MODELER",
    "PRINCIPAL_SQL",
    "SERVICE",
    "VIEWER",
    "Principal",
    "connect",
    "connect_kwargs",
    "get_conn",
    "get_principal",
    "get_registry",
    "get_settings",
    "hash_key",
    "principal_from_row",
    "require_role",
]

VIEWER = "viewer"
MODELER = "modeler"
APPROVER = "approver"
ADMIN = "admin"
SERVICE = "service"

# Roles that satisfy a required role. ``viewer`` (read access) is implied by every role;
# write roles are satisfied only by themselves (and admin, handled in Principal.has_any).
_SATISFIED_BY: dict[str, frozenset[str]] = {
    VIEWER: frozenset({VIEWER, MODELER, APPROVER, SERVICE, ADMIN}),
}

API_KEY_HEADER = "X-API-Key"
CONNECT_TIMEOUT_S = 3
STATEMENT_TIMEOUT_MS = 10_000
PRINCIPAL_SQL = (
    "SELECT principal, roles, expires_at FROM core.api_keys"
    " WHERE key_sha256 = %s AND revoked_at IS NULL AND (expires_at IS NULL OR expires_at > now())"
)


@dataclass(frozen=True)
class Principal:
    """The authenticated caller."""

    name: str
    roles: frozenset[str]
    expires_at: datetime | None = None

    def has_any(self, roles: tuple[str, ...]) -> bool:
        """True if the principal is admin or holds one of ``roles`` (or a role implying it)."""
        if ADMIN in self.roles:
            return True
        held = self.roles
        return any(not held.isdisjoint(_SATISFIED_BY.get(role, (role,))) for role in roles)


def hash_key(key: str) -> bytes:
    """sha256 of the UTF-8 key, as stored in ``core.api_keys.key_sha256``."""
    return hashlib.sha256(key.encode("utf-8")).digest()


def get_settings(request: Request) -> ApiSettings:
    """The settings the app was created with."""
    settings: ApiSettings = request.app.state.settings
    return settings


def get_registry(request: Request) -> ModelRegistry:
    """The read-write registry built once per app (the API moves aliases)."""
    registry: ModelRegistry | None = request.app.state.registry
    if registry is None:
        raise HTTPException(status_code=503, detail="model registry unavailable")
    return registry


def get_deps_policy(request: Request) -> DepsPolicy:
    """The ``PEYTO_DEPS_CHECK`` policy the app was started with."""
    policy: DepsPolicy = request.app.state.settings.deps_check
    return policy


def connect_kwargs() -> dict[str, Any]:
    """``psycopg.connect`` keywords of the services' connections: timeouts, no autocommit."""
    return {
        "autocommit": False,
        "connect_timeout": CONNECT_TIMEOUT_S,
        "options": f"-c statement_timeout={STATEMENT_TIMEOUT_MS}",
    }


def connect(dsn: str) -> psycopg.Connection[Any]:
    """Open a short-lived non-autocommit connection with a statement timeout."""
    return psycopg.connect(dsn, **connect_kwargs())


def principal_from_row(row: tuple[Any, ...]) -> Principal:
    """The principal of a ``core.api_keys`` row (``PRINCIPAL_SQL``)."""
    return Principal(
        name=row[0], roles=frozenset(row[1]), expires_at=row[2] if len(row) > 2 else None
    )


def get_conn(settings: ApiSettings = Depends(get_settings)) -> Iterator[psycopg.Connection[Any]]:
    """One connection per request; writers must commit, anything else is rolled back."""
    conn = connect(settings.dsn)
    try:
        yield conn
    finally:
        conn.close()


def get_principal(request: Request, conn: psycopg.Connection[Any] = Depends(get_conn)) -> Principal:
    """Resolve ``X-API-Key`` to a principal or raise 401."""
    key = request.headers.get(API_KEY_HEADER)
    row = None
    if key:
        row = conn.execute(PRINCIPAL_SQL, (hash_key(key),)).fetchone()
        conn.rollback()
    if row is None:
        raise HTTPException(status_code=401, detail="missing or unknown API key")
    return principal_from_row(row)


def require_role(
    *roles: str, resolver: Callable[..., Principal] = get_principal
) -> Callable[[Principal], Principal]:
    """Dependency factory: 403 unless the principal holds one of ``roles`` (admin always does).

    ``resolver`` is the dependency that authenticates the caller (the API's per-request
    connection by default; serve passes its pooled, cached one).
    """

    def check(principal: Principal = Depends(resolver)) -> Principal:
        if not principal.has_any(roles):
            raise HTTPException(
                status_code=403, detail=f"requires one of the roles: {', '.join(roles)}"
            )
        return principal

    return check
