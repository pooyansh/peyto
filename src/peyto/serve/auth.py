"""API-key authentication for serve: a pooled lookup and a short-lived principal cache.

The key is looked up through the shared connection pool and the principal is kept for
``PRINCIPAL_TTL_S`` seconds per key hash, so a revoked key still works for up to that long.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException, Request
from psycopg_pool import ConnectionPool

from peyto.api.deps import (
    API_KEY_HEADER,
    PRINCIPAL_SQL,
    Principal,
    hash_key,
    principal_from_row,
)

__all__ = ["PRINCIPAL_TTL_S", "PrincipalCache", "get_principal"]

PRINCIPAL_TTL_S = 30.0


class PrincipalCache:
    """Principals by key hash, each valid for ``ttl`` seconds (thread-safe).

    Args:
        ttl: Seconds a looked-up principal is reused.
        monotonic: Time source in seconds (injectable for tests).
    """

    def __init__(
        self, ttl: float = PRINCIPAL_TTL_S, monotonic: Callable[[], float] = time.monotonic
    ) -> None:
        self._ttl = ttl
        self._monotonic = monotonic
        self._entries: dict[bytes, tuple[float, Principal]] = {}
        self._lock = threading.Lock()

    def get(self, digest: bytes) -> Principal | None:
        """The cached principal, or None when absent or older than the TTL."""
        with self._lock:
            held = self._entries.get(digest)
            if held is None:
                return None
            if self._monotonic() - held[0] >= self._ttl:
                del self._entries[digest]
                return None
            return held[1]

    def put(self, digest: bytes, principal: Principal) -> None:
        """Remember ``principal`` for the TTL."""
        with self._lock:
            self._entries[digest] = (self._monotonic(), principal)


def lookup_principal(pool: ConnectionPool[Any], digest: bytes) -> Principal | None:
    """The principal of a non-revoked key hash, or None."""
    with pool.connection() as conn:
        row = conn.execute(PRINCIPAL_SQL, (digest,)).fetchone()
    return None if row is None else principal_from_row(row)


def get_principal(request: Request) -> Principal:
    """Resolve ``X-API-Key`` to a principal (cached, pooled) or raise 401."""
    key = request.headers.get(API_KEY_HEADER)
    principal: Principal | None = None
    if key:
        digest = hash_key(key)
        cache: PrincipalCache = request.app.state.principals
        principal = cache.get(digest)
        if principal is None:
            principal = lookup_principal(request.app.state.pool, digest)
            if principal is not None:
                cache.put(digest, principal)
    if principal is None:
        raise HTTPException(status_code=401, detail="missing or unknown API key")
    return principal
