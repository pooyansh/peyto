"""API-key authentication for serve: a pooled lookup and a short-lived principal cache.

The key is looked up through the shared connection pool and the principal is kept for
``PRINCIPAL_TTL_S`` seconds per key hash. A key's expiry is checked on every hit, so an expired
key stops working at once. Revocation does not wait for the TTL: the database sends a
notification on ``peyto_api_keys`` when a key is revoked or its end changes, and
``peyto.serve.key_events`` evicts the entry. The TTL is the backstop for a missed notification.
A key that cannot be one of ours (wrong shape) is refused without a lookup.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException, Request, Security
from psycopg_pool import ConnectionPool

from peyto.api.deps import (
    API_KEY_HEADER,
    PRINCIPAL_SQL,
    Principal,
    api_key_scheme,
    hash_key,
    principal_from_row,
    valid_key,
)

__all__ = ["PRINCIPAL_TTL_S", "PrincipalCache", "get_principal"]

PRINCIPAL_TTL_S = 5.0


class PrincipalCache:
    """Principals by key hash, each valid for ``ttl`` seconds (thread-safe).

    Args:
        ttl: Seconds a looked-up principal is reused.
        monotonic: Time source in seconds (injectable for tests).
        wall_clock: Current time, to drop a principal whose key has expired meanwhile.
    """

    def __init__(
        self,
        ttl: float = PRINCIPAL_TTL_S,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._ttl = ttl
        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self._entries: dict[bytes, tuple[float, Principal]] = {}
        self._generation = 0
        self._lock = threading.Lock()

    @property
    def generation(self) -> int:
        """Changes whenever an entry is evicted; pass it to ``put`` to drop a stale lookup."""
        with self._lock:
            return self._generation

    def get(self, digest: bytes) -> Principal | None:
        """The cached principal, or None when absent or older than the TTL."""
        with self._lock:
            held = self._entries.get(digest)
            if held is None:
                return None
            expires = held[1].expires_at
            expired = expires is not None and self._wall_clock() >= expires
            if expired or self._monotonic() - held[0] >= self._ttl:
                del self._entries[digest]
                return None
            return held[1]

    def put(self, digest: bytes, principal: Principal, generation: int | None = None) -> None:
        """Remember ``principal`` for the TTL.

        Args:
            digest: The key hash.
            principal: The looked-up principal.
            generation: ``generation`` read before the lookup; when an eviction happened since,
                the (possibly outdated) principal is not stored.
        """
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            self._entries[digest] = (self._monotonic(), principal)

    def evict(self, digest: bytes) -> None:
        """Forget one key now."""
        with self._lock:
            self._generation += 1
            self._entries.pop(digest, None)

    def clear(self) -> None:
        """Forget every key now."""
        with self._lock:
            self._generation += 1
            self._entries.clear()


def lookup_principal(pool: ConnectionPool[Any], digest: bytes) -> Principal | None:
    """The principal of a non-revoked key hash, or None."""
    with pool.connection() as conn:
        row = conn.execute(PRINCIPAL_SQL, (digest,)).fetchone()
    return None if row is None else principal_from_row(row)


def get_principal(request: Request, _scheme: str | None = Security(api_key_scheme)) -> Principal:
    """Resolve ``X-API-Key`` to a principal (cached, pooled) or raise 401.

    ``_scheme`` only declares the header in the OpenAPI docs; the key is read from ``request``.
    """
    key = request.headers.get(API_KEY_HEADER)
    principal: Principal | None = None
    if key and valid_key(key):
        digest = hash_key(key)
        cache: PrincipalCache = request.app.state.principals
        principal = cache.get(digest)
        if principal is None:
            generation = cache.generation
            principal = lookup_principal(request.app.state.pool, digest)
            if principal is not None:
                cache.put(digest, principal, generation)
    if principal is None:
        raise HTTPException(status_code=401, detail="missing or unknown API key")
    return principal
