"""Listener that evicts revoked keys from serve's principal cache.

``core.revoke_api_key*``, ``core.rotate_api_key`` and ``core.register_api_key`` (a bootstrap
supersede) send ``pg_notify('peyto_api_keys', <sha256 hex>)``; an empty payload means several keys
changed. The listener holds its own connection (not from the pool, it lives as long as the app).
When the connection is lost, or after every (re)connect, the whole cache is cleared, so a
notification missed meanwhile is covered; the cache TTL is the last backstop.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from typing import Any

import psycopg

from peyto.serve.auth import PrincipalCache

__all__ = ["CHANNEL", "KeyEventListener"]

_LOG = logging.getLogger(__name__)
CHANNEL = "peyto_api_keys"
POLL_S = 1.0
RETRY_S = 1.0
MAX_RETRY_S = 30.0
CONNECT_TIMEOUT_S = 3


class KeyEventListener:
    """Background thread: ``LISTEN peyto_api_keys`` and evict from ``cache``.

    Args:
        dsn: Connection string (the serve role; LISTEN needs no privilege).
        cache: The principal cache to evict from.
        retry_s: Pause before reconnecting after a failure.
    """

    def __init__(self, dsn: str, cache: PrincipalCache, retry_s: float = RETRY_S) -> None:
        self._dsn = dsn
        self._cache = cache
        self._retry_s = retry_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the daemon thread; a no-op while it runs, a restart after ``stop``."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="peyto-key-events", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the thread and wait briefly for it."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=POLL_S * 3)
        self._thread = None

    def handle(self, payload: str) -> None:
        """Evict the key named by ``payload`` (sha256 hex); everything for an empty or bad one."""
        try:
            digest = bytes.fromhex(payload) if payload else None
        except ValueError:
            digest = None
        if digest is None:
            self._cache.clear()
        else:
            self._cache.evict(digest)

    def _run(self) -> None:
        delay = self._retry_s
        while not self._stop.is_set():
            connected = False
            try:
                for _ in self._listen():
                    connected = True
                    delay = self._retry_s  # a healthy connection resets the backoff
            except (psycopg.Error, OSError) as exc:
                _LOG.warning("key-revocation listener lost its connection: %s", exc)
            if connected:
                self._cache.clear()  # once per lost connection: a notification may be missed
            self._stop.wait(delay)
            delay = min(delay * 2, MAX_RETRY_S)

    def _listen(self) -> Iterator[None]:
        """Listen until stopped; yields once the connection is up (the cache is cleared then)."""
        conn: psycopg.Connection[Any]
        with psycopg.connect(self._dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S) as conn:
            conn.execute(f"LISTEN {CHANNEL}")
            self._cache.clear()  # anything revoked before LISTEN began
            yield
            while not self._stop.is_set():
                for note in conn.notifies(timeout=POLL_S):
                    self.handle(note.payload)
