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
from typing import Any

import psycopg

from peyto.serve.auth import PrincipalCache

__all__ = ["CHANNEL", "KeyEventListener"]

_LOG = logging.getLogger(__name__)
CHANNEL = "peyto_api_keys"
POLL_S = 1.0
RETRY_S = 1.0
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
        """Start the daemon thread (once)."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="peyto-key-events", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the thread and wait briefly for it."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=POLL_S * 3)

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
        while not self._stop.is_set():
            try:
                self._listen()
            except (psycopg.Error, OSError) as exc:
                _LOG.warning("key-revocation listener lost its connection: %s", exc)
            self._cache.clear()  # a notification may have been missed
            self._stop.wait(self._retry_s)

    def _listen(self) -> None:
        conn: psycopg.Connection[Any]
        with psycopg.connect(self._dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S) as conn:
            conn.execute(f"LISTEN {CHANNEL}")
            self._cache.clear()  # anything revoked before LISTEN began
            while not self._stop.is_set():
                for note in conn.notifies(timeout=POLL_S):
                    self.handle(note.payload)
