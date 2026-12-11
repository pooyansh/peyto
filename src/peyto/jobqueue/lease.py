"""Heartbeat keeper: hold a lease from a background thread on its own connection.

The queue reaps RUNNING jobs whose heartbeat goes stale (``core.reap_jobs``), so a
worker computing longer than its lease must keep heartbeating. psycopg connections
are not thread-safe: the keeper opens its *own* connection via the ``connect``
factory and never touches the worker's.

Doc rule: call ``stop()`` before publishing results — heartbeats must have ceased
before a publish, so a lost lease can never be masked by a late beat.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from types import TracebackType
from typing import Any, Self

import psycopg

from peyto.jobqueue.client import Lease, LeaseLost, QueueClient

__all__ = ["LeaseKeeper", "LeaseLost"]


class LeaseKeeper:
    """Heartbeat ``lease`` every ``interval`` seconds until stopped or lost.

    A False heartbeat — or any connection error, treated conservatively as loss —
    sets ``lost``, ends the thread, and makes ``check()`` raise ``LeaseLost``.
    The thread is a daemon so a forgotten ``stop()`` cannot hang interpreter exit.
    """

    def __init__(
        self,
        connect: Callable[[], psycopg.Connection[Any]],
        lease: Lease,
        *,
        interval: float = 30.0,
    ) -> None:
        if interval <= 0:
            raise ValueError("interval must be positive")
        self._connect = connect
        self._lease = lease
        self._interval = interval
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._lost = False
        self._error: Exception | None = None

    def start(self) -> None:
        """Start the daemon heartbeat thread; a no-op if already started."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run,
            name=f"peyto-lease-keeper-{self._lease.job.id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop heartbeating and join the thread; idempotent. Call before publishing."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def abandon(self, timeout: float = 1.0) -> None:
        """Give the lease up on purpose: ``check()`` raises from now on, heartbeats cease.

        For a worker that is about to release the job. The handler still running then stops at
        its next ``check()`` instead of writing as if it held the job. The join is bounded, so a
        heartbeat stuck in the database cannot delay the release (the fence refuses a late beat).
        """
        self._mark_lost(None)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def lost(self) -> bool:
        """True once a heartbeat returned False or the connection failed."""
        with self._lock:
            return self._lost

    def check(self) -> None:
        """Raise ``LeaseLost`` if the lease is gone; a connection error chains as cause."""
        with self._lock:
            lost, error = self._lost, self._error
        if error is not None:
            raise LeaseLost(f"heartbeat failed for job {self._lease.job.id}") from error
        if lost:
            raise LeaseLost(
                f"lease lost: job={self._lease.job.id} "
                f"worker={self._lease.worker_id} attempt={self._lease.attempt}"
            )

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def _mark_lost(self, error: Exception | None) -> None:
        with self._lock:
            self._error = error
            self._lost = True

    def _run(self) -> None:
        try:
            conn = self._connect()
        except Exception as exc:
            self._mark_lost(exc)
            return
        try:
            client = QueueClient(conn)
            # wait() doubles as the stop signal: stop() returns promptly, mid-interval.
            while not self._stop.wait(self._interval):
                try:
                    alive = client.heartbeat(self._lease)
                except Exception as exc:
                    # Broad on purpose: any failure means we cannot prove the lease is
                    # still ours. Record it and surface via check() rather than let the
                    # thread die silently while the worker keeps computing.
                    self._mark_lost(exc)
                    return
                if not alive:
                    self._mark_lost(None)
                    return
        finally:
            conn.close()  # closed by its owning thread, after the last heartbeat
