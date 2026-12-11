"""Drain on stop: let the running job finish for a set time, then hand it back.

On SIGTERM the worker stops claiming. If the running job ends within the drain window nothing
else happens. If the window ends first, a watcher thread stops the lease keeper, releases the
job (``core.release_job``: the attempt does not count) on its own connection, flushes lineage
and exits the process. The handler still running in the main thread is abandoned; fencing
refuses anything it does afterwards, so publishing stays exactly-once.

A second stop signal during the drain releases at once.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import psycopg

from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.lineage import LineageEmitter

__all__ = ["DEFAULT_DRAIN_SECONDS", "RELEASE_REASON", "Drain"]

log = logging.getLogger(__name__)

DEFAULT_DRAIN_SECONDS = 90
RELEASE_REASON = "worker stopping"
LINEAGE_FLUSH_SECONDS = 5.0


class Drain:
    """Tracks the running job and enforces the drain window after a stop request.

    ``request_stop`` is safe to call from a signal handler (it only takes a re-entrant lock
    and sets flags). ``job_started`` / ``job_finished`` bracket each job in the main thread.
    """

    def __init__(
        self,
        connect: Callable[[], psycopg.Connection[Any]],
        lineage: LineageEmitter,
        *,
        seconds: float,
        exit_fn: Callable[[int], object] = os._exit,
    ) -> None:
        if seconds < 0:
            raise ValueError("drain seconds must be >= 0")
        self._connect = connect
        self._lineage = lineage
        self._seconds = seconds
        self._exit = exit_fn
        self.stop = threading.Event()
        self._cond = threading.Condition()  # re-entrant: a signal can land inside a held section
        self._job: tuple[Lease, LeaseKeeper] | None = None
        self._stop_at: float | None = None
        self._forced = False

    def start(self) -> None:
        """Start the watcher thread (a daemon: it never keeps the process alive)."""
        threading.Thread(target=self._watch, name="peyto-drain", daemon=True).start()

    def request_stop(self) -> None:
        """First call: stop claiming and start the window. Later calls: release at once."""
        with self._cond:
            if self.stop.is_set():
                self._forced = True
            else:
                self._stop_at = time.monotonic()
                self.stop.set()
            self._cond.notify_all()

    def job_started(self, lease: Lease, keeper: LeaseKeeper) -> None:
        """Record the job now running in the main thread."""
        with self._cond:
            self._job = (lease, keeper)
            self._cond.notify_all()

    def job_finished(self) -> None:
        """The main thread is done with its job (any outcome)."""
        with self._cond:
            self._job = None
            self._cond.notify_all()

    def _due(self) -> tuple[Lease, LeaseKeeper]:
        """Block until a running job has outlived the window (or a second signal), return it."""
        with self._cond:
            while True:
                job = self._job
                if job is not None and self._stop_at is not None:
                    left = self._stop_at + self._seconds - time.monotonic()
                    if self._forced or left <= 0:
                        return job
                    self._cond.wait(left)
                else:
                    self._cond.wait()

    def _watch(self) -> None:
        lease, keeper = self._due()
        started = time.monotonic()
        keeper.stop()  # no heartbeat may land after the release
        result = self._release(lease)
        log.warning(
            "drain ended: job=%s release=%s elapsed=%.1fs",
            lease.job.id,
            result,
            time.monotonic() - started,
        )
        self._flush_lineage()
        self._exit(0)

    def _release(self, lease: Lease) -> str:
        try:
            conn = self._connect()
            with contextlib.closing(conn):
                return QueueClient(conn).release(lease, RELEASE_REASON)
        except (psycopg.Error, OSError):
            # The lease then expires and the reaper takes over; nothing more to do here.
            log.exception("release failed: job=%s", lease.job.id)
            return "error"

    def _flush_lineage(self) -> None:
        try:
            self._lineage.flush(LINEAGE_FLUSH_SECONDS)
        except Exception:  # best effort on the way out; any emitter failure is only logged
            log.exception("lineage flush failed")
