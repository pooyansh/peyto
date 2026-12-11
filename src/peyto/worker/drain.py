"""Drain on stop: let the running job finish for a set time, then hand it back.

On SIGTERM the worker stops claiming. If the running job ends within the drain window nothing
else happens. If the window ends first, a watcher thread abandons the lease keeper (so the
handler's next ``keeper.check()`` raises ``LeaseLost``), releases the job
(``core.release_job``: the attempt does not count) on its own connection, emits the attempt's
terminal lineage event, flushes lineage and exits the process.

The handler still running in the main thread is abandoned, not stopped. Only ``publish`` and
``finish`` (and the other lease-token functions) are fenced in the database. Every other side
effect of a handler, such as registering a model or writing scores, is guarded by a
``keeper.check()`` right before it, which fails once the lease is abandoned. A handler can still
be past such a check when the release lands, so those writes must be harmless to repeat.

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
from peyto.lineage import RunEvent
from peyto.worker.context import WorkerContext
from peyto.worker.lineage import emit_end

__all__ = ["DEFAULT_DRAIN_SECONDS", "RELEASE_REASON", "Drain"]

log = logging.getLogger(__name__)

DEFAULT_DRAIN_SECONDS = 90
RELEASE_REASON = "worker stopping"
LINEAGE_FLUSH_SECONDS = 5.0
KEEPER_JOIN_SECONDS = 1.0

_Job = tuple[Lease, LeaseKeeper, RunEvent | None]


class Drain:
    """Tracks the running job and enforces the drain window after a stop request.

    ``request_stop`` is safe to call from a signal handler (it only takes a re-entrant lock
    and sets flags). ``job_started`` / ``job_finished`` bracket each job in the main thread.
    ``job_finished`` is called before the terminal lineage event: once the watcher has decided
    to release, it blocks until the process exits, so the two never both emit or race the exit.
    """

    def __init__(
        self,
        ctx: WorkerContext,
        *,
        seconds: float,
        exit_fn: Callable[[int], object] = os._exit,
    ) -> None:
        if seconds < 0:
            raise ValueError("drain seconds must be >= 0")
        self._ctx = ctx
        self._seconds = seconds
        self._exit = exit_fn
        self.stop = threading.Event()
        self._cond = threading.Condition()  # re-entrant: a signal can land inside a held section
        self._job: _Job | None = None
        self._stop_at: float | None = None
        self._forced = False
        self._releasing = False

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

    def job_started(self, lease: Lease, keeper: LeaseKeeper, start: RunEvent | None = None) -> None:
        """Record the job now running in the main thread, with its START lineage event."""
        with self._cond:
            self._job = (lease, keeper, start)
            self._cond.notify_all()

    def job_finished(self) -> None:
        """The main thread is done with its job (any outcome); call before ``emit_end``.

        Blocks while the watcher is releasing: the process is about to exit and the watcher
        emits the terminal event itself.
        """
        with self._cond:
            while self._releasing:
                self._cond.wait()
            self._job = None
            self._cond.notify_all()

    def _due(self) -> _Job:
        """Block until a running job has outlived the window (or a second signal); claim it."""
        with self._cond:
            while True:
                job = self._job
                if job is not None and self._stop_at is not None:
                    left = self._stop_at + self._seconds - time.monotonic()
                    if self._forced or left <= 0:
                        self._releasing = True
                        return job
                    self._cond.wait(left)
                else:
                    self._cond.wait()

    def _watch(self) -> None:
        lease, keeper, start = self._due()
        began = time.monotonic()
        try:
            keeper.abandon(KEEPER_JOIN_SECONDS)  # handlers fail their next check(); no more beats
            result = self._release(lease, start)
            log.warning(
                "drain ended: job=%s release=%s elapsed=%.1fs",
                lease.job.id,
                result,
                time.monotonic() - began,
            )
        except Exception as exc:  # the process must still exit, whatever went wrong
            log.exception("drain failed: job=%s error=%s", lease.job.id, type(exc).__name__)
        finally:
            self._flush_lineage()
            try:
                self._exit(0)
            finally:
                with self._cond:
                    self._releasing = False
                    self._cond.notify_all()

    def _release(self, lease: Lease, start: RunEvent | None) -> str:
        result = "error"
        conn = self._ctx.connect()
        with contextlib.closing(conn):
            try:
                result = QueueClient(conn).release(lease, RELEASE_REASON)
            except (psycopg.Error, OSError):
                # The lease then expires and the reaper takes over.
                log.exception("release failed: job=%s", lease.job.id)
            self._emit_end(conn, lease, start)
        return result

    def _emit_end(
        self, conn: psycopg.Connection[Any], lease: Lease, start: RunEvent | None
    ) -> None:
        """The attempt's terminal event, read from its run row (``preempted`` gives ABORT)."""
        emit_end(self._ctx, conn, lease, start)

    def _flush_lineage(self) -> None:
        try:
            self._ctx.lineage.flush(LINEAGE_FLUSH_SECONDS)
        except Exception:  # best effort on the way out; any emitter failure is only logged
            log.exception("lineage flush failed")
