"""Emitter adapters: JSON lines on disk, and HTTP to an OpenLineage backend (Marquez).

Neither raises into the caller. A delivery that fails is logged and counted in ``failures``;
the optional ``on_failure`` callback lets the owner record it elsewhere (the monitoring sink).
"""

from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path
from typing import Any

from peyto.lineage.openlineage import serialize, to_openlineage
from peyto.lineage.port import FailureHook, RunEvent

__all__ = [
    "DEFAULT_QUEUE_SIZE",
    "DEFAULT_TIMEOUT_S",
    "EVENTS_FILE",
    "FileEmitter",
    "OpenLineageEmitter",
]

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 2.0
DEFAULT_QUEUE_SIZE = 1000
EVENTS_FILE = "events.jsonl"


class _Counting:
    """Failure counter and hook shared by the adapters."""

    def __init__(self, on_failure: FailureHook | None) -> None:
        self._on_failure = on_failure
        self._failures = 0
        self._lock = threading.Lock()

    @property
    def failures(self) -> int:
        """Events that could not be delivered so far."""
        with self._lock:
            return self._failures

    def _failed(self, event: RunEvent, exc: Exception) -> None:
        with self._lock:
            self._failures += 1
        log.warning(
            "lineage_emit_failed: %s %s run=%s: %s",
            event.event_type,
            event.job_name,
            event.run_id,
            exc,
        )
        if self._on_failure is None:
            return
        try:
            self._on_failure(event, exc)
        except Exception:  # the hook is best effort too
            log.exception("lineage failure hook raised")


class FileEmitter(_Counting):
    """Appends one OpenLineage JSON event per line to ``<directory>/events.jsonl``.

    Writes are synchronous (a local append); the file is the test and no-backend transport.

    Args:
        directory: Created if missing.
        namespace: Job namespace (``OPENLINEAGE_NAMESPACE``).
        on_failure: Called with the event and the error when a write fails.
    """

    def __init__(
        self, directory: Path, namespace: str, *, on_failure: FailureHook | None = None
    ) -> None:
        super().__init__(on_failure)
        self._path = directory / EVENTS_FILE
        self._namespace = namespace
        self._write_lock = threading.Lock()
        directory.mkdir(parents=True, exist_ok=True)

    def emit(self, event: RunEvent) -> None:
        """Append ``event``; a failure is counted, never raised."""
        try:
            line = serialize(event, self._namespace) + "\n"
            with self._write_lock, self._path.open("a", encoding="utf-8") as handle:
                handle.write(line)
        except Exception as exc:  # emission must never fail a job
            self._failed(event, exc)

    def flush(self, timeout: float = 5.0) -> None:
        """Nothing is buffered."""

    def close(self) -> None:
        """Nothing is held open."""


class OpenLineageEmitter(_Counting):
    """Posts events to an OpenLineage HTTP endpoint from a background thread.

    ``emit`` only enqueues: it never waits for the network. When the bounded queue is full the
    event is dropped and counted as a failure. Each POST has a ``timeout`` and is not retried.

    Args:
        url: Backend base URL (``OPENLINEAGE_URL``), e.g. ``http://marquez:5000``.
        namespace: Job namespace (``OPENLINEAGE_NAMESPACE``).
        timeout: Seconds per delivery.
        queue_size: Maximum events waiting for delivery.
        on_failure: Called with the event and the error when a delivery fails.
        transport: A client transport to use instead of building an HTTP one (tests).
    """

    def __init__(
        self,
        url: str,
        namespace: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_S,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        on_failure: FailureHook | None = None,
        transport: Any | None = None,
    ) -> None:
        super().__init__(on_failure)
        self._namespace = namespace
        self._transport = transport if transport is not None else _http_transport(url, timeout)
        self._queue: queue.Queue[RunEvent | None] = queue.Queue(maxsize=queue_size)
        self._idle = threading.Condition()
        self._pending = 0
        self._thread = threading.Thread(target=self._drain, name="lineage-emitter", daemon=True)
        self._thread.start()

    def emit(self, event: RunEvent) -> None:
        """Enqueue ``event``; drop and count it when the queue is full."""
        with self._idle:
            self._pending += 1
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            self._done()
            self._failed(event, RuntimeError("lineage queue full"))

    def flush(self, timeout: float = 5.0) -> None:
        """Wait up to ``timeout`` seconds until every queued event was delivered or failed."""
        with self._idle:
            self._idle.wait_for(lambda: self._pending == 0, timeout=timeout)

    def close(self) -> None:
        """Flush (bounded), then stop the delivery thread."""
        self.flush(DEFAULT_TIMEOUT_S * 2)
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            return  # the daemon thread dies with the process
        self._thread.join(timeout=DEFAULT_TIMEOUT_S)

    def _done(self) -> None:
        with self._idle:
            self._pending -= 1
            self._idle.notify_all()

    def _drain(self) -> None:
        while True:
            event = self._queue.get()
            if event is None:
                return
            try:
                self._transport.emit(to_openlineage(event, self._namespace))
            except Exception as exc:  # network, HTTP status, serialization: all just counted
                self._failed(event, exc)
            finally:
                self._done()


def _http_transport(url: str, timeout: float) -> Any:
    from openlineage.client.transport.http import HttpConfig, HttpTransport

    return HttpTransport(HttpConfig(url=url, timeout=timeout, retry={"total": 0}))
