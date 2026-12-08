"""File and HTTP emitters: delivery, failure counting and never blocking the caller."""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from peyto.lineage import (
    EventType,
    NoopEmitter,
    RunEvent,
    emitter_from_env,
)
from peyto.lineage.emitters import EVENTS_FILE, FileEmitter, OpenLineageEmitter

T = datetime(2026, 12, 8, 12, tzinfo=UTC)


def _uuid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def _event(run_id: str | None = None) -> RunEvent:
    run_id = run_id or _uuid(0)
    return RunEvent(EventType.START, T, run_id, "s.predict", "predict", nominal_time=T)


class _Collector(BaseHTTPRequestHandler):
    bodies: list[dict[str, Any]]
    status = 200
    delay = 0.0

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        time.sleep(self.delay)
        type(self).bodies.append({"path": self.path, **body})
        self.send_response(self.status)
        self.end_headers()

    def log_message(self, *args: Any) -> None:
        """Keep the test output quiet."""


@pytest.fixture
def server() -> Any:
    handler = type("Handler", (_Collector,), {"bodies": []})
    httpd = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd, handler
    httpd.shutdown()
    httpd.server_close()


def test_file_emitter_appends_one_json_line_per_event(tmp_path: Path) -> None:
    emitter = FileEmitter(tmp_path / "lineage", "ns")
    emitter.emit(_event(_uuid(1)))
    emitter.emit(_event(_uuid(2)))
    lines = (tmp_path / "lineage" / EVENTS_FILE).read_text("utf-8").splitlines()
    assert [json.loads(line)["run"]["runId"] for line in lines] == [_uuid(1), _uuid(2)]
    assert json.loads(lines[0])["job"]["namespace"] == "ns"
    assert emitter.failures == 0


def test_file_emitter_counts_a_failed_write_and_never_raises(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("x")
    emitter = FileEmitter(tmp_path, "ns")
    emitter._path = blocked / EVENTS_FILE  # a path under a regular file cannot be opened
    seen: list[Exception] = []
    emitter._on_failure = lambda _event, exc: seen.append(exc)
    emitter.emit(_event())
    assert emitter.failures == 1
    assert len(seen) == 1


def test_http_emitter_posts_events_to_the_lineage_endpoint(server: Any) -> None:
    httpd, handler = server
    emitter = OpenLineageEmitter(f"http://127.0.0.1:{httpd.server_port}", "ns")
    emitter.emit(_event(_uuid(1)))
    emitter.flush()
    emitter.close()
    assert [b["path"] for b in handler.bodies] == ["/api/v1/lineage"]
    assert handler.bodies[0]["run"]["runId"] == _uuid(1)
    assert emitter.failures == 0


def test_http_emitter_counts_an_error_status_and_calls_the_hook(server: Any) -> None:
    httpd, handler = server
    handler.status = 500
    seen: list[str] = []
    emitter = OpenLineageEmitter(
        f"http://127.0.0.1:{httpd.server_port}",
        "ns",
        on_failure=lambda event, _exc: seen.append(event.run_id),
    )
    emitter.emit(_event(_uuid(1)))
    emitter.flush()
    emitter.close()
    assert emitter.failures == 1
    assert seen == [_uuid(1)]


def test_http_emitter_counts_a_refused_connection(tmp_path: Path) -> None:
    emitter = OpenLineageEmitter("http://127.0.0.1:9", "ns", timeout=0.5)
    emitter.emit(_event())
    emitter.flush()
    emitter.close()
    assert emitter.failures == 1


def test_http_emitter_times_out_a_slow_backend_without_blocking_emit(server: Any) -> None:
    httpd, handler = server
    handler.delay = 1.5
    emitter = OpenLineageEmitter(f"http://127.0.0.1:{httpd.server_port}", "ns", timeout=0.3)
    started = time.monotonic()
    for i in range(3):
        emitter.emit(_event(_uuid(i)))
    assert time.monotonic() - started < 0.2  # only enqueued
    emitter.flush(timeout=10)
    assert emitter.failures == 3
    emitter.close()


def test_http_emitter_drops_and_counts_when_the_queue_is_full() -> None:
    gate = threading.Event()

    class Slow:
        def emit(self, _event: object) -> None:
            gate.wait(5)

    emitter = OpenLineageEmitter("http://unused", "ns", queue_size=1, transport=Slow())
    for i in range(5):
        emitter.emit(_event(_uuid(i)))  # one in flight, one queued, the rest dropped
    assert emitter.failures >= 2
    gate.set()
    emitter.close()


def test_failing_hook_is_swallowed(tmp_path: Path) -> None:
    def boom(_event: RunEvent, _exc: Exception) -> None:
        raise RuntimeError("hook")

    emitter = OpenLineageEmitter("http://127.0.0.1:9", "ns", timeout=0.3, on_failure=boom)
    emitter.emit(_event())
    emitter.flush()
    emitter.close()
    assert emitter.failures == 1


def test_factory_prefers_url_then_file_dir_then_noop(tmp_path: Path) -> None:
    both = {"OPENLINEAGE_URL": "http://x:1", "OPENLINEAGE_FILE_DIR": str(tmp_path)}
    http = emitter_from_env(both)
    assert isinstance(http, OpenLineageEmitter)
    http.close()
    assert isinstance(emitter_from_env({"OPENLINEAGE_FILE_DIR": str(tmp_path)}), FileEmitter)
    assert isinstance(emitter_from_env({}), NoopEmitter)


def test_factory_uses_the_configured_namespace(tmp_path: Path) -> None:
    env = {"OPENLINEAGE_FILE_DIR": str(tmp_path), "OPENLINEAGE_NAMESPACE": "other"}
    emitter_from_env(env).emit(_event())
    doc = json.loads((tmp_path / EVENTS_FILE).read_text("utf-8"))
    assert doc["job"]["namespace"] == "other"
