"""Transient executor problems defer the job with a backoff; image problems fail it."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from peyto.executor.port import ExecutorUnavailable, ImageUnavailable, RunFailed
from peyto.jobqueue.client import Job, Lease
from peyto.worker import handlers, loop

CREATED = datetime(2026, 12, 11, 8, 0, tzinfo=UTC)


def _lease(deferrals: int = 0) -> Lease:
    job = Job(
        id=uuid4(),
        queue="experiment",
        kind="train",
        spec_name="s",
        origin=None,
        as_of=None,
        attempts=1,
        state="RUNNING",
        worker_id="w1",
        payload={},
        depends_on=(),
        purpose="official",
        model_version=None,
        pin_as_of=False,
        not_before=None,
        spec_version=None,
        submitted_by=None,
        created_at=CREATED,
        deferrals=deferrals,
    )
    return Lease(job, "w1", 1, CREATED + timedelta(hours=1))


class Queue:
    """Stands in for ``QueueClient``: scripted ``claim``, recorded ``defer`` and ``finish``."""

    lease: Lease
    defer_answer = True
    deferred: list[dict[str, Any]]
    finished: list[tuple[str, str | None]]

    def __init__(self, conn: Any) -> None:
        pass

    def claim(self, *args: Any, **kwargs: Any) -> Lease:
        return self.lease

    def record_manifest(self, *args: Any, **kwargs: Any) -> bool:
        return True

    def defer(self, lease: Lease, **kwargs: Any) -> bool:
        self.deferred.append(kwargs)
        return self.defer_answer

    def finish(self, lease: Lease, state: str, error: str | None = None, **_: Any) -> bool:
        self.finished.append((state, error))
        return True


@pytest.fixture
def queue(monkeypatch: pytest.MonkeyPatch) -> type[Queue]:
    Queue.deferred = []
    Queue.finished = []
    Queue.defer_answer = True
    Queue.lease = _lease()
    monkeypatch.setattr(loop, "QueueClient", Queue)
    monkeypatch.setattr(loop, "LeaseKeeper", MagicMock())
    monkeypatch.setattr(loop, "emit_start", MagicMock(return_value=None))
    monkeypatch.setattr(loop, "emit_end", MagicMock())
    return Queue


def _process(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def failing(*args: Any) -> None:
        raise error

    monkeypatch.setitem(handlers.HANDLERS, "train", failing)
    ctx = MagicMock()
    ctx.lineage.failures = 0
    conn = MagicMock(closed=False)
    assert loop._process(ctx, "experiment", conn) is True


def test_executor_unavailable_defers_with_backoff(
    queue: type[Queue], monkeypatch: pytest.MonkeyPatch
) -> None:
    _process(monkeypatch, ExecutorUnavailable("launcher down"))
    assert len(queue.deferred) == 1
    call = queue.deferred[0]
    assert call["delay_seconds"] == 60
    assert call["reason"] == "executor: launcher down"
    assert call["deadline"] == CREATED + timedelta(hours=24)
    assert queue.finished == []


@pytest.mark.parametrize(
    ("deferrals", "seconds"),
    [(0, 60), (1, 120), (2, 240), (3, 480), (4, 900), (9, 900), (500, 900)],
)
def test_backoff_doubles_and_caps_at_15_min(deferrals: int, seconds: int) -> None:
    assert loop._executor_backoff(_lease(deferrals).job) == seconds


def test_refused_defer_fails_job(queue: type[Queue], monkeypatch: pytest.MonkeyPatch) -> None:
    queue.defer_answer = False
    _process(monkeypatch, ExecutorUnavailable("still down"))
    assert queue.finished == [("FAILED", "executor unavailable: still down")]


def test_image_unavailable_fails_job(queue: type[Queue], monkeypatch: pytest.MonkeyPatch) -> None:
    _process(monkeypatch, ImageUnavailable("needs model image x; run peyto-model image build"))
    assert queue.deferred == []
    assert queue.finished == [("FAILED", "needs model image x; run peyto-model image build")]


def test_run_failed_fails_job_with_its_message(
    queue: type[Queue], monkeypatch: pytest.MonkeyPatch
) -> None:
    _process(monkeypatch, RunFailed("ValueError: bad input"))
    assert queue.finished == [("FAILED", "ValueError: bad input")]


def test_defer_deadline_falls_back_to_the_claim_time_without_created_at(
    queue: type[Queue], monkeypatch: pytest.MonkeyPatch
) -> None:
    lease = _lease()
    queue.lease = Lease(Job(**{**lease.job.__dict__, "created_at": None}), "w1", 1, lease.as_of)
    _process(monkeypatch, ExecutorUnavailable("down"))
    assert queue.deferred[0]["deadline"] == lease.as_of + timedelta(hours=24)


def test_detached_is_a_plain_warning_not_a_failure(
    queue: type[Queue], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from peyto.executor.port import Detached

    _process(monkeypatch, Detached("left run running"))
    assert queue.finished == [] and queue.deferred == []
    assert not any(r.exc_info for r in caplog.records)
    assert any("detached" in r.getMessage() for r in caplog.records)
