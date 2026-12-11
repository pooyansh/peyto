"""QueueClient.release: the SQL it sends and the result it maps."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest

from peyto.jobqueue.client import DEFAULT_MAX_PREEMPTIONS, Job, Lease, QueueClient


class RecordingCursor:
    def __init__(self, conn: RecordingConn) -> None:
        self._conn = conn

    def __enter__(self) -> RecordingCursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self._conn.calls.append((sql, params))

    def fetchone(self) -> dict[str, Any]:
        return {"release_job": self._conn.answer}


class RecordingConn:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def cursor(self, **_: Any) -> RecordingCursor:
        return RecordingCursor(self)


def _lease() -> Lease:
    job = Job(
        id=uuid4(),
        queue="experiment",
        kind="train",
        spec_name="s",
        origin=None,
        as_of=None,
        attempts=2,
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
    )
    return Lease(job=job, worker_id="w1", attempt=2, as_of=datetime(2026, 12, 11, tzinfo=UTC))


@pytest.mark.parametrize("answer", ["released", "failed", "lease_lost"])
def test_release_passes_the_fence_and_returns_the_database_answer(answer: str) -> None:
    conn = RecordingConn(answer)
    lease = _lease()
    result = QueueClient(conn).release(lease, "worker stopping")  # type: ignore[arg-type]
    assert result == answer
    sql, params = conn.calls[0]
    assert "core.release_job" in sql
    assert params == (lease.job.id, "w1", 2, "worker stopping", DEFAULT_MAX_PREEMPTIONS)


def test_release_passes_a_custom_preemption_cap() -> None:
    conn = RecordingConn("released")
    QueueClient(conn).release(_lease(), "r", max_preemptions=3)  # type: ignore[arg-type]
    assert conn.calls[0][1][-1] == 3
