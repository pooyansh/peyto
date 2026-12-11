"""Drain on stop: finish within the window, else release the job and exit."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from peyto.jobqueue.client import Job, Lease
from peyto.worker import drain as drain_mod
from peyto.worker.drain import Drain

WAIT = 5.0


def _lease() -> Lease:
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
    )
    return Lease(job=job, worker_id="w1", attempt=1, as_of=datetime(2026, 12, 11, tzinfo=UTC))


class Harness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, seconds: float, answer: str = "released"):
        self.releases: list[tuple[Lease, str]] = []
        self.exits: list[int] = []
        self.exited = threading.Event()
        self.lineage = MagicMock()
        self.conn = MagicMock()
        outer = self

        class FakeClient:
            def __init__(self, conn: Any) -> None:
                assert conn is outer.conn

            def release(self, lease: Lease, reason: str) -> str:
                outer.releases.append((lease, reason))
                return answer

        monkeypatch.setattr(drain_mod, "QueueClient", FakeClient)
        self.keeper = MagicMock()
        self.drain = Drain(lambda: self.conn, self.lineage, seconds=seconds, exit_fn=self._exit)
        self.drain.start()

    def _exit(self, code: int) -> None:
        self.exits.append(code)
        self.exited.set()


def test_a_slow_job_is_released_after_the_window_and_the_process_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = Harness(monkeypatch, seconds=0.1)
    lease = _lease()
    h.drain.job_started(lease, h.keeper)
    h.drain.request_stop()
    assert h.exited.wait(WAIT)
    assert h.releases == [(lease, "worker stopping")]
    h.keeper.stop.assert_called_once()
    h.lineage.flush.assert_called_once()
    assert h.exits == [0]
    h.conn.close.assert_called_once()


def test_a_fast_job_finishes_with_no_release(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0.3)
    h.drain.job_started(_lease(), h.keeper)
    h.drain.request_stop()
    h.drain.job_finished()
    assert not h.exited.wait(0.6)
    assert h.releases == [] and h.exits == []


def test_a_second_signal_releases_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=60)
    h.drain.job_started(_lease(), h.keeper)
    h.drain.request_stop()
    assert not h.exited.wait(0.2)
    h.drain.request_stop()
    assert h.exited.wait(WAIT)
    assert len(h.releases) == 1


def test_zero_drain_releases_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0)
    h.drain.job_started(_lease(), h.keeper)
    h.drain.request_stop()
    assert h.exited.wait(WAIT)
    assert len(h.releases) == 1


def test_no_release_when_no_job_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0)
    h.drain.request_stop()
    h.drain.request_stop()
    assert not h.exited.wait(0.3)
    assert h.releases == [] and h.exits == []
    assert h.drain.stop.is_set()


def test_a_job_claimed_after_the_stop_is_still_drained(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0.1)
    h.drain.request_stop()
    h.drain.job_started(_lease(), h.keeper)  # claimed in the race before the loop saw the stop
    assert h.exited.wait(WAIT)
    assert len(h.releases) == 1


def test_a_failing_release_still_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0)

    def boom(*_: Any) -> None:
        raise OSError("db gone")

    h.conn.close.side_effect = None
    h.drain._connect = boom  # type: ignore[assignment]
    h.drain.job_started(_lease(), h.keeper)
    h.drain.request_stop()
    assert h.exited.wait(WAIT)
    assert h.exits == [0]
