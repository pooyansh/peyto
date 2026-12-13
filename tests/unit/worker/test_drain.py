"""Drain on stop: finish within the window, else release the job and exit."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from peyto.executor.port import RunHandle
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
    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, seconds: float, answer: str = "released"
    ) -> None:
        self.releases: list[tuple[Lease, str]] = []
        self.ends: list[tuple[Lease, Any]] = []
        self.order: list[str] = []
        self.exits: list[int] = []
        self.exited = threading.Event()
        self.lineage = MagicMock()
        self.lineage.flush.side_effect = lambda *_: self.order.append("flush")
        self.conn = MagicMock()
        self.ctx = MagicMock()
        self.ctx.connect = lambda: self.conn
        self.ctx.lineage = self.lineage
        outer = self

        class FakeClient:
            def __init__(self, conn: Any) -> None:
                assert conn is outer.conn

            def release(self, lease: Lease, reason: str) -> str:
                outer.order.append("release")
                outer.releases.append((lease, reason))
                return answer

        def fake_emit_end(ctx: Any, conn: Any, lease: Lease, start: Any) -> None:
            outer.order.append("emit_end")
            outer.ends.append((lease, start))

        monkeypatch.setattr(drain_mod, "QueueClient", FakeClient)
        monkeypatch.setattr(drain_mod, "emit_end", fake_emit_end)
        self.keeper = MagicMock()
        self.keeper.abandon.side_effect = lambda *_: self.order.append("abandon")
        self.drain = Drain(self.ctx, seconds=seconds, exit_fn=self._exit)
        self.drain.start()

    def _exit(self, code: int) -> None:
        self.order.append("exit")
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
    h.keeper.abandon.assert_called_once()
    h.lineage.flush.assert_called_once()
    assert h.exits == [0]
    # abandoned first (handlers fail their next check), terminal event before the flush
    assert h.order == ["abandon", "release", "emit_end", "flush", "exit"]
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


def test_a_non_database_error_still_flushes_and_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0)

    def boom() -> None:
        raise RuntimeError("not a psycopg error")

    h.ctx.connect = boom
    h.drain.job_started(_lease(), h.keeper)
    h.drain.request_stop()
    assert h.exited.wait(WAIT)
    assert h.exits == [0]
    h.lineage.flush.assert_called_once()


def test_a_failing_release_still_emits_and_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0)

    class Broken:
        def __init__(self, conn: Any) -> None: ...

        def release(self, lease: Lease, reason: str) -> str:
            raise OSError("db gone")

    monkeypatch.setattr(drain_mod, "QueueClient", Broken)
    h.drain.job_started(_lease(), h.keeper)
    h.drain.request_stop()
    assert h.exited.wait(WAIT)
    assert h.exits == [0] and len(h.ends) == 1


def test_the_start_event_reaches_the_terminal_event(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0)
    start = object()
    lease = _lease()
    h.drain.job_started(lease, h.keeper, start)  # type: ignore[arg-type]
    h.drain.request_stop()
    assert h.exited.wait(WAIT)
    assert h.ends == [(lease, start)]


def test_a_job_finished_before_the_window_is_never_released_while_it_emits_its_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = Harness(monkeypatch, seconds=0.1)
    h.drain.job_started(_lease(), h.keeper)
    h.drain.request_stop()
    h.drain.job_finished()  # main thread done: the terminal event is now its own business
    time.sleep(0.4)  # well past the window, as if emit_end were slow
    assert h.releases == [] and h.exits == [] and h.ends == []


def test_job_finished_waits_while_the_watcher_is_releasing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = Harness(monkeypatch, seconds=0)
    gate = threading.Event()
    real = drain_mod.QueueClient

    class Slow(real):  # type: ignore[valid-type, misc]
        def release(self, lease: Lease, reason: str) -> str:
            gate.wait(WAIT)
            return "released"

    monkeypatch.setattr(drain_mod, "QueueClient", Slow)
    h.drain.job_started(_lease(), h.keeper)
    h.drain.request_stop()
    deadline = time.monotonic() + WAIT
    while not h.keeper.abandon.called and time.monotonic() < deadline:
        time.sleep(0.01)
    done = threading.Event()
    threading.Thread(target=lambda: (h.drain.job_finished(), done.set()), daemon=True).start()
    assert not done.wait(0.2)  # blocked: the process is about to exit
    gate.set()
    assert h.exited.wait(WAIT)
    assert done.wait(WAIT)
    assert h.ends and len(h.ends) == 1  # only the watcher emitted


def _handle(kind: str) -> RunHandle:
    return RunHandle(
        kind=kind,
        role="train",
        run_key="a" * 32,
        launch_id="b" * 16,
        ref="x",
        run_dir="/runs/x",
        image=None,
        started_at=datetime(2026, 12, 11, tzinfo=UTC),
    )


def test_detachable_run_releases_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=60)  # a long window that must not be waited out
    lease = _lease()
    h.drain.job_started(lease, h.keeper)
    h.drain.run_started(_handle("launcher"))
    h.drain.request_stop()
    assert h.exited.wait(WAIT)
    assert h.releases == [(lease, "worker stopping; run detached")]
    assert h.exits == [0]


def test_detaching_set_before_keeper_abandoned(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=60)
    h.ctx.detaching.set.side_effect = lambda: h.order.append("detaching")
    h.drain.job_started(_lease(), h.keeper)
    h.drain.run_started(_handle("docker"))
    h.drain.request_stop()
    assert h.exited.wait(WAIT)
    assert h.order == ["detaching", "abandon", "release", "emit_end", "flush", "exit"]


def test_inprocess_run_on_docker_worker_keeps_window(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0.4)
    h.ctx.executor.kind = "launcher"  # the worker's backend is a container one ...
    h.drain.job_started(_lease(), h.keeper)
    h.drain.run_started(_handle("inprocess"))  # ... but this run is in-process
    h.drain.request_stop()
    assert not h.exited.wait(0.2)  # still inside the window
    assert h.exited.wait(WAIT)  # the window then ends as before
    assert h.releases[0][1] == "worker stopping"
    h.ctx.detaching.set.assert_not_called()


def test_stop_before_run_started_detaches_when_run_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = Harness(monkeypatch, seconds=60)
    h.drain.job_started(_lease(), h.keeper)
    h.drain.request_stop()
    assert not h.exited.wait(0.2)  # no run yet: the window applies
    h.drain.run_started(_handle("docker"))
    assert h.exited.wait(WAIT)
    assert h.releases[0][1] == "worker stopping; run detached"


def test_no_kill_on_detach(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=60)
    h.drain.job_started(_lease(), h.keeper)
    h.drain.run_started(_handle("launcher"))
    h.drain.request_stop()
    assert h.exited.wait(WAIT)
    h.ctx.executor.kill.assert_not_called()  # the drain never kills a run
    assert h.ctx.detaching.set.called


def test_finished_run_no_longer_detaches(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0.3)
    h.drain.job_started(_lease(), h.keeper)
    h.drain.run_started(_handle("launcher"))
    h.drain.run_finished()
    h.drain.request_stop()
    assert not h.exited.wait(0.15)  # back to the plain window
    assert h.exited.wait(WAIT)
    assert h.releases[0][1] == "worker stopping"


def test_release_reason_mentions_detached(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0)
    h.drain.job_started(_lease(), h.keeper)
    h.drain.run_started(_handle("ecs"))
    h.drain.request_stop()
    assert h.exited.wait(WAIT)
    assert "detached" in h.releases[0][1]


def test_subprocess_run_keeps_the_drain_window(monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(monkeypatch, seconds=0.4)
    h.drain.job_started(_lease(), h.keeper)
    h.drain.run_started(_handle("subprocess"))  # a child cannot outlive its worker container
    h.drain.request_stop()
    assert not h.exited.wait(0.2)
    assert h.exited.wait(WAIT)
    assert h.releases[0][1] == "worker stopping"
    h.ctx.detaching.set.assert_not_called()
