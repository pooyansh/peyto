"""The sweeper never kills a run a live job names, and only one sweeper runs per deployment."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from fakes import FakeExecutor, make_handle

from peyto.executor import sweep
from peyto.executor.port import RunHandle, RunStatus
from peyto.executor.sweep import live_run_keys, sweep_once, sweep_round

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
GRACE = timedelta(hours=1)
RETENTION = timedelta(hours=24)
WALL = 6 * 3600


class ListingExecutor(FakeExecutor):
    def __init__(self, handles: list[RunHandle]) -> None:
        super().__init__([RunStatus("running")])
        self.handles = handles
        self.cleaned: list[str] = []

    def list_runs(self) -> list[RunHandle]:
        return self.handles

    def cleanup(self, handle: RunHandle) -> None:
        self.cleaned.append(handle.run_key)


def _handle(key: str, age: timedelta) -> RunHandle:
    base = make_handle(started_at=NOW - age)
    return RunHandle(
        base.kind, base.role, key, base.launch_id, base.ref, base.run_dir, None, base.started_at
    )


def _conn(live: list[str]) -> MagicMock:
    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = [(key,) for key in live]
    return conn


def _sweep(
    handles: list[RunHandle], live: list[str], tmp_path: Path
) -> tuple[ListingExecutor, sweep.SweepReport]:
    executor = ListingExecutor(handles)
    report = sweep_once(
        executor, _conn(live), NOW, GRACE, RETENTION, runs_root=tmp_path, wall_seconds=WALL
    )
    return executor, report


A, B = "a" * 32, "b" * 32


def test_young_unnamed_run_is_spared(tmp_path: Path) -> None:
    executor, report = _sweep([_handle(A, timedelta(minutes=5))], [], tmp_path)
    assert executor.kills == [] and report.killed == []


def test_old_unnamed_run_is_killed_and_cleaned(tmp_path: Path) -> None:
    executor, report = _sweep([_handle(A, timedelta(hours=2))], [], tmp_path)
    assert [key for key, _ in executor.kills] == [A] and executor.cleaned == [A]
    assert report.killed == [A]


def test_run_named_by_pending_job_is_spared(tmp_path: Path) -> None:
    executor, _ = _sweep([_handle(A, timedelta(hours=3))], [A], tmp_path)
    assert executor.kills == []


def test_run_of_terminal_job_is_killed(tmp_path: Path) -> None:
    # The query returns only runs of PENDING or RUNNING jobs: a cancelled job's run is absent.
    executor, _ = _sweep(
        [_handle(A, timedelta(hours=3)), _handle(B, timedelta(hours=3))], [B], tmp_path
    )
    assert [key for key, _ in executor.kills] == [A]


def test_run_past_wall_plus_hour_is_killed_even_if_named(tmp_path: Path) -> None:
    old = _handle(A, timedelta(seconds=WALL + 3600 + 60))
    executor, _ = _sweep([old], [A], tmp_path)
    assert [key for key, _ in executor.kills] == [A]
    inside = _handle(B, timedelta(seconds=WALL + 3000))
    executor, _ = _sweep([inside], [B], tmp_path)
    assert executor.kills == []


def test_retention_skips_live_dirs(tmp_path: Path) -> None:
    old = (NOW - timedelta(hours=48)).timestamp()
    for key in (A, B):
        directory = tmp_path / key
        directory.mkdir()
        os.utime(directory, (old, old))
    fresh = tmp_path / ("c" * 32)
    fresh.mkdir()
    os.utime(fresh, (NOW.timestamp(), NOW.timestamp()))
    (tmp_path / ".staging-x").mkdir()  # not a run key: never touched
    _, report = _sweep([], [A], tmp_path)
    assert report.removed_dirs == [B]
    assert (tmp_path / A).exists() and fresh.exists() and (tmp_path / ".staging-x").exists()
    assert not (tmp_path / B).exists()


def test_live_run_keys_queries_every_queue() -> None:
    conn = _conn([A, B])
    assert live_run_keys(conn) == {A, B}
    sql = conn.execute.call_args.args[0]
    assert "PENDING" in sql and "RUNNING" in sql and "queue" not in sql


def _ctx(locked: bool, executor: Any) -> Any:
    conn = MagicMock()
    conn.execute.return_value.fetchone.return_value = (locked,)
    conn.execute.return_value.fetchall.return_value = []
    ctx = MagicMock()
    ctx.connect = lambda: conn
    ctx.executor = executor
    ctx.runs_root = Path("/nonexistent")
    ctx.profiles = {"default": MagicMock(wall_seconds=WALL)}
    return ctx


def test_only_lock_holder_sweeps() -> None:
    executor = ListingExecutor([_handle(A, timedelta(hours=5))])
    assert sweep_round(_ctx(False, executor), grace=GRACE, retention=RETENTION, now=NOW) is None
    assert executor.kills == []
    report = sweep_round(_ctx(True, executor), grace=GRACE, retention=RETENTION, now=NOW)
    assert report is not None and report.killed == [A]


def test_one_bad_round_does_not_end_the_sweeper_thread() -> None:
    import threading

    calls: list[int] = []
    stop = threading.Event()
    ctx = MagicMock()

    def connect() -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("unexpected")  # not a database or executor error
        stop.set()
        raise ConnectionError("second round also fails; the thread is still alive")

    ctx.connect = connect
    thread = sweep.run_sweeper(ctx, stop, interval=0.01)
    thread.join(5)
    assert len(calls) == 2 and not thread.is_alive()  # it ended only because ``stop`` was set


def test_retention_reaches_run_dirs_inside_a_per_image_directory(tmp_path: Path) -> None:
    old = (NOW - timedelta(hours=48)).timestamp()
    image_dir = tmp_path / ("c" * 12)
    image_dir.mkdir()
    for key in (A, B):
        directory = image_dir / key
        directory.mkdir()
        os.utime(directory, (old, old))
    _, report = _sweep([], [A], tmp_path)
    assert report.removed_dirs == [B]
    assert (image_dir / A).exists() and not (image_dir / B).exists()
