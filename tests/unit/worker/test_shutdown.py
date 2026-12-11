"""SIGTERM (ECS stopTimeout): the worker stops claiming, finishes its job and exits."""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest

from peyto.worker import cli, loop


@pytest.fixture
def restore_signals() -> Iterator[None]:
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def test_stop_set_during_a_job_ends_the_loop_after_that_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stop = threading.Event()
    finished: list[str] = []

    def one_job(ctx: Any, queue: str, conn: Any, drain: Any = None) -> bool:
        stop.set()  # SIGTERM arrives while the job runs
        finished.append("job")  # the job still completes
        return True

    conn = MagicMock(closed=False)
    ctx = MagicMock()
    ctx.connect.return_value = conn
    monkeypatch.setattr(loop, "run_once", one_job)

    loop.run(ctx, "experiment", stop=stop, poll=0.01)

    assert finished == ["job"]  # no second claim
    conn.close.assert_called_once()


def test_sigterm_sets_the_stop_event_the_loop_watches(
    monkeypatch: pytest.MonkeyPatch, restore_signals: None
) -> None:
    seen: dict[str, bool] = {}

    def fake_run(ctx: Any, queue: str, *, stop: threading.Event, **_: Any) -> None:
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)
        seen["stopped"] = stop.is_set()

    ctx = MagicMock()
    monkeypatch.setattr(cli, "resolve_or_exit", lambda: None)
    monkeypatch.setattr(cli, "_build_context", lambda queue, image_tag: ctx)
    monkeypatch.setattr(cli, "run", fake_run)

    assert cli.main(["--queue", "experiment"]) == 0
    assert seen == {"stopped": True}
    ctx.lineage.close.assert_called_once()  # queued lineage events are delivered before exit


def _run_main(monkeypatch: pytest.MonkeyPatch, argv: list[str], seen: dict[str, Any]) -> int:
    def fake_run(ctx: Any, queue: str, *, drain: Any, **_: Any) -> None:
        seen["drain"] = drain

    monkeypatch.setattr(cli, "resolve_or_exit", lambda: None)
    monkeypatch.setattr(cli, "_build_context", lambda queue, image_tag: MagicMock())
    monkeypatch.setattr(cli, "run", fake_run)
    return cli.main(argv)


def test_drain_seconds_defaults_to_90(
    monkeypatch: pytest.MonkeyPatch, restore_signals: None
) -> None:
    monkeypatch.delenv("PEYTO_WORKER_DRAIN_SECONDS", raising=False)
    seen: dict[str, Any] = {}
    assert _run_main(monkeypatch, ["--queue", "experiment"], seen) == 0
    assert seen["drain"]._seconds == 90


def test_drain_seconds_comes_from_the_flag_or_the_env(
    monkeypatch: pytest.MonkeyPatch, restore_signals: None
) -> None:
    monkeypatch.setenv("PEYTO_WORKER_DRAIN_SECONDS", "45")
    seen: dict[str, Any] = {}
    _run_main(monkeypatch, ["--queue", "experiment"], seen)
    assert seen["drain"]._seconds == 45
    _run_main(monkeypatch, ["--queue", "experiment", "--drain-seconds", "0"], seen)
    assert seen["drain"]._seconds == 0


@pytest.mark.parametrize("bad", ["-1", "soon"])
def test_a_bad_drain_value_is_refused(
    monkeypatch: pytest.MonkeyPatch, restore_signals: None, bad: str
) -> None:
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, ["--queue", "experiment", "--drain-seconds", bad], {})
    assert exc.value.code == 2


def test_process_brackets_the_job_with_the_drain(monkeypatch: pytest.MonkeyPatch) -> None:
    lease = MagicMock()
    monkeypatch.setattr(loop, "QueueClient", lambda conn: MagicMock(claim=lambda *a, **k: lease))
    monkeypatch.setattr(loop, "LeaseKeeper", lambda *a, **k: MagicMock())
    monkeypatch.setattr(loop, "emit_start", lambda *a: None)
    monkeypatch.setattr(loop, "emit_start", lambda *a: "START")
    calls: list[str] = []
    monkeypatch.setattr(loop, "emit_end", lambda *a: calls.append("emit_end"))
    monkeypatch.setattr(loop, "_dispatch", lambda *a: None)
    drain = MagicMock()
    drain.job_finished.side_effect = lambda: calls.append("job_finished")
    ctx = MagicMock()
    assert loop._process(ctx, "experiment", MagicMock(), drain) is True
    assert [c[0] for c in drain.method_calls] == ["job_started", "job_finished"]
    assert drain.job_started.call_args.args[2] == "START"  # the drain can emit the end itself
    assert calls == ["job_finished", "emit_end"]  # the drain is told before the terminal event
