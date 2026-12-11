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

    def one_job(ctx: Any, queue: str, conn: Any) -> bool:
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
