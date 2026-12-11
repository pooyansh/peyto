"""LeaseKeeper.abandon: handlers fail their next check, and a stuck heartbeat cannot block it."""

from __future__ import annotations

import threading
import time
from typing import Any
from unittest.mock import MagicMock

import pytest

from peyto.jobqueue.client import Lease, LeaseLost
from peyto.jobqueue.lease import LeaseKeeper


def _lease() -> Lease:
    return MagicMock()


class BlockingCursor:
    def __init__(self, gate: threading.Event, entered: threading.Event) -> None:
        self._gate, self._entered = gate, entered

    def __enter__(self) -> BlockingCursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, *_: Any) -> None:
        self._entered.set()
        self._gate.wait(10)  # a database call that never answers

    def fetchone(self) -> dict[str, bool]:
        return {"heartbeat_job": True}


def test_after_abandon_check_raises_lease_lost() -> None:
    conn = MagicMock()
    keeper = LeaseKeeper(lambda: conn, _lease(), interval=60)
    keeper.start()
    keeper.check()  # fine while held
    keeper.abandon()
    with pytest.raises(LeaseLost):
        keeper.check()
    assert keeper.lost is True


def test_abandon_returns_even_when_a_heartbeat_is_stuck_in_the_database() -> None:
    gate, entered = threading.Event(), threading.Event()
    conn = MagicMock()
    conn.cursor.side_effect = lambda **_: BlockingCursor(gate, entered)
    keeper = LeaseKeeper(lambda: conn, _lease(), interval=0.01)
    keeper.start()
    assert entered.wait(5)  # the heartbeat is now blocked
    began = time.monotonic()
    keeper.abandon(timeout=0.2)
    assert time.monotonic() - began < 2
    with pytest.raises(LeaseLost):
        keeper.check()
    gate.set()  # let the stuck thread finish
