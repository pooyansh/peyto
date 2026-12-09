"""The monitoring failure hook writes one data check per interval, not one per event."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from peyto.lineage import EventType, RunEvent
from peyto.worker.lineage import sink_failure_hook


class Sink:
    def __init__(self) -> None:
        self.checks: list[Any] = []

    def write_data_checks(self, checks: list[Any]) -> None:
        self.checks.extend(checks)


def _event() -> RunEvent:
    return RunEvent(EventType.START, datetime.now(UTC), "r1", "spec.predict", "predict")


def test_failures_inside_the_interval_are_counted_into_the_next_check() -> None:
    sink = Sink()
    now = [0.0]
    hook = sink_failure_hook(sink, timedelta(seconds=60), lambda: now[0])  # type: ignore[arg-type]
    for _ in range(3):
        hook(_event(), RuntimeError("down"))
    assert [c.value for c in sink.checks] == [1.0]  # the first is written at once
    now[0] = 61.0
    hook(_event(), RuntimeError("down"))
    assert [c.value for c in sink.checks] == [1.0, 3.0]  # the two in between plus this one
    assert sink.checks[1].check == "lineage_emit_failed" and sink.checks[1].spec == "spec"
