"""A scripted executor and clock for the wait loop and the model operations."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar

from peyto.executor.port import (
    ImageRef,
    PreparedRun,
    RunHandle,
    RunOutcome,
    RunStatus,
)

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)


def make_handle(*, started_at: datetime = NOW, kind: str = "fake") -> RunHandle:
    """A handle for a fake run."""
    return RunHandle(
        kind=kind,
        role="train",
        run_key="a" * 32,
        launch_id="b" * 16,
        ref="fake-1",
        run_dir="/runs/x",
        image=None,
        started_at=started_at,
        queue="experiment",
    )


class FakeClock:
    """A clock that moves only when slept on."""

    def __init__(self, start: datetime = NOW) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += timedelta(seconds=seconds)


class FakeExecutor:
    """Reports ``statuses`` in order (the last one repeats) and records kills."""

    kind: ClassVar[str] = "fake"
    detachable: ClassVar[bool] = True
    file_based: ClassVar[bool] = True

    def __init__(self, statuses: list[RunStatus]) -> None:
        self._statuses = list(statuses)
        self.kills: list[tuple[str, str]] = []
        self.polls = 0

    def start(self, run: PreparedRun) -> RunHandle:
        return make_handle()

    def status(self, handle: RunHandle) -> RunStatus:
        self.polls += 1
        if len(self._statuses) > 1:
            return self._statuses.pop(0)
        return self._statuses[0]

    def result(self, handle: RunHandle) -> RunOutcome:
        return RunOutcome()

    def kill(self, handle: RunHandle, reason: str) -> None:
        self.kills.append((handle.run_key, reason))

    def cleanup(self, handle: RunHandle) -> None:
        return None

    def attach(self, data: Mapping[str, Any]) -> RunHandle:
        return RunHandle.from_json(data)

    def check_image(self, image: ImageRef) -> None:
        return None

    def list_runs(self) -> list[RunHandle]:
        return []


RUNNING = RunStatus("running")
EXITED = RunStatus("exited", exit_code=0)
GONE = RunStatus("gone")


QUANTILES = (0.1, 0.5, 0.9)


def make_request(inputs: Any, op: str = "fit", **overrides: Any) -> Any:
    """A seasonal-naive request for ``inputs`` (a ``ForecastInputs``)."""
    from peyto.plugins.seasonal_naive import SeasonalNaive
    from peyto.runner.contract import RunRequest

    fields: dict[str, Any] = {
        "op": op,
        "role": "predict" if op == "predict" else "train",
        "run_key": "c" * 32,
        "model_identity": "inproc:seasonal_naive",
        "plugin": "seasonal_naive",
        "plugin_version": SeasonalNaive.version,
        "params": {"season_length": 5},
        "seed": 1,
        "quantiles": QUANTILES,
        "origin": inputs.origin,
        "targets": inputs.targets,
        "steps_ahead": inputs.steps_ahead,
        "tz": inputs.tz,
    }
    fields.update(overrides)
    return RunRequest(**fields)
