"""The lineage port: run events and the ``LineageEmitter`` protocol.

Everything else in the platform depends on this module only; the OpenLineage client lives behind
the adapters in :mod:`peyto.lineage.emitters`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol, runtime_checkable

__all__ = [
    "DatasetRef",
    "EventType",
    "FailureHook",
    "ForecastManifest",
    "LineageEmitter",
    "NoopEmitter",
    "ParentRun",
    "RunEvent",
]


class EventType(StrEnum):
    """OpenLineage event states the platform emits.

    ``ABORT`` ends an attempt that neither succeeded nor failed: a deferral or a lost lease.
    """

    START = "START"
    COMPLETE = "COMPLETE"
    FAIL = "FAIL"
    ABORT = "ABORT"


@dataclass(frozen=True)
class DatasetRef:
    """A dataset an attempt reads or writes.

    Attributes:
        namespace: Data source, e.g. ``postgres://postgres:5432`` or ``feast://forecasting``.
        name: Name within the namespace, e.g. ``forecast_app.forecast.forecasts``.
        version: Version label (a model version number), when the dataset has one.
    """

    namespace: str
    name: str
    version: str | None = None


@dataclass(frozen=True)
class ParentRun:
    """The run this one descends from (a train run's backtest)."""

    run_id: str
    job_name: str


@dataclass(frozen=True)
class ForecastManifest:
    """Content of the ``forecastManifest`` run facet; unknown fields stay ``None``."""

    spec_name: str | None = None
    spec_version: int | None = None
    spec_hash: str | None = None
    plugin: str | None = None
    plugin_version: str | None = None
    image_tag: str | None = None
    feast_repo_sha: str | None = None
    model_version: int | None = None
    seed: int | None = None
    attempt: int | None = None
    previous_version: int | None = None


@dataclass(frozen=True)
class RunEvent:
    """One lineage event of one run (attempt).

    Attributes:
        event_type: The state reported.
        event_time: When it happened (timezone-aware).
        run_id: ``core.runs.id`` of the attempt (a fresh UUID for promotions).
        job_name: ``{spec}.{kind}``.
        job_type: The job kind, for the ``jobType`` facet.
        nominal_time: The forecast origin, when the job has one.
        parent: The run this one descends from.
        inputs: Datasets read.
        outputs: Datasets written.
        manifest: The ``forecastManifest`` facet.
        model_selection: ``champion``, ``explicit`` or ``rerun`` (the ``modelSelection`` facet).
        error: Failure message (``errorMessage`` facet) on FAIL and ABORT.
    """

    event_type: EventType
    event_time: datetime
    run_id: str
    job_name: str
    job_type: str
    nominal_time: datetime | None = None
    parent: ParentRun | None = None
    inputs: tuple[DatasetRef, ...] = ()
    outputs: tuple[DatasetRef, ...] = ()
    manifest: ForecastManifest | None = None
    model_selection: str | None = None
    error: str | None = None


FailureHook = Callable[["RunEvent", Exception], None]
"""Called with the event and the error when a delivery fails."""


@runtime_checkable
class LineageEmitter(Protocol):
    """Destination for run events. Emission never raises and never blocks the caller."""

    @property
    def failures(self) -> int:
        """Events that could not be delivered so far (``lineage_emit_failed``)."""
        ...

    def emit(self, event: RunEvent) -> None:
        """Hand ``event`` over for delivery."""
        ...

    def flush(self, timeout: float = 5.0) -> None:
        """Wait up to ``timeout`` seconds for queued events to be delivered."""
        ...

    def close(self) -> None:
        """Flush and release resources."""
        ...


class NoopEmitter:
    """Drops every event (lineage off)."""

    @property
    def failures(self) -> int:
        """Always 0."""
        return 0

    def emit(self, event: RunEvent) -> None:
        """Do nothing."""

    def flush(self, timeout: float = 5.0) -> None:
        """Do nothing."""

    def close(self) -> None:
        """Do nothing."""
