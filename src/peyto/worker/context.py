"""Worker context shared by every handler, and the handler signature."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg

from peyto.features import FeatureSource
from peyto.jobqueue.client import Lease
from peyto.jobqueue.lease import LeaseKeeper
from peyto.lineage import LineageEmitter, NoopEmitter
from peyto.monitor import MetricsSink
from peyto.registry import DepsPolicy, ModelRegistry
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecVersion

__all__ = ["Handler", "WorkerContext"]


@dataclass(frozen=True)
class WorkerContext:
    """Everything a handler needs besides the claimed job.

    Attributes:
        connect: Opens a connection on the app DSN (queue, keeper and publish).
        features: Point-in-time feature source.
        registry: Model registry (read-only on the inference queue).
        image_tag: Container image tag, recorded in manifests.
        workdir: Scratch directory for model artifacts.
        worker_id: Identity used in the lease token.
        sink: Monitoring output (the ``monitoring`` queue's handlers); None elsewhere.
        deps_policy: What to do when a model version's recorded dependencies differ from the
            installed ones (``PEYTO_DEPS_CHECK``).
        lineage: Where run events go (START on claim, a terminal event at the end).
        spec_cache: Pinned spec versions already read (a job's handler and its lineage events
            share one read); filled and read by ``peyto.worker.specs``.
    """

    connect: Callable[[], psycopg.Connection[Any]]
    features: FeatureSource
    registry: ModelRegistry
    image_tag: str | None
    workdir: Path
    worker_id: str
    sink: MetricsSink | None = None
    deps_policy: DepsPolicy = "warn"
    lineage: LineageEmitter = field(default_factory=NoopEmitter)
    spec_cache: dict[tuple[str, int], tuple[SpecVersion, ForecastSpec]] = field(
        default_factory=dict
    )


Handler = Callable[[WorkerContext, psycopg.Connection[Any], Lease, LeaseKeeper], None]
"""A handler must end the job itself: finish, defer, or publish."""
