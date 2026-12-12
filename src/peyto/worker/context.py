"""Worker context shared by every handler, and the handler signature."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg

from peyto.executor.inprocess import InProcessExecutor
from peyto.executor.port import Executor, ResourceProfile
from peyto.executor.profiles import parse as parse_profiles
from peyto.features import FeatureSource
from peyto.jobqueue.client import Lease
from peyto.jobqueue.lease import LeaseKeeper
from peyto.lineage import LineageEmitter, NoopEmitter
from peyto.monitor import MetricsSink
from peyto.plugins.catalog import PluginCatalog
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
        executor: Where model runs (fit, predict, backtest folds) happen; in-process by default.
        runs_dir: Where file-based executors keep run directories (``PEYTO_RUNS_DIR``);
            ``<workdir>/runs`` when unset.
        catalog: Installed plugins and the model images in ``core.model_images``; built from
            ``connect`` when not given.
        profiles: The compute profiles by name (``PEYTO_EXECUTOR_PROFILES``); ``default`` only
            when not given.
        detaching: Set when the worker is stopping and leaves detachable runs running.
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
    executor: Executor = field(default_factory=InProcessExecutor)
    runs_dir: Path | None = None
    catalog: PluginCatalog | None = None
    profiles: Mapping[str, ResourceProfile] = field(default_factory=lambda: parse_profiles(None))
    detaching: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        if self.runs_dir is None:
            object.__setattr__(self, "runs_dir", self.workdir / "runs")
        if self.catalog is None:
            object.__setattr__(self, "catalog", PluginCatalog(self.connect))

    @property
    def plugins(self) -> PluginCatalog:
        """The plugin catalog."""
        assert self.catalog is not None  # set in __post_init__
        return self.catalog

    @property
    def runs_root(self) -> Path:
        """The directory holding run directories."""
        assert self.runs_dir is not None  # set in __post_init__
        return self.runs_dir


Handler = Callable[[WorkerContext, psycopg.Connection[Any], Lease, LeaseKeeper], None]
"""A handler must end the job itself: finish, defer, or publish."""
