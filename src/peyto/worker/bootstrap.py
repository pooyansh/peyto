"""Building a ``WorkerContext`` from the environment: shared by peyto-worker and peyto-monitor."""

from __future__ import annotations

import os
import socket
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psycopg

from peyto.executor import build_executor
from peyto.executor.port import Executor
from peyto.executor.profiles import profiles_from_env
from peyto.features.port import FeatureSource
from peyto.lineage import LineageEmitter, emitter_from_env
from peyto.monitor import MetricsSink
from peyto.registry import DepsPolicy, ModelRegistry
from peyto.worker.context import WorkerContext
from peyto.worker.lineage import sink_failure_hook

__all__ = ["ConfigError", "build_context", "connector", "require"]


class ConfigError(Exception):
    """Missing or invalid worker or monitor configuration."""


def require(name: str) -> str:
    """The environment variable ``name``.

    Raises:
        ConfigError: If it is unset or empty.
    """
    value = os.environ.get(name)
    if not value:
        raise ConfigError(f"{name} is not set")
    return value


def connector(dsn: str) -> Callable[[], psycopg.Connection[Any]]:
    """A factory of autocommit connections to ``dsn``."""

    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(dsn, autocommit=True)

    return connect


def build_context(
    connect: Callable[[], psycopg.Connection[Any]],
    *,
    features: FeatureSource,
    registry: ModelRegistry,
    image_tag: str | None,
    sink: MetricsSink | None = None,
    deps_policy: DepsPolicy = "warn",
    lineage: LineageEmitter | None = None,
    executor: Executor | None = None,
    workdir_prefix: str = "peyto-worker-",
) -> WorkerContext:
    """The context a handler runs with.

    The scratch directory is ``PEYTO_WORKDIR`` (created if missing), else a fresh temporary
    one; the worker id is ``PEYTO_WORKER_ID``, else ``<host>:<pid>``. Unless ``lineage`` is
    given, the lineage emitter comes from ``OPENLINEAGE_URL`` / ``OPENLINEAGE_FILE_DIR`` (none
    set: lineage off); failed deliveries are recorded on ``sink`` when there is one. Model runs
    go to ``executor``, else to the backend ``PEYTO_EXECUTOR`` names (default ``inprocess``),
    with run directories under ``PEYTO_RUNS_DIR`` (default ``<workdir>/runs``) and the compute
    profiles of ``PEYTO_EXECUTOR_PROFILES``.

    Raises:
        OSError: If the scratch directory cannot be created.
        ConfigError: If lineage is configured but the ``lineage`` extra is not installed, or
            ``PEYTO_EXECUTOR`` names an unknown backend or ``PEYTO_EXECUTOR_PROFILES`` is invalid.
    """
    workdir = Path(os.environ.get("PEYTO_WORKDIR") or tempfile.mkdtemp(prefix=workdir_prefix))
    workdir.mkdir(parents=True, exist_ok=True)
    if lineage is None:
        try:
            lineage = emitter_from_env(on_failure=sink_failure_hook(sink) if sink else None)
        except ImportError as exc:
            raise ConfigError(
                f"lineage is configured but the 'lineage' extra is missing: {exc}"
            ) from exc
    if executor is None:
        try:
            executor = build_executor(os.environ)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    runs_dir = Path(os.environ.get("PEYTO_RUNS_DIR") or workdir / "runs")
    try:
        profiles = profiles_from_env(os.environ)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return WorkerContext(
        connect=connect,
        features=features,
        registry=registry,
        image_tag=image_tag,
        workdir=workdir,
        worker_id=os.environ.get("PEYTO_WORKER_ID") or f"{socket.gethostname()}:{os.getpid()}",
        sink=sink,
        deps_policy=deps_policy,
        lineage=lineage,
        executor=executor,
        runs_dir=runs_dir,
        profiles=profiles,
    )
