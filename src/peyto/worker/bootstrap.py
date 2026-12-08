"""Building a ``WorkerContext`` from the environment: shared by peyto-worker and peyto-monitor."""

from __future__ import annotations

import os
import socket
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psycopg

from peyto.features.port import FeatureSource
from peyto.monitor import MetricsSink
from peyto.registry import ModelRegistry
from peyto.worker.context import WorkerContext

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
    workdir_prefix: str = "peyto-worker-",
) -> WorkerContext:
    """The context a handler runs with.

    The scratch directory is ``PEYTO_WORKDIR`` (created if missing), else a fresh temporary
    one; the worker id is ``PEYTO_WORKER_ID``, else ``<host>:<pid>``.

    Raises:
        OSError: If the scratch directory cannot be created.
    """
    workdir = Path(os.environ.get("PEYTO_WORKDIR") or tempfile.mkdtemp(prefix=workdir_prefix))
    workdir.mkdir(parents=True, exist_ok=True)
    return WorkerContext(
        connect=connect,
        features=features,
        registry=registry,
        image_tag=image_tag,
        workdir=workdir,
        worker_id=os.environ.get("PEYTO_WORKER_ID") or f"{socket.gethostname()}:{os.getpid()}",
        sink=sink,
    )
