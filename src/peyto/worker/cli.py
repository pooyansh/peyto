"""peyto-worker: claim and run jobs from one queue."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import socket
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import psycopg

from peyto.features.postgres import PostgresFeatureSource
from peyto.registry import FilesystemRegistry, ModelRegistry, ReadOnlyRegistry
from peyto.worker.context import WorkerContext
from peyto.worker.loop import run, run_once

__all__ = ["ConfigError", "build_registry", "main"]

EXIT_BAD_CONFIG = 2
MLFLOW_PREFIXES = ("http", "sqlite", "postgresql")


class ConfigError(Exception):
    """Missing or invalid worker configuration."""


def build_registry(uri: str) -> ModelRegistry:
    """``file:///abs/path`` -> filesystem registry; http/sqlite/postgresql -> MLflow."""
    if uri.startswith("file://"):
        return FilesystemRegistry(Path(unquote(urlparse(uri).path)))
    if uri.startswith(MLFLOW_PREFIXES):
        from peyto.registry.mlflow import MlflowRegistry

        return MlflowRegistry(uri)
    raise ConfigError(f"unsupported PEYTO_REGISTRY: {uri!r}")


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ConfigError(f"{name} is not set")
    return value


def _build_context(queue: str, image_tag: str | None) -> WorkerContext:
    app_dsn = _require("PEYTO_APP_DSN")
    features_dsn = _require("PEYTO_FEATURES_DSN")
    registry = build_registry(_require("PEYTO_REGISTRY"))
    if queue == "inference":
        registry = ReadOnlyRegistry(registry)
    workdir = Path(os.environ.get("PEYTO_WORKDIR") or tempfile.mkdtemp(prefix="peyto-worker-"))
    workdir.mkdir(parents=True, exist_ok=True)
    worker_id = os.environ.get("PEYTO_WORKER_ID") or f"{socket.gethostname()}:{os.getpid()}"
    features_conn: psycopg.Connection[Any] = psycopg.connect(features_dsn, autocommit=True)
    return WorkerContext(
        connect=lambda: psycopg.connect(app_dsn, autocommit=True),
        features=PostgresFeatureSource(features_conn),
        registry=registry,
        image_tag=image_tag,
        workdir=workdir,
        worker_id=worker_id,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="peyto-worker", description=__doc__)
    parser.add_argument("--queue", choices=["experiment", "inference"], required=True)
    parser.add_argument("--image-tag", default=os.environ.get("PEYTO_IMAGE_TAG"))
    parser.add_argument("--exit-when-idle", action="store_true")
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument("--once", action="store_true", help="process at most one job")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the process exit code (0 ok, 2 bad config)."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        ctx = _build_context(args.queue, args.image_tag)
    except (ConfigError, psycopg.Error, OSError) as exc:
        print(f"peyto-worker: bad config: {exc}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    if args.once:
        run_once(ctx, args.queue)
    else:
        run(ctx, args.queue, stop=stop, poll=args.poll, exit_when_idle=args.exit_when_idle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
