"""peyto-worker: claim and run jobs from one queue."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading

import psycopg

from peyto.config.secrets import resolve_or_exit
from peyto.features.factory import build_feature_source
from peyto.monitor import PostgresSink
from peyto.registry import ReadOnlyRegistry, RegistrySettings, build_registry
from peyto.worker.bootstrap import ConfigError, build_context, connector, require
from peyto.worker.context import WorkerContext
from peyto.worker.loop import run, run_once

__all__ = ["ConfigError", "main"]

EXIT_BAD_CONFIG = 2


def _build_context(queue: str, image_tag: str | None) -> WorkerContext:
    connect = connector(require("PEYTO_APP_DSN"))
    try:
        settings = RegistrySettings.from_env()
        registry = build_registry(settings)
        features = build_feature_source()  # probes the database: bad config exits 2
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if queue in ("inference", "monitoring"):
        registry = ReadOnlyRegistry(registry)
    return build_context(
        connect,
        features=features,
        registry=registry,
        image_tag=image_tag,
        deps_policy=settings.deps_check,
        sink=PostgresSink(connect) if queue == "monitoring" else None,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="peyto-worker", description=__doc__)
    parser.add_argument("--queue", choices=["experiment", "inference", "monitoring"], required=True)
    parser.add_argument("--image-tag", default=os.environ.get("PEYTO_IMAGE_TAG"))
    parser.add_argument("--exit-when-idle", action="store_true")
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument("--once", action="store_true", help="process at most one job")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the process exit code (0 ok, 2 bad config)."""
    resolve_or_exit()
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
    try:
        if args.once:
            run_once(ctx, args.queue)
        else:
            run(ctx, args.queue, stop=stop, poll=args.poll, exit_when_idle=args.exit_when_idle)
    finally:
        ctx.lineage.close()  # deliver queued events before the process exits
    return 0


if __name__ == "__main__":
    sys.exit(main())
