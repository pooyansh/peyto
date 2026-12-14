"""peyto-worker: claim and run jobs from one queue."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from datetime import timedelta

import psycopg

from peyto.config.secrets import resolve_or_exit
from peyto.executor import is_detachable
from peyto.executor.sweep import (
    DEFAULT_GRACE_SECONDS,
    DEFAULT_RETENTION_HOURS,
    run_sweeper,
)
from peyto.features.factory import build_feature_source
from peyto.monitor import PostgresSink
from peyto.promotion.champion import DbChampionRegistry, postgres_champion_lookup
from peyto.registry import ModelRegistry, ReadOnlyRegistry, RegistrySettings, build_registry
from peyto.worker.bootstrap import ConfigError, build_context, connector, require
from peyto.worker.context import WorkerContext
from peyto.worker.drain import DEFAULT_DRAIN_SECONDS, Drain
from peyto.worker.loop import run, run_once

__all__ = ["ConfigError", "main"]

EXIT_BAD_CONFIG = 2


def _build_context(queue: str, image_tag: str | None) -> WorkerContext:
    connect = connector(require("PEYTO_APP_DSN"))
    try:
        settings = RegistrySettings.from_env()
        registry: ModelRegistry = DbChampionRegistry(
            build_registry(settings), postgres_champion_lookup(connect)
        )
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


def _start_sweeper(ctx: WorkerContext, stop: threading.Event) -> None:
    """Sweep this deployment's model runs (one sweeper wins the advisory lock per round)."""
    grace = int(os.environ.get("PEYTO_RUN_GRACE_SECONDS", DEFAULT_GRACE_SECONDS))
    hours = int(os.environ.get("PEYTO_RUN_DIR_RETENTION_HOURS", DEFAULT_RETENTION_HOURS))
    run_sweeper(ctx, stop, grace=timedelta(seconds=grace), retention=timedelta(hours=hours))


def _drain_seconds(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="peyto-worker", description=__doc__)
    parser.add_argument("--queue", choices=["experiment", "inference", "monitoring"], required=True)
    parser.add_argument("--image-tag", default=os.environ.get("PEYTO_IMAGE_TAG"))
    parser.add_argument("--exit-when-idle", action="store_true")
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument(
        "--drain-seconds",
        type=_drain_seconds,
        default=os.environ.get("PEYTO_WORKER_DRAIN_SECONDS", str(DEFAULT_DRAIN_SECONDS)),
        help="on SIGTERM, let the running job finish this long, then hand it back (0 = at once)",
    )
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
    drain = Drain(ctx, seconds=args.drain_seconds)
    ctx.attach_drain(drain)
    if is_detachable(ctx.executor.kind):
        _start_sweeper(ctx, drain.stop)
    drain.start()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: drain.request_stop())
    try:
        if args.once:
            run_once(ctx, args.queue, drain=drain)
        else:
            run(
                ctx,
                args.queue,
                stop=drain.stop,
                poll=args.poll,
                exit_when_idle=args.exit_when_idle,
                drain=drain,
            )
    finally:
        ctx.lineage.close()  # deliver queued events before the process exits
    return 0


if __name__ == "__main__":
    sys.exit(main())
