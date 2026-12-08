"""peyto-monitor: the checks loop and the ``monitoring`` queue worker in one process.

The checks loop runs every ``--interval`` seconds: all checks and the alert rules, the decay
retrain trigger and auto-promotion, then the ``monitor`` heartbeat row (the dead man's switch
input: an external probe alerts when its age grows). The claim loop is the ordinary worker
loop on the ``monitoring`` queue with the evaluate handler. SIGTERM / SIGINT stop both.

Environment
    ``PEYTO_MONITOR_DSN``       Postgres as ``monitor_role`` (required).
    ``PEYTO_MONITOR_API_DSN``   Postgres as ``api_role``: creates decay retrain chains and
                                promotes (optional; without it decay retrain is off).
    ``PEYTO_AUTO_PROMOTION``    ``promotion: auto`` rules may promote (default on).
    ``PEYTO_FEATURE_SOURCE`` ... the feature source of the evaluate handler and skew check.
    ``PEYTO_MONITOR_ONLINE_USER``  Feast login for online-store reads (default ``feast_serve``);
                                the skew check runs only with ``PEYTO_FEATURE_SOURCE=feast``.
    ``PEYTO_REGISTRY`` ...      the model registry (auto-promotion moves its aliases).
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import signal
import socket
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg

from peyto.features.factory import FEATURE_SOURCE_ENV, build_feast_store, build_feature_source
from peyto.features.online import FeastOnlineSource
from peyto.features.port import FeatureSource
from peyto.monitor.alerts import PostgresAlertStore, WebhookNotifier
from peyto.monitor.checks.base import Check, stored_specs
from peyto.monitor.checks.deadlines import DeadlineMissedCheck
from peyto.monitor.checks.freshness import OnlineFreshnessCheck
from peyto.monitor.checks.jobs import HeartbeatAgeCheck, JobFailedCheck, QueueAgeCheck
from peyto.monitor.checks.skew import OnlineSkewCheck
from peyto.monitor.decay import DecayRetrain, auto_promotion_enabled
from peyto.monitor.rules import ConfigError as MonitoringConfigError
from peyto.monitor.rules import RuleEngine, load_monitoring_file
from peyto.monitor.sink import MetricsSink, PostgresSink
from peyto.registry import ModelRegistry, ReadOnlyRegistry, RegistrySettings, build_registry
from peyto.worker.context import WorkerContext
from peyto.worker.loop import run as run_worker

__all__ = ["HEARTBEAT_COMPONENT", "ConfigError", "MonitorLoop", "main"]

log = logging.getLogger(__name__)

HEARTBEAT_COMPONENT = "monitor"
QUEUE = "monitoring"
DSN_ENV = "PEYTO_MONITOR_DSN"
API_DSN_ENV = "PEYTO_MONITOR_API_DSN"
ONLINE_USER_ENV = "PEYTO_MONITOR_ONLINE_USER"
DEFAULT_ONLINE_USER = "feast_serve"
DEFAULT_INTERVAL_S = 60.0
DEFAULT_POLL_S = 2.0
EXIT_BAD_CONFIG = 2


class ConfigError(Exception):
    """Missing or invalid monitor configuration."""


@dataclass
class MonitorLoop:
    """One checks cycle, repeated: rule engine, decay retrain, heartbeat.

    Attributes:
        connect: Opens a ``monitor_role`` connection (autocommit).
        engine: Alert rules and state.
        checks: The checks the engine runs each cycle.
        decay: Decay retrain and auto-promotion, or None when it is off.
        sink: Receives the heartbeat.
        clock: Current time (injectable for tests).
    """

    connect: Callable[[], psycopg.Connection[Any]]
    engine: RuleEngine
    checks: Sequence[Check]
    decay: DecayRetrain | None
    sink: MetricsSink
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)

    def cycle(self) -> None:
        """Run everything once. The heartbeat is written last and only when the cycle ran, so a
        stuck or crashing loop shows as a growing heartbeat age."""
        with contextlib.closing(self.connect()) as conn:
            specs = stored_specs(conn)  # loaded once: every check and the decay trigger share it
            self.engine.run_cycle(conn, self.checks, specs)
            if self.decay is not None:
                self.decay.run_cycle(conn, self.clock(), specs)
        self.sink.heartbeat(HEARTBEAT_COMPONENT, {"checks": len(self.checks)})

    def run(self, stop: threading.Event, interval: float) -> None:
        """Cycle until ``stop`` is set.

        Raises:
            psycopg.Error: When the database fails; the process then exits and its supervisor
                restarts it (the alert state lives in Postgres, so nothing is lost).
        """
        while not stop.is_set():
            self.cycle()
            stop.wait(interval)


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ConfigError(f"{name} is not set")
    return value


def _connector(dsn: str) -> Callable[[], psycopg.Connection[Any]]:
    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(dsn, autocommit=True)

    return connect


def _online_source() -> FeastOnlineSource:
    env = {**os.environ, "FEAST_PG_USER": os.environ.get(ONLINE_USER_ENV, DEFAULT_ONLINE_USER)}
    return FeastOnlineSource(build_feast_store(env))


def _checks(features: FeatureSource) -> list[Check]:
    checks: list[Check] = [
        JobFailedCheck(),
        HeartbeatAgeCheck(),
        QueueAgeCheck(),
        DeadlineMissedCheck(),
        OnlineFreshnessCheck(),
    ]
    if os.environ.get(FEATURE_SOURCE_ENV) == "feast":
        checks.append(OnlineSkewCheck(_online_source(), features))
    else:
        log.info("online skew check is off: it needs %s=feast", FEATURE_SOURCE_ENV)
    return checks


def _decay(registry: ModelRegistry) -> DecayRetrain | None:
    api_dsn = os.environ.get(API_DSN_ENV)
    if not api_dsn:
        log.warning("%s is not set: decay-triggered retrain is off", API_DSN_ENV)
        return None
    return DecayRetrain(_connector(api_dsn), registry, auto_promotion=auto_promotion_enabled())


def build(config_path: Path) -> tuple[MonitorLoop, WorkerContext]:
    """Build both loops from the environment and ``config_path``.

    Raises:
        ConfigError: If a setting is missing or invalid.
        psycopg.Error: If the database cannot be reached.
    """
    dsn = _require(DSN_ENV)
    try:
        config = load_monitoring_file(config_path)
        registry = build_registry(RegistrySettings.from_env())
        features = build_feature_source()  # probes the database: bad config exits 2
    except (MonitoringConfigError, ValueError, OSError) as exc:
        raise ConfigError(str(exc)) from exc
    connect = _connector(dsn)
    sink = PostgresSink(connect)  # the claim loop's, on its own thread
    loop_sink = PostgresSink(connect, reuse_connection=True)  # checks and heartbeat: one connection
    alert_conn = connect()
    engine = RuleEngine(config, PostgresAlertStore(alert_conn), WebhookNotifier(), loop_sink)
    workdir = Path(os.environ.get("PEYTO_WORKDIR") or tempfile.mkdtemp(prefix="peyto-monitor-"))
    workdir.mkdir(parents=True, exist_ok=True)
    ctx = WorkerContext(
        connect=connect,
        features=features,
        registry=ReadOnlyRegistry(registry),
        image_tag=os.environ.get("PEYTO_IMAGE_TAG"),
        workdir=workdir,
        worker_id=os.environ.get("PEYTO_WORKER_ID") or f"{socket.gethostname()}:{os.getpid()}",
        sink=sink,
    )
    loop = MonitorLoop(connect, engine, _checks(features), _decay(registry), loop_sink)
    return loop, ctx


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="peyto-monitor", description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True, help="monitoring.yaml")
    parser.add_argument(
        "--interval",
        type=float,
        default=float(os.environ.get("PEYTO_MONITOR_INTERVAL", DEFAULT_INTERVAL_S)),
        help="seconds between check cycles",
    )
    parser.add_argument("--poll", type=float, default=DEFAULT_POLL_S, help="claim-loop poll (s)")
    parser.add_argument("--once", action="store_true", help="run one check cycle and exit")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the exit code (0 ok, 1 database error, 2 bad config)."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        loop, ctx = build(args.config)
    except (ConfigError, psycopg.Error) as exc:
        print(f"peyto-monitor: bad config: {exc}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    if args.once:
        loop.cycle()
        return 0
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    claimer = threading.Thread(
        target=run_worker,
        args=(ctx, QUEUE),
        kwargs={"stop": stop, "poll": args.poll},
        name="monitoring-claim-loop",
    )
    claimer.start()
    try:
        loop.run(stop, args.interval)
    except psycopg.Error:
        log.exception("monitor stopped: database error")
        return 1
    finally:
        stop.set()
        claimer.join()
    return 0


if __name__ == "__main__":
    sys.exit(main())
