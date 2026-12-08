"""``peyto-scheduler``: the built-in scheduler loop, a one-shot tick, or a backfill."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from peyto.scheduler.client import ApiClient, ApiError
from peyto.scheduler.state import FireState
from peyto.scheduler.tick import BackfillError, backfill, run_tick
from peyto.timegrid import parse_duration, require_aware

__all__ = ["main", "read_key"]

log = logging.getLogger(__name__)

DEFAULT_API = "http://localhost:8000"
DEFAULT_KEY_ENV = "PEYTO_SCHEDULER_KEY"
DEFAULT_TICK = "60s"
DEFAULT_CATCH_UP = "1h"
EXIT_USAGE = 2
EXIT_FAILED = 1


def read_key(key_env: str, key_file: str | None) -> str | None:
    """The API key: the environment variable when set, else the first line of the key file.

    The file is read on every call, so a key dropped in after start-up (or rotated) is picked
    up on the next tick without a restart.
    """
    value = os.environ.get(key_env, "").strip()
    if value:
        return value
    if key_file:
        try:
            lines = Path(key_file).read_text(encoding="utf-8").strip().splitlines()
        except OSError:
            return None
        return lines[0].strip() if lines else None
    return None


def _parser() -> argparse.ArgumentParser:
    env = os.environ.get
    parser = argparse.ArgumentParser(
        prog="peyto-scheduler",
        description="Fire run and retrain chains through the peyto API (SCH-1..SCH-4).",
    )
    parser.add_argument("--api", default=env("PEYTO_SCHEDULER_API", DEFAULT_API), help="API URL")
    parser.add_argument("--key-env", default=DEFAULT_KEY_ENV, help="variable holding the API key")
    parser.add_argument(
        "--key-file",
        default=env("PEYTO_SCHEDULER_KEY_FILE"),
        help="file holding the API key when the variable is unset",
    )
    parser.add_argument(
        "--tick",
        default=env("PEYTO_SCHEDULER_TICK", DEFAULT_TICK),
        help="time between ticks (e.g. 60s)",
    )
    parser.add_argument(
        "--catch-up",
        default=env("PEYTO_SCHEDULER_CATCH_UP", DEFAULT_CATCH_UP),
        help="how far back a missed run is still fired after downtime (e.g. 1h)",
    )
    parser.add_argument(
        "--state",
        default=env("PEYTO_SCHEDULER_STATE"),
        help="JSON file remembering the last fired instants (optional; an optimisation only)",
    )
    parser.add_argument("--once", action="store_true", help="run one tick and exit")
    parser.add_argument("--backfill", metavar="SPEC", help="one chain per grid period of SPEC")
    parser.add_argument("--start", help="backfill window start (ISO 8601 with offset)")
    parser.add_argument("--end", help="backfill window end, exclusive")
    parser.add_argument("--rule", help="the on: period rule to backfill, if the spec has several")
    return parser


def _aware(text: str | None, flag: str, parser: argparse.ArgumentParser) -> datetime:
    if text is None:
        parser.error(f"--backfill needs {flag}")
    try:
        value = datetime.fromisoformat(text)
        require_aware(value)
    except ValueError:
        parser.error(f"{flag} must be an ISO 8601 instant with a UTC offset, got {text!r}")
    return value


def _duration(text: str, flag: str, parser: argparse.ArgumentParser) -> timedelta:
    try:
        return parse_duration(text)
    except ValueError as exc:
        parser.error(f"{flag}: {exc}")


def _client(args: argparse.Namespace) -> ApiClient | None:
    key = read_key(args.key_env, args.key_file)
    return ApiClient(args.api, key) if key else None


def _backfill(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    start, end = _aware(args.start, "--start", parser), _aware(args.end, "--end", parser)
    client = _client(args)
    if client is None:
        print(f"peyto-scheduler: no API key in ${args.key_env} or --key-file", file=sys.stderr)
        return EXIT_USAGE
    try:
        results = backfill(client, args.backfill, start, end, args.rule)
    except BackfillError as exc:
        print(f"peyto-scheduler: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except ApiError as exc:
        print(f"peyto-scheduler: backfill stopped: {exc}", file=sys.stderr)
        return EXIT_FAILED
    created = sum(r.created for r in results)
    print(f"backfill {args.backfill}: {len(results)} chains ({created} new)")
    return 0


def _loop(args: argparse.Namespace, tick: timedelta, catch_up: timedelta) -> int:
    state = FireState(Path(args.state) if args.state else None)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    log.info("scheduler up: api=%s tick=%s catch_up=%s", args.api, tick, catch_up)
    while not stop.is_set():
        client = _client(args)
        if client is None:
            log.warning("no API key in $%s or %s; idle", args.key_env, args.key_file)
            if args.once:
                return EXIT_USAGE
        else:
            try:
                report = run_tick(client, state, datetime.now(UTC), catch_up)
            except ApiError as exc:
                log.error("tick failed: %s", exc)
                if args.once:
                    return EXIT_FAILED
            else:
                log.info("tick: %s", report)
                if args.once:
                    return EXIT_FAILED if report.unavailable else 0
        stop.wait(tick.total_seconds())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``peyto-scheduler``; returns the process exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tick = _duration(args.tick, "--tick", parser)
    catch_up = _duration(args.catch_up, "--catch-up", parser)
    if args.backfill:
        return _backfill(args, parser)
    return _loop(args, tick, catch_up)


if __name__ == "__main__":
    sys.exit(main())
