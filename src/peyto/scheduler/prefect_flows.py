"""Optional Prefect profile: one deployment per schedule rule, the same planner and API calls.

This module is the only one that imports Prefect, and nothing in ``peyto.scheduler`` imports it,
so the platform image (which has no Prefect) never loads it. Install the extra to use it:
``pip install 'peyto[prefect]'``.

A flow run does what one built-in tick does for one rule: ``run_rule`` plans with the same
``due_fires`` (all rules of the spec, so RET-5 holds) and sends with the same
``ApiClient.post_chain``. Prefect only owns the timing:

* cron rules (cron evaluate rules and cron retrain rules) get a Prefect cron schedule with the
  rule's own cron and time zone; the flow run plans the window ``(t - 1 minute, t]``, with ``t``
  the scheduled start of the run;
* ``on: period`` rules have no cron, so their deployment polls on an interval and plans the
  window ``(t - 2 * poll, t]``. Overlapping windows are harmless: the API collapses a repeat.

The deployments are built from ``GET /v1/schedules`` when the process starts; restart it after
a spec's rules change.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any

try:
    from prefect import flow, serve
    from prefect.runtime import flow_run
    from prefect.schedules import Cron, Interval
except ImportError as exc:  # pragma: no cover - exercised through a subprocess test
    raise ImportError(
        "peyto.scheduler.prefect_flows needs Prefect: install it with 'pip install peyto[prefect]'"
    ) from exc

from peyto.config.secrets import resolve_or_exit
from peyto.scheduler.cli import DEFAULT_API, DEFAULT_KEY_ENV, MODE_ENV, PREFECT_MODE, read_key
from peyto.scheduler.client import ApiClient, ApiUnavailable
from peyto.scheduler.plan import Schedule
from peyto.scheduler.tick import run_rule

__all__ = ["build_deployments", "fetch_deployments", "fire_rule", "main"]

log = logging.getLogger(__name__)

DEFAULT_POLL_SECONDS = 60
CRON_CATCH_UP = timedelta(minutes=1)
FLOW_RETRIES = 2
FLOW_RETRY_DELAY_SECONDS = 30
TAG = "peyto"


@flow(retries=FLOW_RETRIES, retry_delay_seconds=FLOW_RETRY_DELAY_SECONDS)
def fire_rule(
    api_url: str, spec: str, rule: str, catch_up_seconds: float, key_env: str = DEFAULT_KEY_ENV
) -> dict[str, Any]:
    """One flow run of one rule: plan its window and create the chains through the API.

    Raises:
        ApiUnavailable: If the API cannot be reached (Prefect then retries the run).
        RuntimeError: If no API key is available.
    """
    key = read_key(key_env, os.environ.get("PEYTO_SCHEDULER_KEY_PATH"))
    if key is None:
        raise RuntimeError(f"no API key in ${key_env} or $PEYTO_SCHEDULER_KEY_PATH")
    scheduled = flow_run.scheduled_start_time
    now = scheduled.astimezone(UTC) if scheduled is not None else datetime.now(UTC)
    client = ApiClient(api_url, key)
    try:
        report = run_rule(client, spec, rule, now, timedelta(seconds=catch_up_seconds))
    finally:
        client.close()
    log.info("prefect run %s/%s: %s", spec, rule, report)
    if report.unavailable:
        raise ApiUnavailable(f"{spec}/{rule}: the API stayed unavailable")
    return asdict(report)


def build_deployments(
    schedules: Sequence[Schedule],
    api_url: str,
    poll: timedelta = timedelta(seconds=DEFAULT_POLL_SECONDS),
) -> list[Any]:
    """One Prefect deployment per schedule rule (no network, no server needed).

    Args:
        schedules: Entries of ``GET /v1/schedules``.
        api_url: The peyto API the flow runs call.
        poll: Interval of the ``on: period`` deployments.

    Returns:
        ``RunnerDeployment`` objects named ``<spec>--<rule>``, ready for ``prefect.serve``.
    """
    deployments = []
    for schedule in schedules:
        if schedule.tick:
            timing: Any = Interval(poll)
            catch_up = poll * 2
        else:
            timing = Cron(schedule.cron, timezone=schedule.timezone)
            catch_up = CRON_CATCH_UP
        deployments.append(
            fire_rule.to_deployment(
                name=f"{schedule.spec}--{schedule.name}",
                schedule=timing,
                parameters={
                    "api_url": api_url,
                    "spec": schedule.spec,
                    "rule": schedule.name,
                    "catch_up_seconds": int(catch_up.total_seconds()),
                },
                tags=[TAG, schedule.spec],
                description=f"{schedule.kind} rule {schedule.name!r} of spec {schedule.spec!r}",
            )
        )
    return deployments


def fetch_deployments(client: ApiClient, api_url: str, poll: timedelta) -> list[Any]:
    """The deployments of every rule the API currently lists."""
    return build_deployments(client.schedules().schedules, api_url, poll)


def main() -> int:
    """Entry point of ``peyto-scheduler-prefect``: serve one deployment per rule."""
    resolve_or_exit()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    api_url = os.environ.get("PEYTO_SCHEDULER_API", DEFAULT_API)
    poll = timedelta(
        seconds=int(os.environ.get("PEYTO_PREFECT_POLL_SECONDS", DEFAULT_POLL_SECONDS))
    )
    if os.environ.get(MODE_ENV, "").strip().lower() != PREFECT_MODE:
        print(
            f"peyto-scheduler-prefect: set {MODE_ENV}={PREFECT_MODE} (it also stops the built-in "
            "scheduler, so chains are not fired twice)",
            file=sys.stderr,
        )
        return 2
    key = read_key(DEFAULT_KEY_ENV, os.environ.get("PEYTO_SCHEDULER_KEY_PATH"))
    if key is None:
        print(f"peyto-scheduler-prefect: no API key in ${DEFAULT_KEY_ENV}", file=sys.stderr)
        return 2
    deployments = fetch_deployments(ApiClient(api_url, key), api_url, poll)
    if not deployments:
        print("peyto-scheduler-prefect: the API lists no schedules", file=sys.stderr)
        return 1
    serve(*deployments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
