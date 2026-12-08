"""materialize handler: incremental Feast materialize, a no-op for a plain Postgres source."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfoNotFoundError

import psycopg

from peyto.features.keys import RECENT_VIEW
from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.specs import loading
from peyto.specs.store import SpecStore, SpecVersion
from peyto.timegrid import GridError, previous_periods
from peyto.worker.context import WorkerContext

__all__ = [
    "RecentNeed",
    "handle_materialize",
    "online_since",
    "online_windows",
    "recent_needs",
]

logger = logging.getLogger(__name__)

# Periods read beyond the window ``L``, so a series with a few missing periods still fills it.
SINCE_SLACK_PERIODS = 8


@dataclass(frozen=True)
class RecentNeed:
    """A stored spec that reads ``target_recent`` online.

    Attributes:
        dataset: The offline dataset (``data.target.feature_view``) the window is built from.
        window: History length ``L`` (``data.features.history_window``).
        stored: The stored spec version.
    """

    dataset: str
    window: int
    stored: SpecVersion


def _dig(content: Mapping[str, Any], *path: str) -> Any:
    node: Any = content
    for key in path:
        if not isinstance(node, Mapping):
            return None
        node = node.get(key)
    return node


def recent_needs(versions: Sequence[SpecVersion]) -> list[RecentNeed]:
    """The specs that read ``target_recent``, from the stored content without validating it.

    Only ``data.features.history.feature_view``, ``data.features.history_window`` and
    ``data.target.feature_view`` are read; a spec that names the view but lacks a usable value
    is logged and skipped, so one bad stored spec cannot fail the materialize job.
    """
    needs: list[RecentNeed] = []
    for stored in versions:
        content = stored.content
        if _dig(content, "data", "features", "history", "feature_view") != RECENT_VIEW:
            continue
        dataset = _dig(content, "data", "target", "feature_view")
        window = _dig(content, "data", "features", "history_window")
        if not isinstance(dataset, str) or type(window) is not int or window < 1:
            logger.warning(
                "spec %r v%s reads %s but its dataset/history_window are unusable; skipped",
                stored.name,
                stored.version,
                RECENT_VIEW,
            )
            continue
        needs.append(RecentNeed(dataset, window, stored))
    return needs


def _largest(needs: Sequence[RecentNeed]) -> dict[str, int]:
    windows: dict[str, int] = {}
    for need in needs:
        windows[need.dataset] = max(windows.get(need.dataset, 0), need.window)
    return windows


def online_windows(conn: psycopg.Connection[Any]) -> dict[str, int]:
    """History length per dataset for the specs that read ``target_recent`` online.

    A materialize job is cross-spec, so ``L`` is the largest ``history_window`` among the latest
    spec versions that name the view and share a target dataset.
    """
    return _largest(recent_needs(SpecStore().list(conn)))


def online_since(
    conn: psycopg.Connection[Any], needs: Sequence[RecentNeed], as_of: datetime
) -> dict[str, datetime]:
    """Per dataset, the start of the period ``L + slack`` periods before ``as_of``.

    Observations older than that are not needed for the window, so the rebuild does not scan
    them. The oldest bound over the specs sharing a dataset wins; a dataset with a spec whose
    grid cannot be built gets no bound (the rebuild then reads everything).
    """
    collected: dict[str, list[datetime | None]] = {}
    for need in needs:
        collected.setdefault(need.dataset, []).append(_bound(conn, need, as_of))
    out: dict[str, datetime] = {}
    for dataset, bounds in collected.items():
        known = [b for b in bounds if b is not None]
        if len(known) == len(bounds):
            out[dataset] = min(known)
    return out


def _bound(conn: psycopg.Connection[Any], need: RecentNeed, as_of: datetime) -> datetime | None:
    try:
        grid = loading.spec_grid(conn, need.stored.to_spec())
        periods = previous_periods(grid, as_of, need.window + SINCE_SLACK_PERIODS)
    except (ValueError, GridError, ZoneInfoNotFoundError) as exc:
        logger.warning(
            "no scan bound from spec %r v%s: %s", need.stored.name, need.stored.version, exc
        )
        return None
    return periods[0].start if periods else None


def handle_materialize(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Materialize the online store up to the lease's ``as_of`` and finish SUCCEEDED.

    The feature source decides what that means (Feast loads the online store, a plain source
    does nothing) and returns the manifest to record. An error from Feast propagates so the
    loop fails the job.
    """
    keeper.check()
    queue = QueueClient(conn)
    needs = recent_needs(SpecStore().list(conn))
    manifest = ctx.features.materialize(
        lease.as_of, windows=_largest(needs), since=online_since(conn, needs, lease.as_of)
    )
    queue.record_manifest(lease, manifest, strict=True)
    queue.finish(lease, "SUCCEEDED", strict=True)
