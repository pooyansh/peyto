"""The sweeper: removes model runs nobody wants, and never one a live job names.

A run is live when some attempt of a PENDING or RUNNING job (in any queue) names its run key in
``manifest.executor.runs``, or when it started less than the grace period ago (the window
between ``start()`` and the first manifest write, and a freshly claimed attempt that is still
building its inputs). Runs that are not live are killed and cleaned up. A run past its wall time
plus an hour is killed even if named. Run directories of runs that are not live are deleted once
they are older than the retention.

One sweeper runs per deployment: each round first takes ``pg_try_advisory_lock``, and the
queries span every queue, so a sweeper on one queue never kills another queue's runs as unnamed.
"""

from __future__ import annotations

import contextlib
import logging
import re
import shutil
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg

from peyto.executor.port import Executor, ExecutorError

if TYPE_CHECKING:
    from peyto.worker.context import WorkerContext

__all__ = [
    "DEFAULT_GRACE_SECONDS",
    "DEFAULT_RETENTION_HOURS",
    "LATE_SECONDS",
    "SweepReport",
    "live_run_keys",
    "run_sweeper",
    "sweep_once",
    "sweep_round",
]

log = logging.getLogger(__name__)

DEFAULT_GRACE_SECONDS = 3600
DEFAULT_RETENTION_HOURS = 24
LATE_SECONDS = 3600  # past wall time plus this, a run dies even if a job names it
DEFAULT_INTERVAL_SECONDS = 600
_KEY = re.compile(r"^[0-9a-f]{32}$")
_LIVE_SQL = (
    "SELECT DISTINCT jsonb_object_keys(r.manifest #> '{executor,runs}')"
    " FROM core.runs r JOIN core.jobs j ON j.id = r.job_id"
    " WHERE j.state IN ('PENDING', 'RUNNING')"
    " AND jsonb_typeof(r.manifest #> '{executor,runs}') = 'object'"
)
_LOCK_SQL = "SELECT pg_try_advisory_lock(hashtext('peyto-sweep'))"


class SweepReport:
    """What one sweep did."""

    def __init__(self) -> None:
        self.killed: list[str] = []
        self.removed_dirs: list[str] = []

    def __repr__(self) -> str:
        return f"SweepReport(killed={self.killed}, removed_dirs={self.removed_dirs})"


def live_run_keys(conn: psycopg.Connection[Any]) -> set[str]:
    """Run keys named by an attempt of a non-terminal job, across all queues."""
    return {str(row[0]) for row in conn.execute(_LIVE_SQL).fetchall()}


def _sweep_runs(
    executor: Executor,
    live: set[str],
    now: datetime,
    grace: timedelta,
    wall_seconds: int,
    report: SweepReport,
) -> None:
    limit = timedelta(seconds=wall_seconds + LATE_SECONDS)
    for handle in executor.list_runs():
        age = now - handle.started_at
        named = handle.run_key in live
        if age < grace and age <= limit:
            continue  # young: it may not be recorded yet
        if named and age <= limit:
            continue
        try:
            executor.kill(handle, "sweeper: run is not wanted")
            executor.cleanup(handle)
        except ExecutorError as exc:
            log.warning("sweeper could not remove run %s: %s", handle.run_key, exc)
            continue
        report.killed.append(handle.run_key)


_IMAGE_DIR = re.compile(r"^[0-9a-f]{12}$")  # ECS: runs of one image digest live in a subdirectory


def _run_dirs(runs_root: Path) -> list[Path]:
    """Run directories under ``runs_root``, including those inside a per-image subdirectory."""
    found: list[Path] = []
    for entry in runs_root.iterdir():
        if entry.is_symlink():
            continue
        if _IMAGE_DIR.match(entry.name) and entry.is_dir():
            found += [child for child in entry.iterdir() if not child.is_symlink()]
        else:
            found.append(entry)
    return found


def _sweep_dirs(
    runs_root: Path, live: set[str], now: datetime, retention: timedelta, report: SweepReport
) -> None:
    if not runs_root.is_dir():
        return
    cutoff = now.timestamp() - retention.total_seconds()
    for entry in _run_dirs(runs_root):
        if not _KEY.match(entry.name) or entry.name in live:
            continue
        if entry.stat().st_mtime < cutoff:
            shutil.rmtree(entry, ignore_errors=True)
            report.removed_dirs.append(entry.name)


def sweep_once(
    executor: Executor,
    conn: psycopg.Connection[Any],
    now: datetime,
    grace: timedelta,
    retention: timedelta,
    *,
    runs_root: Path,
    wall_seconds: int,
) -> SweepReport:
    """One sweep: kill and clean up unwanted runs, then delete stale run directories.

    Args:
        executor: Lists, kills and cleans up this deployment's runs.
        conn: A connection that can read ``core.jobs`` and ``core.runs`` of every queue.
        now: The current time.
        grace: A run younger than this is spared.
        retention: Run directories not live and older than this are deleted.
        runs_root: ``PEYTO_RUNS_DIR``.
        wall_seconds: The longest wall time of any profile; ``wall + 1 h`` kills a named run.
    """
    live = live_run_keys(conn)
    report = SweepReport()
    _sweep_runs(executor, live, now, grace, wall_seconds, report)
    _sweep_dirs(runs_root, live, now, retention, report)
    return report


def sweep_round(
    ctx: WorkerContext,
    *,
    grace: timedelta,
    retention: timedelta,
    now: datetime | None = None,
) -> SweepReport | None:
    """One locked round on its own connection; ``None`` if another sweeper holds the lock."""
    with contextlib.closing(ctx.connect()) as conn:
        row = conn.execute(_LOCK_SQL).fetchone()
        if row is None or not row[0]:
            return None
        wall = max(profile.wall_seconds for profile in ctx.profiles.values())
        return sweep_once(
            ctx.executor,
            conn,
            now or datetime.now(UTC),
            grace,
            retention,
            runs_root=ctx.runs_root,
            wall_seconds=wall,
        )  # closing the connection releases the advisory lock


def run_sweeper(
    ctx: WorkerContext,
    stop: threading.Event,
    interval: float = DEFAULT_INTERVAL_SECONDS,
    *,
    grace: timedelta = timedelta(seconds=DEFAULT_GRACE_SECONDS),
    retention: timedelta = timedelta(hours=DEFAULT_RETENTION_HOURS),
) -> threading.Thread:
    """Start the sweeper thread (a daemon); it sweeps every ``interval`` seconds until ``stop``."""

    def loop() -> None:
        while not stop.wait(interval):
            try:
                report = sweep_round(ctx, grace=grace, retention=retention)
            except Exception:  # one bad round must not end the sweeper thread
                log.exception("sweep failed")
                continue
            if report is not None and (report.killed or report.removed_dirs):
                log.info("sweep: %s", report)

    thread = threading.Thread(target=loop, name="peyto-sweeper", daemon=True)
    thread.start()
    return thread
