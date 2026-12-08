"""Lineage of one claimed attempt: START on claim, a terminal event when the job ends.

The generic worker loop drives this, so no handler knows about lineage. Nothing here raises:
a lineage problem is logged and the job carries on.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psycopg

from peyto.jobqueue.client import Job, Lease
from peyto.lineage import (
    DatasetRef,
    EventType,
    FailureHook,
    ForecastManifest,
    ParentRun,
    RunEvent,
)
from peyto.lineage.datasets import Namespaces, job_datasets, model_dataset
from peyto.monitor.sink import DataCheck, MetricsSink
from peyto.specs.loading import load_spec
from peyto.specs.model import ForecastSpec
from peyto.worker.context import WorkerContext

__all__ = ["AttemptLineage", "sink_failure_hook"]

log = logging.getLogger(__name__)

CHECK_NAME = "lineage_emit_failed"
_OUTCOME_EVENT = {"SUCCEEDED": EventType.COMPLETE, "FAILED": EventType.FAIL}
_RUN_SQL = (
    "SELECT r.id, r.outcome, r.manifest, j.error FROM core.runs r"
    " JOIN core.jobs j ON j.id = r.job_id WHERE r.job_id = %s AND r.attempt = %s"
)
_BACKTEST_RUN_SQL = (
    "SELECT r.id FROM core.runs r JOIN core.jobs j ON j.id = r.job_id"
    " WHERE j.id = %s AND j.kind = 'backtest' AND r.attempt = j.attempts"
)


def sink_failure_hook(sink: MetricsSink) -> FailureHook:
    """Record each failed delivery as a ``lineage_emit_failed`` data check on ``sink``."""

    def record(event: RunEvent, exc: Exception) -> None:
        spec = event.job_name.rsplit(".", 1)[0]
        sink.write_data_checks(
            [
                DataCheck(
                    spec=spec,
                    check=CHECK_NAME,
                    as_of=datetime.now(UTC),
                    value=1.0,
                    details={
                        "event": str(event.event_type),
                        "job": event.job_name,
                        "run_id": event.run_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
            ]
        )

    return record


def _model_selection(job: Job) -> str | None:
    if job.model_version is None:
        return None
    if job.purpose == "rerun":
        return "rerun"
    return "champion" if job.purpose == "official" else "explicit"


def _backtest_job_id(job: Job, conn: psycopg.Connection[Any]) -> UUID | None:
    pinned = job.payload.get("backtest_job_id")
    if pinned:
        return UUID(str(pinned))
    for dep in job.depends_on:
        row = conn.execute("SELECT kind FROM core.jobs WHERE id = %s", (dep,)).fetchone()
        if row is not None and row[0] == "backtest":
            return dep
    return None


def _parent(conn: psycopg.Connection[Any], job: Job, spec_name: str) -> ParentRun | None:
    """A train run's parent: the run of the backtest it takes its evidence from."""
    if job.kind != "train":
        return None
    backtest = _backtest_job_id(job, conn)
    if backtest is None:
        return None
    row = conn.execute(_BACKTEST_RUN_SQL, (backtest,)).fetchone()
    return ParentRun(str(row[0]), f"{spec_name}.backtest") if row else None


@dataclass
class AttemptLineage:
    """Emits the events of one attempt; build with :meth:`begin`, end with :meth:`end`."""

    ctx: WorkerContext
    lease: Lease
    namespaces: Namespaces = field(default_factory=Namespaces.from_env)
    run_id: str | None = None
    _base: RunEvent | None = None

    @classmethod
    def begin(
        cls, ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease
    ) -> AttemptLineage:
        """Emit START for the claimed attempt. Never raises."""
        attempt = cls(ctx, lease)
        try:
            attempt._start(conn)
        except Exception:  # lineage must never fail a job
            log.exception("lineage START failed: job=%s", lease.job.id)
        return attempt

    def end(self, conn: psycopg.Connection[Any]) -> None:
        """Emit the terminal event from the attempt's recorded outcome. Never raises.

        ``conn`` may be closed (the job's connection died); a fresh one is opened then.
        """
        if self._base is None:
            return
        try:
            if conn.closed:
                with contextlib.closing(self.ctx.connect()) as fresh:
                    self._end(fresh)
            else:
                self._end(conn)
        except Exception:
            log.exception("lineage end failed: job=%s", self.lease.job.id)

    def _spec(
        self, conn: psycopg.Connection[Any]
    ) -> tuple[ForecastSpec | None, int | None, str | None]:
        job = self.lease.job
        if job.spec_name is None:
            return None, None, None
        try:
            stored, spec = load_spec(conn, job.spec_name, job.spec_version)
        except Exception:  # missing spec: lineage without feature views
            log.warning("lineage: cannot load spec %s", job.spec_name, exc_info=True)
            return None, None, None
        return spec, stored.version, stored.content_hash.hex()

    def _start(self, conn: psycopg.Connection[Any]) -> None:
        job, lease = self.lease.job, self.lease
        row = conn.execute(
            "SELECT id FROM core.runs WHERE job_id = %s AND attempt = %s", (job.id, lease.attempt)
        ).fetchone()
        if row is None:
            log.warning("lineage: no run row for job %s attempt %s", job.id, lease.attempt)
            return
        self.run_id = str(row[0])
        spec, version, spec_hash = self._spec(conn)
        spec_name = job.spec_name or "platform"
        inputs, outputs = job_datasets(
            self.namespaces,
            kind=job.kind,
            spec_name=job.spec_name,
            spec=spec,
            purpose=job.purpose,
            model_version=job.model_version,
        )
        self._base = RunEvent(
            event_type=EventType.START,
            event_time=datetime.now(UTC),
            run_id=self.run_id,
            job_name=f"{spec_name}.{job.kind}",
            job_type=job.kind,
            nominal_time=job.origin,
            parent=_parent(conn, job, spec_name),
            inputs=inputs,
            outputs=outputs,
            manifest=ForecastManifest(
                spec_name=job.spec_name,
                spec_version=version,
                spec_hash=spec_hash,
                plugin=spec.model.plugin if spec else None,
                plugin_version=spec.model.plugin_version if spec else None,
                image_tag=self.ctx.image_tag,
                model_version=job.model_version,
                seed=spec.model.seed if spec else None,
                attempt=lease.attempt,
            ),
            model_selection=_model_selection(job),
        )
        self.ctx.lineage.emit(self._base)

    def _end(self, conn: psycopg.Connection[Any]) -> None:
        assert self._base is not None
        row = conn.execute(_RUN_SQL, (self.lease.job.id, self.lease.attempt)).fetchone()
        outcome, manifest, error = (row[1], row[2], row[3]) if row else (None, {}, None)
        event_type = _OUTCOME_EVENT.get(outcome or "", EventType.ABORT)
        message = None
        if event_type is EventType.FAIL:
            message = error or "failed"
        elif event_type is EventType.ABORT:
            message = f"attempt ended without finishing: {outcome or 'lease lost'}"
        self.ctx.lineage.emit(self._terminal(event_type, manifest or {}, message))

    def _terminal(
        self, event_type: EventType, run_manifest: Mapping[str, Any], error: str | None
    ) -> RunEvent:
        assert self._base is not None
        base = self._base
        outputs = base.outputs
        manifest = base.manifest
        inputs = base.inputs
        selection = base.model_selection
        trained = (run_manifest.get("train") or {}).get("model_version")
        if event_type is EventType.COMPLETE and isinstance(trained, int) and base.manifest:
            spec_name = base.manifest.spec_name or ""
            outputs = (*outputs, model_dataset(self.namespaces, spec_name, trained))
            manifest = replace(base.manifest, model_version=trained)
        # An unpinned official predict resolves @champion when it runs (I-25); the claim-time
        # job row had no version, so take the resolved one from the run manifest.
        used = (run_manifest.get("predict") or {}).get("model_version")
        if isinstance(used, int) and manifest is not None and manifest.model_version is None:
            spec_name = manifest.spec_name or ""
            inputs = (*inputs, model_dataset(self.namespaces, spec_name, used))
            manifest = replace(manifest, model_version=used)
            selection = selection or "champion"
        return replace(
            base,
            event_type=event_type,
            event_time=datetime.now(UTC),
            inputs=_dedupe(inputs),
            outputs=_dedupe(outputs),
            manifest=manifest,
            model_selection=selection,
            error=error,
        )


def _dedupe(refs: tuple[DatasetRef, ...]) -> tuple[DatasetRef, ...]:
    return tuple(dict.fromkeys(refs))
