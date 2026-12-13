"""train handler: fit, save, register a version and attach the backtest evidence."""

from __future__ import annotations

import dataclasses
import functools
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, get_args

import psycopg
import pyarrow as pa
import pyarrow.compute as pc
from psycopg.rows import dict_row

from peyto.conformance import run_conformance
from peyto.contracts import TS_UTC, Forecaster, ForecastInputs
from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.placement import resolve_version
from peyto.plugins.catalog import PluginInfo
from peyto.registry import ALIAS_CHAMPION, RegistrationManifest, load_checked
from peyto.retrain import Strategy, StrategyChoice, choose_strategy
from peyto.specs.model import ForecastSpec
from peyto.specs.store import config_hash, content_hash
from peyto.timegrid import TimeGrid
from peyto.worker import modelops
from peyto.worker.backtest_core import PASS_THROUGH
from peyto.worker.context import WorkerContext
from peyto.worker.inputs import build_inputs, payload_window, window_label
from peyto.worker.specs import load_job_spec, plugin_info

__all__ = ["handle_train"]

log = logging.getLogger(__name__)

FEAST_REPO_SHA_NONE = "none"
DEV_IMAGE_TAG = "dev"

_EVIDENCE_SQL = (
    "SELECT b.job_id, b.metrics FROM forecast.backtests b"
    " JOIN core.jobs j ON j.id = b.job_id AND j.state = 'SUCCEEDED'"
    " AND b.attempt = j.attempts"  # the attempt that succeeded, as the gate reads it
    " JOIN core.runs r ON r.job_id = b.job_id AND r.attempt = b.attempt"
    " WHERE b.spec = %s AND b.spec_version = %s AND b.config_hash = %s"
    " AND b.plugin = %s AND b.plugin_version = %s"
    " AND r.manifest #>> '{{backtest,window}}' = %s"  # trained on the window it was scored on
    # ... and in the environment it is trained in (no image, in-process, is the empty string)
    " AND coalesce(r.manifest #>> '{{executor,fit_image}}', '') = %s"
    " {extra} ORDER BY b.created_at DESC LIMIT 1"
)


@dataclass(frozen=True)
class _Evidence:
    job_id: Any
    metrics: dict[str, float]


@functools.cache
def _conformance_passed(cls: type[Forecaster]) -> bool:
    """Run CMP-1 once per plugin class in this process."""
    return run_conformance(cls).ok


def _find_evidence(
    conn: psycopg.Connection[Any],
    lease: Lease,
    spec: ForecastSpec,
    spec_version: int,
    info: PluginInfo,
    window: int | None,
) -> _Evidence | None:
    """Newest successful backtest of this spec version, config, plugin version and window.

    Only the attempt that succeeded counts (``attempt = jobs.attempts``), so a row left by a
    lost attempt is never attached.

    Preference: ``payload.backtest_job_id`` (no fallback when given), then a ``depends_on``
    job, then the latest. A backtest that did not run on ``window`` (what this train fits on),
    or in another model image (``payload.fit_image``, recorded in its run manifest), does not
    describe this model and is never evidence, whichever tier finds it.
    """
    job = lease.job
    base = (
        spec.metadata.name,
        spec_version,
        config_hash(spec),
        info.name,
        info.version,
        window_label(window),
        job.payload.get("fit_image") or "",
    )
    explicit = job.payload.get("backtest_job_id")
    tiers: list[tuple[str, tuple[Any, ...]]] = []
    if explicit:
        tiers.append(("AND b.job_id = %s::uuid", (str(explicit),)))
    else:
        if job.depends_on:
            tiers.append(("AND b.job_id = ANY(%s::uuid[])", (list(job.depends_on),)))
        tiers.append(("", ()))
    with conn.cursor(row_factory=dict_row) as cur:
        for extra, params in tiers:
            cur.execute(_EVIDENCE_SQL.format(extra=extra), (*base, *params))
            row = cur.fetchone()
            if row is not None:
                return _Evidence(row["job_id"], row["metrics"])
    return None


def _training_inputs(
    ctx: WorkerContext,
    spec: ForecastSpec,
    grid: TimeGrid,
    origin: datetime,
    window: int | None,
    as_of: datetime,
) -> ForecastInputs:
    return build_inputs(
        spec,
        grid,
        ctx.features,
        origin=origin,
        as_of=as_of,
        window=window,
        require_fresh=False,
    )


class _ParentElsewhere(Exception):
    """The parent version ran in another place than this job's fit: it cannot be continued."""


def _fit_incremental(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    spec: ForecastSpec,
    inputs: ForecastInputs,
    parent_version: int,
    budget: dict[str, float],
    fit_info: PluginInfo | None = None,
) -> modelops.FitResult:
    """Continue the parent from the data since its training origin.

    Raises:
        _ParentElsewhere: If ``fit_info`` (where this job's fit is pinned to run) is not the
            parent's own place (the same image, or in-process at the same plugin version): the
            new version would carry the identity of an environment it was not trained in.
    """
    name = spec.metadata.name
    version = ctx.registry.get_version(name, parent_version)
    placement = resolve_version(version, ctx.plugins.classes())
    if fit_info is not None and (
        placement.image != fit_info.image
        or (placement.image is None and placement.plugin_version != fit_info.version)
    ):
        raise _ParentElsewhere(
            f"parent v{parent_version} runs in {placement.image or 'process'}, "
            f"this fit in {fit_info.image or 'process'}"
        )
    profile = modelops.profile_of(ctx, spec)
    if placement.image is not None:
        parent = modelops.placed_ref(ctx, name, parent_version, placement, profile=profile)
    else:
        loaded = load_checked(ctx.registry, name, parent_version, ctx.deps_policy)
        parent = dataclasses.replace(
            modelops.version_ref(
                ctx,
                name,
                parent_version,
                plugin=loaded.artifact.plugin,
                plugin_version=loaded.artifact.plugin_version,
                params=loaded.artifact.params,
                loaded=loaded.forecaster,
                cls=type(loaded.forecaster),
            ),
            profile=profile,
        )
    cutoff = version.tags.get("train_origin")
    if cutoff is not None:
        keep = pc.greater(inputs.history["ds"], pa.scalar(datetime.fromisoformat(cutoff), TS_UTC))
        inputs = dataclasses.replace(inputs, history=inputs.history.filter(keep))
    return modelops.fit_incremental(
        ctx, conn, lease, keeper, parent, inputs, seed=spec.model.seed, budget=budget
    )


def _fit(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    spec: ForecastSpec,
    plugin: PluginInfo | type[Forecaster],
    inputs: ForecastInputs,
    choice: StrategyChoice,
    budget: dict[str, float],
) -> tuple[modelops.FitResult, StrategyChoice]:
    """Fit per the chosen strategy; a failed incremental run is retried once as full."""
    info = plugin if isinstance(plugin, PluginInfo) else PluginInfo.from_class(plugin)
    if choice.strategy == "incremental":
        assert choice.parent_version is not None
        try:
            fitted = _fit_incremental(
                ctx, conn, lease, keeper, spec, inputs, choice.parent_version, budget, info
            )
            return fitted, choice
        except PASS_THROUGH:
            raise
        except _ParentElsewhere as exc:
            log.warning("incremental fit skipped: %s", exc)
            choice = StrategyChoice("full", None, "parent_placement_differs")
        except Exception as exc:
            # Never silent: the reason is tagged on the version (RET-3).
            log.exception("incremental fit failed, retrying as full")
            choice = StrategyChoice("full", None, f"incremental_failed: {type(exc).__name__}")
    ref = modelops.ModelRef(
        info.name,
        info.version,
        spec.model.params,
        image=info.image,
        cls=info.cls,
        profile=modelops.profile_of(ctx, spec),
    )
    return modelops.fit(ctx, conn, lease, keeper, ref, inputs, seed=spec.model.seed), choice


def _run_id(conn: psycopg.Connection[Any], lease: Lease) -> str:
    row = conn.execute(
        "SELECT id FROM core.runs WHERE job_id = %s AND attempt = %s",
        (lease.job.id, lease.attempt),
    ).fetchone()
    if row is None:
        raise LookupError(f"no run row for job {lease.job.id} attempt {lease.attempt}")
    return str(row[0])


def _conformance(info: PluginInfo) -> str:
    """``passed`` or ``failed``: recorded at build time for an image, run once for a class."""
    if info.cls is None:
        return info.conformance or "failed"
    return "passed" if _conformance_passed(info.cls) else "failed"


def _tags(
    info: PluginInfo, lease: Lease, cfg_hash: str, choice: StrategyChoice, window: int | None
) -> dict[str, str]:
    tags = {
        "conformance": _conformance(info),
        "retrain_strategy": choice.strategy,
        "train_origin": lease.job.origin.isoformat() if lease.job.origin else "",
        # The gate requires the backtest to have run on this exact backtest+model config.
        "config_hash": cfg_hash,
        # The window the model was fitted on; the gate only accepts a backtest run on it.
        "train_window": window_label(window),
    }
    if lease.job.submitted_by:
        tags["submitted_by"] = lease.job.submitted_by
    if choice.parent_version is not None:
        tags["parent_version"] = str(choice.parent_version)
    if choice.fallback_reason:
        tags["fallback_reason"] = choice.fallback_reason
    return tags


def _requested_strategy(payload: dict[str, Any]) -> Strategy:
    requested = payload.get("strategy", "full")
    if requested not in get_args(Strategy):
        raise ValueError(f"unknown retrain strategy {requested!r}")
    strategy: Strategy = requested
    return strategy


def handle_train(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Fit the spec's model, register it as a new version and link its backtest.

    The version records ``backtest_run_id`` (the backtest job) and the ``config_hash`` tag; the
    gate reads the evidence from ``forecast.backtests``. The backtest metrics are also
    registered as version metrics, for visibility. Without a matching successful backtest the
    version is still registered, with no ``backtest_run_id`` and no metrics, so the promotion
    gate fails ``backtest_exists``.
    """
    origin = lease.job.origin
    if origin is None:
        QueueClient(conn).finish(lease, "FAILED", "train job has no origin", strict=True)
        return
    spec, grid, spec_version = load_job_spec(conn, lease.job, ctx.spec_cache)
    payload = lease.job.payload
    info = plugin_info(spec, ctx.plugins, payload.get("fit_image"))
    name = spec.metadata.name
    choice = choose_strategy(
        _requested_strategy(payload), info, ctx.registry.resolve(name, ALIAS_CHAMPION)
    )
    window = payload_window(payload, spec, grid, origin)
    as_of = modelops.inputs_as_of(ctx, conn, lease)  # pinned across preemptions
    inputs = _training_inputs(ctx, spec, grid, origin, window, as_of)
    keeper.check()
    fitted, choice = _fit(
        ctx, conn, lease, keeper, spec, info, inputs, choice, dict(payload.get("budget") or {})
    )
    try:
        _register_and_finish(
            ctx, conn, lease, keeper, spec, spec_version, info, fitted, choice, window
        )
    finally:
        fitted.discard()


def _register_and_finish(
    ctx: WorkerContext,
    conn: psycopg.Connection[Any],
    lease: Lease,
    keeper: LeaseKeeper,
    spec: ForecastSpec,
    spec_version: int,
    info: PluginInfo,
    fitted: modelops.FitResult,
    choice: StrategyChoice,
    window: int | None,
) -> None:
    """Link the backtest evidence, register the fitted artifact, tag it and finish the job."""
    name = spec.metadata.name
    evidence = _find_evidence(conn, lease, spec, spec_version, info, window)
    cfg_hash = config_hash(spec)
    registration = RegistrationManifest(
        run_id=_run_id(conn, lease),
        spec_name=name,
        spec_version=spec_version,
        spec_hash=content_hash(spec).hex(),
        plugin=info.name,
        plugin_version=info.version,
        feast_repo_sha=FEAST_REPO_SHA_NONE,
        image_tag=ctx.image_tag or DEV_IMAGE_TAG,
        params=spec.model.params,
        backtest_run_id=str(evidence.job_id) if evidence else "",
        requirements=fitted.requirements or (),
        model_image="" if fitted.image is None else str(fitted.image),
        python=(fitted.python or "") if fitted.image is not None else "",
    )
    keeper.check()
    metrics = evidence.metrics if evidence else {}
    version = ctx.registry.register(
        name, str(fitted.artifact_dir), fitted.manifest, registration, metrics
    )
    tags = _tags(info, lease, cfg_hash, choice, window)
    for key, value in tags.items():
        keeper.check()  # a released job must not keep tagging a version it no longer owns
        ctx.registry.set_tag(name, version, key, value)
    queue = QueueClient(conn)
    queue.record_manifest(
        lease,
        {
            "train": {
                "model_version": version,
                "strategy": choice.strategy,
                "tags": tags,
                "backtest_job_id": str(evidence.job_id) if evidence else None,
            }
        },
        strict=True,
    )
    queue.finish(lease, "SUCCEEDED", strict=True)
