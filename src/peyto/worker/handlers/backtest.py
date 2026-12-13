"""backtest handler: walk-forward scoring of the spec's model against a benchmark."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from typing import Any

import psycopg
import pyarrow as pa
from psycopg.types.json import Jsonb

from peyto.executor.port import ImageUnavailable
from peyto.jobqueue.client import Lease, QueueClient
from peyto.jobqueue.lease import LeaseKeeper
from peyto.placement import resolve_version
from peyto.plugins.catalog import PluginInfo
from peyto.registry import ALIAS_CHAMPION, PluginNotInstalled, VersionNotFound
from peyto.runner.contract import Fold, Role
from peyto.specs.model import ForecastSpec
from peyto.specs.store import config_hash
from peyto.worker import modelops
from peyto.worker.backtest_core import BENCHMARK_PLUGIN, BacktestResult, Champion, run_backtest
from peyto.worker.context import WorkerContext
from peyto.worker.inputs import payload_window, window_label
from peyto.worker.specs import load_job_spec, plugin_info

__all__ = ["handle_backtest"]

log = logging.getLogger(__name__)

_CELL_COPY = (
    "COPY forecast.backtest_cells"
    " (job_id, attempt, scored, origin, series_id, ds, h, y, yhat, abs_err) FROM STDIN"
)
_BACKTEST_SQL = (
    "INSERT INTO forecast.backtests (job_id, attempt, spec, spec_version, config_hash, plugin,"
    " plugin_version, origins, metrics, champion_version, champion_metrics)"
    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
)


def _cell_rows(lease: Lease, scored: str, cells: pa.Table) -> Iterator[tuple[Any, ...]]:
    columns = [cells[c].to_pylist() for c in ("series_id", "origin", "ds", "h", "y", "mean")]
    errors = cells["abs_err"].to_pylist()
    for sid, origin, ds, h, y, mean, err in zip(*columns, errors, strict=True):
        yield (lease.job.id, lease.attempt, scored, origin, sid, ds, h, y, mean, err)


def _labeled_cells(result: BacktestResult) -> Iterator[tuple[str, pa.Table]]:
    yield "candidate", result.cells
    yield "benchmark", result.bench_cells
    if result.champion_cells is not None:
        yield "champion", result.champion_cells


def _store(
    conn: psycopg.Connection[Any],
    lease: Lease,
    *,
    spec: ForecastSpec,
    spec_version: int,
    info: PluginInfo,
    result: BacktestResult,
    manifest: Mapping[str, Any],
) -> None:
    """Write the cells and summary and the run manifest in one transaction.

    The fenced manifest write goes first: a lost lease raises ``LeaseLost`` and rolls the whole
    transaction back, so a worker that no longer holds the job stores nothing.
    """
    with conn.transaction(), conn.cursor() as cur:
        QueueClient(conn).record_manifest(lease, manifest, strict=True)
        for label, cells in _labeled_cells(result):
            with cur.copy(_CELL_COPY) as copy:
                for row in _cell_rows(lease, label, cells):
                    copy.write_row(row)
        cur.execute(
            _BACKTEST_SQL,
            (
                lease.job.id,
                lease.attempt,
                spec.metadata.name,
                spec_version,
                config_hash(spec),
                info.name,
                info.version,
                list(result.origins),
                Jsonb(result.metrics),
                result.champion_version,
                None if result.champion_metrics is None else Jsonb(result.champion_metrics),
            ),
        )


def _load_champion(ctx: WorkerContext, spec: ForecastSpec) -> tuple[Champion | None, str | None]:
    """The champion to score, or ``None`` with the reason when it cannot be run here.

    It runs where it was trained (its ``model_image`` tag, else in-process), so a champion
    trained in a model image needs no plugin installed here. Its artifact is only read for the
    params it was saved with: every fold refits it.
    """
    name = spec.metadata.name
    version = ctx.registry.resolve(name, ALIAS_CHAMPION)
    if version is None:
        return None, None
    plugins = ctx.plugins.classes()
    try:
        placement = resolve_version(ctx.registry.get_version(name, version), plugins)
        ref = modelops.placed_ref(
            ctx,
            name,
            version,
            placement,
            profile=modelops.profile_of(ctx, spec),
            cls=plugins.get(placement.plugin) if placement.image is None else None,
            with_artifact=False,
        )
        if ref.image is not None:
            ctx.executor.check_image(ref.image)  # a worker that cannot run it skips the champion
    except (PluginNotInstalled, VersionNotFound, ImageUnavailable) as exc:
        log.warning("champion v%s skipped: %s", version, exc)
        return None, str(exc)
    return Champion(version, ref.cls, ref.params, ref), None


def handle_backtest(
    ctx: WorkerContext, conn: psycopg.Connection[Any], lease: Lease, keeper: LeaseKeeper
) -> None:
    """Score the model on walk-forward origins, store the cells and summary, finish SUCCEEDED.

    The benchmark is seasonal naive. The current champion (if any) is scored like the
    candidate: at every origin its plugin is refitted with its saved params on that origin's
    inputs, so it is never scored on data it trained on. A champion that cannot be loaded or run
    here is skipped (no champion metrics) and the reason goes to the run manifest. Every fit sees
    the window the train job of the same retrain would (``payload_window``: the payload's
    ``window``, else the spec's rule), recorded as ``window`` in the manifest, so the evidence
    describes the model that gets trained. Features are
    read once: the full history known at the job's ``as_of`` (the origins depend on the last
    observation, so the read cannot be bounded sooner); each origin's window and the actuals
    are slices of that one table.
    """
    spec, grid, spec_version = load_job_spec(conn, lease.job, ctx.spec_cache)
    info = plugin_info(spec, ctx.plugins, lease.job.payload.get("fit_image"))
    candidate = modelops.ModelRef(
        info.name,
        info.version,
        spec.model.params,
        image=info.image,
        cls=info.cls,
        profile=modelops.profile_of(ctx, spec),
    )
    champion, skipped = _load_champion(ctx, spec)
    as_of = modelops.inputs_as_of(ctx, conn, lease)  # pinned across preemptions
    window = payload_window(lease.job.payload, spec, grid, lease.job.origin or as_of)

    def fold_runner(
        ref: modelops.ModelRef, history: pa.Table, folds: tuple[Fold, ...], role: Role
    ) -> list[pa.Table]:
        return modelops.folds(
            ctx,
            conn,
            lease,
            keeper,
            ref,
            history,
            folds,
            seed=spec.model.seed,
            quantiles=spec.model.quantiles,
            role=role,
            tz=spec.time.timezone,
        )

    result = run_backtest(
        spec,
        grid,
        ctx.features,
        info.cls,
        as_of,
        champion,
        candidate=candidate,
        check=keeper.check,
        history_end=lease.job.origin or as_of,
        benchmark_cls=ctx.plugins.classes()[BENCHMARK_PLUGIN],
        window=window,
        fold_runner=fold_runner,
    )
    skipped = result.champion_skipped or skipped
    keeper.check()
    _store(
        conn,
        lease,
        spec=spec,
        spec_version=spec_version,
        info=info,
        result=result,
        manifest={
            "backtest": {
                "origins": len(result.origins),
                "cells": result.cells.num_rows,
                "spec_version": spec_version,
                "config_hash": config_hash(spec),
                "window": window_label(window),
                "champion_version": result.champion_version,
            },
            **({"champion_skipped": skipped} if skipped else {}),
        },
    )
    QueueClient(conn).finish(lease, "SUCCEEDED", strict=True)
