"""Helpers for the chain, run, job and forecast API tests."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
from contract import make_manifest, save_model
from psycopg.rows import dict_row
from testcontainers.community.postgres import PostgresContainer

from peyto.executor.port import ImageRef
from peyto.executor.subprocess import SubprocessExecutor
from peyto.features import FeatureSource
from peyto.lineage.emitters import EVENTS_FILE
from peyto.plugins.discovery import discover_plugins
from peyto.promotion import service
from peyto.promotion.gate import Check, GateResult
from peyto.registry import FilesystemRegistry, ModelRegistry
from peyto.scheduler import ApiClient, FireState
from peyto.scheduler.tick import TickReport, run_tick
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore
from peyto.worker.context import WorkerContext

__all__ = [
    "APP_DB",
    "AT",
    "IMAGE_REF",
    "FakeImageExecutor",
    "image_only_spec",
    "insert_model_image",
    "job_row",
    "lineage_events",
    "new_spec",
    "register_model",
    "run_manifest",
    "scalar",
    "simulate_ticks",
    "spec_content",
    "worker_ctx",
]

Db = dict[str, psycopg.Connection[Any]]
APP_DB = "forecast_app"
AT = datetime(2026, 12, 8, 12, tzinfo=UTC)


def spec_content(name: str) -> dict[str, Any]:
    """A valid spec on a 10-minute fixed grid with a 1h data lag."""
    return {
        "metadata": {"name": name, "owner": "ds-team"},
        "data": {
            "series_keys": ["entity_id"],
            "target": {"feature_view": "target_daily", "column": "y"},
            "features": {
                "feast_project": "forecasting",
                "feature_service": "forecast_daily_v1",
                "history": {"feature_view": "target_recent", "column": "y_window"},
                "static": [],
                "lags": {"source": "plugin"},
                "history_window": 400,
            },
        },
        "time": {
            "timezone": "UTC",
            "grid": {"kind": "fixed", "every": "10m"},
            "data_lag": "1h",
            "runs": [{"name": "tick", "on": "period", "steps": ["predict"]}],
        },
        "model": {
            "plugin": "seasonal_naive",
            "plugin_version": ">=0.1,<1",
            "params": {"season_length": 5},
            "quantiles": [0.1, 0.5, 0.9],
            "seed": 42,
        },
        "horizon": {"steps": 10, "gap": 0},
        "backtest": {
            "strategy": "expanding",
            "n_origins": 6,
            "step": 5,
            "metrics": ["wape"],
            "breakdowns": ["h"],
        },
        "promotion": {"gate": {"metric": "skill_vs_snaive", "min": 0.05, "approval": "required"}},
        "monitoring": {"actuals": {"feature_service": "labels_daily_v1"}},
    }


IMAGE_REF = f"registry.example.com/peyto/models@sha256:{'9' * 64}"
_CAPS = (
    '{"requires_fit": true, "global_model": true, "past_covariates": false,'
    ' "future_covariates": false, "static_covariates": false, "output": "quantile"}'
)


def insert_model_image(
    conn: psycopg.Connection[Any],
    *,
    plugin: str = "catalog_only",
    version: str = "1.0.0",
    ref: str = IMAGE_REF,
) -> None:
    """An active ``core.model_images`` row (needs the super connection)."""
    conn.execute(
        "INSERT INTO core.model_images (ref, repository, lock_hash, plugin, plugin_version,"
        " capabilities, params_schema, contract, python, peyto_version, conformance,"
        " requirements, created_by) VALUES (%s, 'peyto/models', 'l', %s, %s, %s, '{}', '1.0',"
        " '3.12', '0.1', 'passed', '{}', 'tester')",
        (ref, plugin, version, _CAPS),
    )


def image_only_spec(db: Db, connect: Callable[[], psycopg.Connection[Any]]) -> str:
    """Register a spec whose plugin lives only in the catalog (insert its image row first).

    ``connect`` opens a new connection each call (the catalog closes what it opens).
    """
    from peyto.plugins.catalog import PluginCatalog

    name = f"s_{uuid4().hex[:10]}"
    content = spec_content(name)
    content["model"] = {
        "plugin": "catalog_only",
        "plugin_version": ">=1,<2",
        "params": {},
        "quantiles": [0.5],
    }
    SpecStore().register(
        db["api"],
        ForecastSpec.model_validate(content),
        submitted_by="alice",
        plugins=discover_plugins(),
        at=AT,
        catalog=PluginCatalog(connect),
    )
    return name


def new_spec(db: Db, name: str | None = None) -> str:
    """Register a fresh spec (unique name unless given) and return its name."""
    name = name or f"s_{uuid4().hex[:10]}"
    SpecStore().register(
        db["api"],
        ForecastSpec.model_validate(spec_content(name)),
        submitted_by="alice",
        plugins=discover_plugins(),
        at=AT,
    )
    return name


def register_model(
    db: Db,
    root: str,
    name: str,
    tmp_path: Path,
    *,
    promote: bool = True,
    plugin_version: str | None = None,
) -> int:
    """Register a SeasonalNaive version under ``name`` and optionally make it champion."""
    registry = FilesystemRegistry(root)
    model_dir = tmp_path / f"model_{uuid4().hex[:6]}"
    _, artifact = save_model(model_dir)
    if plugin_version is not None:
        artifact = dataclasses.replace(artifact, plugin_version=plugin_version)
    version = registry.register(name, str(model_dir), artifact, make_manifest(), {})
    if promote:
        gate = GateResult(checks=(Check("a", "passed", ""),), candidate_version=version)
        service.promote(db["api"], registry, name, version, actor="alice", reason="t", gate=gate)
    return version


def worker_ctx(
    container: PostgresContainer,
    user: str,
    tmp_path: Path,
    *,
    features: FeatureSource,
    registry: ModelRegistry | None = None,
    worker_id: str = "w1",
    image_tag: str = "img:test",
) -> WorkerContext:
    """A worker context whose app connections log in as ``user`` on the test container.

    The registry defaults to a filesystem registry under ``tmp_path / "reg"``; scratch space
    is ``tmp_path / "work"``.
    """

    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=container.get_container_host_ip(),
            port=int(container.get_exposed_port(5432)),
            user=user,
            dbname=APP_DB,
            autocommit=True,
        )

    return WorkerContext(
        connect=connect,
        features=features,
        registry=registry if registry is not None else FilesystemRegistry(tmp_path / "reg"),
        image_tag=image_tag,
        workdir=tmp_path / "work",
        worker_id=worker_id,
    )


def job_row(conn: psycopg.Connection[Any], job_id: UUID) -> dict[str, Any]:
    """The ``core.jobs`` row of ``job_id`` as a dict (needs SELECT: use the super connection)."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM core.jobs WHERE id = %s", (job_id,))
        row = cur.fetchone()
    assert row is not None
    return row


def run_manifest(conn: psycopg.Connection[Any], job_id: UUID) -> dict[str, Any]:
    """The manifest recorded on the (single) run row of ``job_id``."""
    row = conn.execute("SELECT manifest FROM core.runs WHERE job_id = %s", (job_id,)).fetchone()
    assert row is not None
    return dict(row[0])


def scalar(conn: psycopg.Connection[Any], query: str, *params: Any) -> Any:
    """The first column of the first row of ``query``."""
    row = conn.execute(query, params).fetchone()
    assert row is not None
    return row[0]


def lineage_events(directory: Path) -> list[dict[str, Any]]:
    """Every OpenLineage event the file emitter wrote under ``directory``, in order."""
    path = directory / EVENTS_FILE
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def simulate_ticks(
    client: ApiClient,
    state: FireState,
    start: datetime,
    end: datetime,
    catch_up: timedelta,
    step: timedelta = timedelta(minutes=1),
) -> TickReport:
    """Run a scheduler tick every ``step`` in ``(start, end]``; the reports are summed."""
    total = TickReport()
    now = start
    while now < end:
        now += step
        report = run_tick(client, state, now, catch_up)
        total.created += report.created
        total.collapsed += report.collapsed
        total.rejected += report.rejected
        total.superseded += report.superseded
        total.unavailable |= report.unavailable
    return total


class FakeImageExecutor(SubprocessExecutor):
    """A subprocess executor that accepts model images: the child runs in this environment,
    where the plugin is installed, standing in for the container that would hold it."""

    def __init__(self) -> None:
        super().__init__()
        self.checked: list[str] = []

    def check_image(self, image: ImageRef) -> None:
        self.checked.append(str(image))
