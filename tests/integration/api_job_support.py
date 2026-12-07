"""Helpers for the chain, run, job and forecast API tests."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
from contract import make_manifest, save_model

from peyto.plugins.discovery import discover_plugins
from peyto.promotion import service
from peyto.promotion.gate import Check, GateResult
from peyto.registry import FilesystemRegistry
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore

__all__ = ["AT", "new_spec", "register_model", "spec_content"]

Db = dict[str, psycopg.Connection[Any]]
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


def new_spec(db: Db) -> str:
    """Register a fresh spec (unique name) and return its name."""
    name = f"s_{uuid4().hex[:10]}"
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
