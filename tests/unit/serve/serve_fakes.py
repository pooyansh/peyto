"""Fakes shared by the serve unit tests: a Feast-shaped online store and a model registry."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import pyarrow.compute as pc
from fastapi import FastAPI

from peyto.api.deps import Principal
from peyto.contracts import ForecastInputs, ForecastOutput, value_columns
from peyto.features.keys import target_key
from peyto.features.online import FeastOnlineSource
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.serve.app import create_app
from peyto.serve.auth import get_principal
from peyto.serve.models import LoadedModel, ModelCache, ServedSpec
from peyto.serve.settings import ServeSettings
from peyto.specs.model import ForecastSpec
from peyto.timegrid import FixedGrid, TimeGrid

NAME = "spec_a"
STEP = timedelta(minutes=10)
NOW = datetime(2026, 12, 8, 12, 5, tzinfo=UTC)  # 5 minutes into a period, data_lag 2m
ORIGIN = datetime(2026, 12, 8, 11, 50, tzinfo=UTC)  # the last period complete by NOW
WINDOW = 12

CONTENT: dict[str, Any] = {
    "metadata": {"name": NAME, "owner": "ds-team"},
    "data": {
        "series_keys": ["entity_id"],
        "target": {"feature_view": "target_values", "column": "y"},
        "features": {
            "feast_project": "forecasting",
            "feature_service": "forecast_v1",
            "history": {"feature_view": "target_recent", "column": "y_window"},
            "static": [],
            "lags": {"source": "plugin"},
            "history_window": WINDOW,
        },
    },
    "time": {
        "timezone": "UTC",
        "grid": {"kind": "fixed", "every": "10m"},
        "data_lag": "2m",
        "runs": [{"name": "tick", "on": "period", "steps": ["predict"]}],
    },
    "model": {
        "plugin": "seasonal_naive",
        "plugin_version": ">=0.1,<1",
        "params": {"season_length": 5},
        "quantiles": [0.1, 0.5, 0.9],
        "seed": 42,
    },
    "horizon": {"steps": 4, "gap": 0},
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


def make_spec(gap: int = 0) -> ForecastSpec:
    content = copy.deepcopy(CONTENT)
    content["horizon"]["gap"] = gap
    return ForecastSpec.model_validate(content)


def make_grid() -> TimeGrid:
    return FixedGrid(STEP, "UTC")


class _Result:
    def __init__(self, data: dict[str, list[Any]]) -> None:
        self._data = data

    def to_dict(self) -> dict[str, list[Any]]:
        return self._data


class FakeStore:
    """The slice of ``feast.FeatureStore`` the online source calls."""

    def __init__(self, n_values: int = 20) -> None:
        self.rows: dict[str, tuple[list[float], list[str], str]] = {}
        self.n_values = n_values
        self.down = False

    def put(self, sid: str, end: datetime, base: float = 100.0) -> None:
        n = self.n_values
        starts = [end - STEP * (n - 1 - i) for i in range(n)]
        ys = [base + (i % 5) + i * 0.1 for i in range(n)]
        self.rows[sid] = (ys, [target_key(s) for s in starts], target_key(end))

    def get_online_features(self, *, features: list[str], entity_rows: list[dict[str, str]]) -> Any:
        if self.down:
            raise ConnectionError("online store down")
        ids = [r["entity_id"] for r in entity_rows]
        got = [self.rows.get(i) for i in ids]
        return _Result(
            {
                "entity_id": ids,
                "y_window": [g[0] if g else None for g in got],
                "ds_window": [g[1] if g else None for g in got],
                "window_end": [g[2] if g else None for g in got],
            }
        )


class FakeRegistry:
    """Only ``resolve``: ModelCache gets its loader injected."""

    def __init__(self) -> None:
        self.aliases: dict[str, int] = {"champion": 1}

    def resolve(self, name: str, alias: str) -> int | None:
        return self.aliases.get(alias)


class OffsetModel:
    """Seasonal naive plus ``1000 * version``: a response says which version made its rows."""

    def __init__(self, version: int) -> None:
        self._offset = 1000.0 * version
        self._inner = SeasonalNaive()

    def predict(self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)) -> Any:
        out = self._inner.predict(inputs, quantiles=quantiles)
        table = out.table
        for name in value_columns(quantiles):
            at = table.schema.get_field_index(name)
            table = table.set_column(at, name, pc.add(table[name], self._offset))
        return ForecastOutput(table, out.quantiles)


def loaded(version: int) -> LoadedModel:
    return LoadedModel(version, OffsetModel(version), "seasonal_naive", {})  # type: ignore[arg-type]


class Env:
    def __init__(
        self,
        *,
        max_series: int = 3,
        all_specs: bool = False,
        gap: int = 0,
        grid: TimeGrid | None = None,
    ) -> None:
        self.stored: list[str] = [NAME]  # what the spec lister returns when all_specs is set
        self.store = FakeStore()
        self.registry = FakeRegistry()
        served = ServedSpec(3, make_spec(gap), grid or make_grid())
        self.cache = ModelCache(
            self.registry,  # type: ignore[arg-type]
            () if all_specs else (NAME,),
            lambda _: served,
            loader=lambda spec, version: loaded(version),
            spec_lister=(lambda: list(self.stored)) if all_specs else None,
        )
        self.cache.refresh()
        self.logged: list[Any] = []
        self.now = NOW
        self.principal = Principal("tester", frozenset({"viewer"}))
        settings = ServeSettings(
            dsn="postgresql://x",
            specs=("*",) if all_specs else (NAME,),
            max_series=max_series,
        )
        self.app: FastAPI = create_app(
            settings,
            cache=self.cache,
            online=FeastOnlineSource(self.store),
            clock=lambda: self.now,
            request_log=self.logged.append,
        )
        self.app.dependency_overrides[get_principal] = lambda: self.principal
