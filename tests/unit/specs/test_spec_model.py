"""ForecastSpec structure: the doc YAML parses; extras, bounds and bad names are refused."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from peyto.specs.model import ForecastSpec


def _set(d: dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    node: dict[str, Any] = d
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value


def test_doc_yaml_parses(doc_dict: dict[str, Any]) -> None:
    spec = ForecastSpec.model_validate(doc_dict)
    assert spec.api_version == "forecast.platform/v0"
    assert spec.kind == "ForecastSpec"
    assert spec.metadata.name == "entity_daily"
    assert spec.metadata.owner == "ds-team"
    assert spec.data.series_keys == ["entity_id"]
    assert spec.data.target.feature_view == "target_daily"
    assert spec.data.target.column == "y"
    features = spec.data.features
    assert features.feast_project == "forecasting"
    assert features.feature_service == "forecast_daily_v1"
    assert features.history.feature_view == "target_recent"
    assert features.history.column == "y_window"
    assert features.static == ["sector", "size_bucket"]
    assert features.events is not None
    assert features.events.feature_view == "event_calendar"
    assert features.events.use == "model_input"
    assert features.lags.source == "plugin"
    assert features.history_window == 400
    assert spec.time.timezone == "America/Toronto"
    assert spec.time.grid == {"kind": "calendar", "calendar": "tsx"}
    assert spec.time.data_lag == timedelta(hours=6)
    assert [r.name for r in spec.time.runs] == ["daily", "evaluate"]
    assert spec.model.plugin == "mlforecast_lgbm"
    assert spec.model.params["lags"] == [1, 2, {"every": "7d"}, 21]
    assert spec.model.params["num_leaves"] == 127
    assert spec.model.quantiles == [0.1, 0.5, 0.9]
    assert spec.model.seed == 42
    assert spec.horizon.steps == 10
    assert spec.horizon.gap == 0
    assert spec.backtest.strategy == "expanding"
    assert spec.backtest.n_origins == 6
    assert spec.backtest.step == 5
    assert spec.backtest.metrics == ["wape", "mase", "bias", "skill_vs_snaive"]
    assert spec.backtest.breakdowns == ["h", "event_window"]
    assert spec.promotion.gate == {"metric": "skill_vs_snaive", "min": 0.05, "approval": "required"}
    assert spec.monitoring.actuals.feature_service == "labels_daily_v1"


def test_defaults(doc_dict: dict[str, Any]) -> None:
    _set(doc_dict, "model", {"plugin": "seasonal_naive", "plugin_version": ">=0.1"})
    _set(doc_dict, "horizon", {"steps": 3})
    del doc_dict["data"]["features"]["static"]
    del doc_dict["data"]["features"]["events"]
    del doc_dict["data"]["features"]["lags"]
    del doc_dict["backtest"]["breakdowns"]
    del doc_dict["promotion"]
    del doc_dict["apiVersion"]
    del doc_dict["kind"]
    spec = ForecastSpec.model_validate(doc_dict)
    assert spec.api_version == "forecast.platform/v0"
    assert spec.kind == "ForecastSpec"
    assert spec.model.params == {}
    assert spec.model.quantiles == [0.5]
    assert spec.model.seed is None
    assert spec.horizon.gap == 0
    assert spec.data.features.static == []
    assert spec.data.features.events is None
    assert spec.data.features.lags.source == "plugin"
    assert spec.backtest.breakdowns == []
    assert spec.promotion.gate == {}


@pytest.mark.parametrize("name", ["a", "s2", "entity_daily", "a" * 41])
def test_valid_names(doc_dict: dict[str, Any], name: str) -> None:
    _set(doc_dict, "metadata.name", name)
    assert ForecastSpec.model_validate(doc_dict).metadata.name == name


@pytest.mark.parametrize("name", ["Entity", "1spec", "_x", "a" * 42, "has space", "dash-name", ""])
def test_invalid_names(doc_dict: dict[str, Any], name: str) -> None:
    _set(doc_dict, "metadata.name", name)
    with pytest.raises(ValidationError):
        ForecastSpec.model_validate(doc_dict)


@pytest.mark.parametrize(
    "path",
    [
        "surprise",
        "metadata.surprise",
        "data.surprise",
        "data.target.surprise",
        "data.features.surprise",
        "data.features.history.surprise",
        "data.features.events.surprise",
        "data.features.lags.surprise",
        "time.surprise",
        "model.surprise",
        "horizon.surprise",
        "backtest.surprise",
        "promotion.surprise",
        "monitoring.surprise",
        "monitoring.actuals.surprise",
    ],
)
def test_extra_keys_rejected(doc_dict: dict[str, Any], path: str) -> None:
    _set(doc_dict, path, "x")
    with pytest.raises(ValidationError):
        ForecastSpec.model_validate(doc_dict)


@pytest.mark.parametrize("quantiles", [[0.025, 0.975], [0.123456], [0.5], []])
def test_loose_quantiles_accepted(doc_dict: dict[str, Any], quantiles: list[float]) -> None:
    _set(doc_dict, "model.quantiles", quantiles)
    assert ForecastSpec.model_validate(doc_dict).model.quantiles == quantiles


@pytest.mark.parametrize("q", [0.0, 1.0, -0.1, 1.5])
def test_quantiles_out_of_range(doc_dict: dict[str, Any], q: float) -> None:
    _set(doc_dict, "model.quantiles", [q])
    with pytest.raises(ValidationError):
        ForecastSpec.model_validate(doc_dict)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("apiVersion", "forecast.platform/v1"),
        ("kind", "Other"),
        ("data.series_keys", []),
        ("data.features.history_window", 0),
        ("data.features.events.use", "bogus"),
        ("data.features.lags.source", "bogus"),
        ("horizon.steps", 0),
        ("horizon.gap", -1),
        ("backtest.strategy", "walk_forward"),
        ("backtest.n_origins", 0),
        ("backtest.step", 0),
        ("backtest.metrics", []),
    ],
)
def test_literals_and_bounds(doc_dict: dict[str, Any], path: str, value: Any) -> None:
    _set(doc_dict, path, value)
    with pytest.raises(ValidationError):
        ForecastSpec.model_validate(doc_dict)


def test_events_adjustment_accepted(doc_dict: dict[str, Any]) -> None:
    _set(doc_dict, "data.features.events.use", "adjustment")
    spec = ForecastSpec.model_validate(doc_dict)
    assert spec.data.features.events is not None
    assert spec.data.features.events.use == "adjustment"


def test_lags_source_store_accepted(doc_dict: dict[str, Any]) -> None:
    _set(doc_dict, "data.features.lags.source", "store")
    assert ForecastSpec.model_validate(doc_dict).data.features.lags.source == "store"
