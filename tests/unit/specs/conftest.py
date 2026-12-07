"""Shared fixtures for spec tests: the doc YAML, local market calendars, installed plugins."""

from __future__ import annotations

import copy
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

import pytest
import yaml

from peyto.contracts import Forecaster
from peyto.plugins.discovery import discover_plugins
from peyto.specs.model import ForecastSpec
from peyto.specs.validation import ValidationReport, validate_spec
from peyto.timegrid import InMemoryCalendarSource

# The design doc's YAML example, with two long flow mappings folded to block style and
# "on" quoted: PyYAML implements YAML 1.1, where a bare `on:` key parses as boolean True.
DOC_YAML = """\
apiVersion: forecast.platform/v0
kind: ForecastSpec
metadata: { name: entity_daily, owner: ds-team }
data:
  series_keys: [entity_id]
  target: { feature_view: target_daily, column: y }
  features:
    feast_project: forecasting
    feature_service: forecast_daily_v1
    history: { feature_view: target_recent, column: y_window }
    static: [sector, size_bucket]
    events: { feature_view: event_calendar, use: model_input }
    lags: { source: plugin }
    history_window: 400
time:
  timezone: America/Toronto
  grid: { kind: calendar, calendar: tsx }
  data_lag: 6h
  runs:
    - { name: daily, "on": period, steps: [materialize, predict], deadline: 45m }
    - { name: evaluate, cron: "0 20 * * 1-5", steps: [evaluate] }
model:
  plugin: mlforecast_lgbm
  plugin_version: ">=0.1,<1"
  params:
    lags: [1, 2, { every: 7d }, 21]
    lag_transforms: { 1: [rolling_mean_5, rolling_mean_21] }
    num_leaves: 127
  quantiles: [0.1, 0.5, 0.9]
  seed: 42
horizon: { steps: 10, gap: 0 }
backtest:
  strategy: expanding
  n_origins: 6
  step: 5
  metrics: [wape, mase, bias, skill_vs_snaive]
  breakdowns: [h, event_window]
promotion: { gate: { metric: skill_vs_snaive, min: 0.05, approval: required } }
monitoring:
  actuals: { feature_service: labels_daily_v1 }
"""

_FIRST = date(2026, 11, 2)
_LAST = date(2027, 1, 31)
_HOLIDAYS = frozenset({date(2026, 12, 25), date(2026, 12, 28)})


def _market_days() -> list[date]:
    days = (_FIRST + timedelta(days=i) for i in range((_LAST - _FIRST).days + 1))
    return [d for d in days if d.weekday() < 5 and d not in _HOLIDAYS]


@pytest.fixture
def doc_dict() -> dict[str, Any]:
    loaded = yaml.safe_load(DOC_YAML)
    assert isinstance(loaded, dict)
    return loaded


@pytest.fixture
def spec_dict(doc_dict: dict[str, Any]) -> dict[str, Any]:
    """The doc example adapted to an installed plugin: seasonal_naive, no covariates."""
    d = copy.deepcopy(doc_dict)
    d["model"] = {
        "plugin": "seasonal_naive",
        "plugin_version": ">=0.1,<1",
        "params": {"season_length": 5},
        "quantiles": [0.1, 0.5, 0.9],
        "seed": 42,
    }
    d["data"]["features"]["static"] = []
    del d["data"]["features"]["events"]
    return d


@pytest.fixture
def calendars() -> InMemoryCalendarSource:
    return InMemoryCalendarSource({"tsx": _market_days()})


@pytest.fixture(scope="session")
def plugins() -> dict[str, type[Forecaster]]:
    return discover_plugins()


@pytest.fixture
def check(
    plugins: dict[str, type[Forecaster]], calendars: InMemoryCalendarSource
) -> Callable[..., ValidationReport]:
    """Validate a spec dict against the installed plugins and local calendars."""

    def _check(d: dict[str, Any], **kwargs: Any) -> ValidationReport:
        kw: dict[str, Any] = {"plugins": plugins, "calendars": calendars}
        kw.update(kwargs)
        return validate_spec(ForecastSpec.model_validate(d), **kw)

    return _check
