"""The M5 showcase spec parses and passes the platform's spec validation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from peyto.plugins.discovery import discover_plugins
from peyto.promotion.gate import GateConfig
from peyto.specs.model import ForecastSpec
from peyto.specs.store import load_spec_yaml
from peyto.specs.validation import validate_spec
from peyto.timegrid import InMemoryCalendarSource

SPEC = Path(__file__).parents[3] / "showcase" / "specs" / "m5_ca1_units.yaml"
# After the end of M5 (2016-05-22), for the validator's grid checks.
AT = datetime(2016, 4, 24, 12, tzinfo=UTC)


@pytest.fixture
def spec() -> ForecastSpec:
    return load_spec_yaml(SPEC.read_text(encoding="utf-8"))


def test_spec_passes_all_validation_layers(spec: ForecastSpec) -> None:
    report = validate_spec(
        spec, plugins=discover_plugins(), calendars=InMemoryCalendarSource({}), at=AT
    )
    assert report.issues == ()


def test_spec_describes_the_daily_la_grid_and_the_28_day_horizon(spec: ForecastSpec) -> None:
    assert spec.time.timezone == "America/Los_Angeles"
    assert spec.time.grid == {"kind": "fixed", "every": "1d"}
    assert spec.horizon.steps == 28
    assert (spec.backtest.n_origins, spec.backtest.step) == (10, 7)
    assert spec.time.runs == []


def test_gate_requires_skill_versus_the_benchmark_and_an_approver(spec: ForecastSpec) -> None:
    gate = GateConfig.model_validate(spec.promotion.gate)
    assert (gate.metric, gate.min, gate.approval) == ("skill_vs_snaive", 0.0, "required")


def test_first_version_is_the_seasonal_naive_benchmark(spec: ForecastSpec) -> None:
    assert spec.model.plugin == "seasonal_naive"
    assert spec.model.params == {"season_length": 7}


def test_feature_store_names_match_the_compose_stack_repo(spec: ForecastSpec) -> None:
    """The names scripts/compose_smoke.py's spec uses against the stack's Feast repo."""
    data = spec.data
    assert (data.target.feature_view, data.target.column) == ("target_values", "y")
    assert data.features.feast_project == "forecasting"
    assert data.features.feature_service == "target_values_v1"
    assert (data.features.history.feature_view, data.features.history.column) == (
        "target_recent",
        "y_window",
    )
    assert data.series_keys == ["entity_id"]
