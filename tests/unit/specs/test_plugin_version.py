"""Tests for plugin_version range enforcement (T7 / I-23)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import pytest
from pydantic import BaseModel

from peyto.contracts import Capabilities
from peyto.specs.model import ForecastSpec
from peyto.specs.validation import validate_spec
from peyto.worker.specs import plugin_class


class MockParamsSchema(BaseModel):
    """Empty params schema for testing."""

    pass


@dataclass
class MockPlugin:
    """A mock plugin with a specific version for testing."""

    name: ClassVar[str] = "mock_plugin"
    version: ClassVar[str] = "0.2.0"
    capabilities: ClassVar[Capabilities] = Capabilities(
        requires_fit=False,
        global_model=False,
        past_covariates=False,
        future_covariates=False,
        static_covariates=False,
        output="point",
    )
    params_schema: ClassVar[type[BaseModel]] = MockParamsSchema


def test_plugin_version_satisfied(spec_dict: dict) -> None:
    """Plugin version satisfies the spec's plugin_version range."""
    spec_dict["model"]["plugin_version"] = ">=0.1,<1.0"
    spec = ForecastSpec.model_validate(spec_dict)

    plugins = {"mock_plugin": MockPlugin}
    report = validate_spec(spec, plugins=plugins)

    # Should have no issues related to plugin_version
    plugin_version_issues = [issue for issue in report.issues if "plugin_version" in issue.path]
    assert len(plugin_version_issues) == 0


def test_plugin_version_unsatisfied(spec_dict: dict) -> None:
    """Plugin version does not satisfy the spec's plugin_version range."""
    spec_dict["model"]["plugin_version"] = ">=1.0"
    spec = ForecastSpec.model_validate(spec_dict)

    plugins = {"mock_plugin": MockPlugin}
    report = validate_spec(spec, plugins=plugins)

    # Should have an issue about plugin_version
    plugin_version_issues = [issue for issue in report.issues if "plugin_version" in issue.path]
    assert len(plugin_version_issues) == 1
    assert "does not satisfy" in plugin_version_issues[0].message
    assert "0.2.0" in plugin_version_issues[0].message
    assert ">=1.0" in plugin_version_issues[0].message


def test_plugin_version_invalid_specifier(spec_dict: dict) -> None:
    """Spec has an invalid plugin_version specifier."""
    spec_dict["model"]["plugin_version"] = "not-a-valid-version"
    spec = ForecastSpec.model_validate(spec_dict)

    plugins = {"mock_plugin": MockPlugin}
    report = validate_spec(spec, plugins=plugins)

    # Should have an issue about invalid specifier
    plugin_version_issues = [issue for issue in report.issues if "plugin_version" in issue.path]
    assert len(plugin_version_issues) == 1
    assert "invalid" in plugin_version_issues[0].message.lower()


def test_plugin_missing(spec_dict: dict) -> None:
    """Plugin is not installed."""
    spec_dict["model"]["plugin_version"] = ">=0.1"
    spec = ForecastSpec.model_validate(spec_dict)

    plugins = {}  # No plugins installed
    report = validate_spec(spec, plugins=plugins)

    # Should have an issue about unknown plugin
    plugin_issues = [issue for issue in report.issues if "model.plugin" in issue.path]
    assert len(plugin_issues) == 1
    assert "unknown plugin" in plugin_issues[0].message


def test_plugin_class_raises_on_version_mismatch(spec_dict: dict) -> None:
    """plugin_class raises a clear error when version doesn't match."""
    spec_dict["model"]["plugin_version"] = ">=1.0"
    spec = ForecastSpec.model_validate(spec_dict)

    plugins = {"mock_plugin": MockPlugin}

    with pytest.raises(LookupError) as exc_info:
        plugin_class(spec, plugins=plugins)

    assert "does not satisfy" in str(exc_info.value)
    assert "0.2.0" in str(exc_info.value)
    assert ">=1.0" in str(exc_info.value)


def test_plugin_class_raises_on_invalid_specifier(spec_dict: dict) -> None:
    """plugin_class raises LookupError when version specifier is invalid."""
    spec_dict["model"]["plugin_version"] = "not-a-valid-version"
    spec = ForecastSpec.model_validate(spec_dict)

    plugins = {"mock_plugin": MockPlugin}

    with pytest.raises(LookupError) as exc_info:
        plugin_class(spec, plugins=plugins)

    assert "invalid version specifier" in str(exc_info.value)
    assert "not-a-valid-version" in str(exc_info.value)


@pytest.fixture
def spec_dict() -> dict:
    """A minimal valid spec for testing."""
    return {
        "metadata": {"name": "test_spec", "owner": "test_team"},
        "data": {
            "series_keys": ["series_a"],
            "target": {"feature_view": "target_view", "column": "y"},
            "features": {
                "feast_project": "test_project",
                "feature_service": "test_service",
                "history": {"feature_view": "history_view", "column": "y"},
                "history_window": 10,
            },
        },
        "time": {
            "timezone": "UTC",
            "grid": {"kind": "fixed", "every": "1d"},
            "data_lag": "1d",
            "runs": [{"name": "daily", "steps": ["1"], "cron": "0 0 * * *"}],
        },
        "model": {
            "plugin": "mock_plugin",
            "plugin_version": ">=0.1",
            "params": {},
        },
        "horizon": {"steps": 7, "gap": 0},
        "backtest": {
            "strategy": "expanding",
            "n_origins": 3,
            "step": 7,
            "metrics": ["mae"],
        },
        "monitoring": {"actuals": {"feature_service": "actuals_service"}},
    }
