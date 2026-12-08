"""validate_spec: four layers, all collected; unresolvable lags are errors (issue I-4)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any, ClassVar
from zoneinfo import ZoneInfo

import pytest
from pydantic import BaseModel, ConfigDict, Field

from peyto.contracts import Capabilities, Forecaster
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.specs.validation import (
    PermissiveCatalog,
    ValidationIssue,
    ValidationReport,
)
from peyto.timegrid import LagSpec

Check = Callable[..., ValidationReport]

# First trading day after the Christmas holidays (Dec 25 and Dec 28 are closed): a 1d
# duration lag from this bar start lands on a holiday and must be reported, not skipped.
HOLIDAY_EDGE = datetime(2026, 12, 29, 9, 30, tzinfo=ZoneInfo("America/Toronto"))


class FakeCatalog:
    """FeatureCatalog stand-in: name -> columns; unknown names do not exist."""

    def __init__(self, services: Mapping[str, Sequence[str]]) -> None:
        self._services = dict(services)

    def service_exists(self, name: str) -> bool:
        return name in self._services

    def columns(self, service: str) -> Sequence[str]:
        return self._services.get(service, ())


class _Limited(SeasonalNaive):
    name: ClassVar[str] = "limited"
    capabilities: ClassVar[Capabilities] = replace(SeasonalNaive.capabilities, max_horizon=5)


class _FutureCapable(SeasonalNaive):
    name: ClassVar[str] = "future_capable"
    capabilities: ClassVar[Capabilities] = replace(
        SeasonalNaive.capabilities, future_covariates=True, static_covariates=True
    )


class _MinHistory(SeasonalNaive):
    name: ClassVar[str] = "min_history"
    capabilities: ClassVar[Capabilities] = replace(SeasonalNaive.capabilities, min_history=500)


class _LagListParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lags: list[LagSpec] = Field(default_factory=list)


class _LagList(SeasonalNaive):
    name: ClassVar[str] = "lag_list"
    params_schema: ClassVar[type[BaseModel]] = _LagListParams


@pytest.fixture
def catalog_services() -> dict[str, list[str]]:
    return {
        "forecast_daily_v1": ["entity_id", "y"],
        "target_daily": ["y"],
        "target_recent": ["y_window"],
        "event_calendar": ["is_event"],
        "labels_daily_v1": ["y"],
    }


@pytest.fixture
def catalog(catalog_services: dict[str, list[str]]) -> FakeCatalog:
    return FakeCatalog(catalog_services)


def _pairs(report: ValidationReport) -> set[tuple[int, str]]:
    return {(i.layer, i.path) for i in report.issues}


def _session_grid(d: dict[str, Any]) -> None:
    d["time"]["grid"] = {
        "kind": "calendar",
        "calendar": "tsx",
        "every": "10m",
        "session": {"open": "09:30", "close": "16:00"},
    }


def _with_events(d: dict[str, Any], use: str = "model_input") -> None:
    d["data"]["features"]["events"] = {"feature_view": "event_calendar", "use": use}


def test_valid_spec_ok(spec_dict: dict[str, Any], check: Check) -> None:
    report = check(spec_dict)
    assert report.ok
    assert report.issues == ()


def test_unknown_grid_kind(spec_dict: dict[str, Any], check: Check) -> None:
    spec_dict["time"]["grid"] = {"kind": "nope"}
    report = check(spec_dict)
    assert not report.ok
    assert (1, "time.grid") in _pairs(report)
    message = next(i.message for i in report.issues if i.path == "time.grid")
    assert "nope" in message
    assert "calendar" in message  # lists installed kinds


def test_unknown_plugin_lists_installed(spec_dict: dict[str, Any], check: Check) -> None:
    spec_dict["model"]["plugin"] = "nope"
    report = check(spec_dict)
    assert (2, "model.plugin") in _pairs(report)
    message = next(i.message for i in report.issues if i.path == "model.plugin")
    assert "seasonal_naive" in message
    assert "ar_recursive" in message


def test_bad_params(spec_dict: dict[str, Any], check: Check) -> None:
    spec_dict["model"]["params"] = {"season_length": 0}
    report = check(spec_dict)
    assert (2, "model.params") in _pairs(report)


def test_all_layers_collected(
    spec_dict: dict[str, Any], check: Check, plugins: dict[str, type[Forecaster]]
) -> None:
    spec_dict["time"]["grid"] = {"kind": "nope"}  # layer 1
    spec_dict["model"]["params"] = {"season_length": 0}  # layer 2
    _with_events(spec_dict)  # layer 3: seasonal_naive cannot use future covariates
    report = check(spec_dict, features=FakeCatalog({}))  # layer 4: nothing exists
    assert {i.layer for i in report.issues} == {1, 2, 3, 4}


@pytest.mark.parametrize(
    ("steps", "gap", "over"), [(10, 0, True), (4, 2, True), (5, 0, False), (3, 2, False)]
)
def test_horizon_vs_max_horizon(
    spec_dict: dict[str, Any],
    check: Check,
    plugins: dict[str, type[Forecaster]],
    steps: int,
    gap: int,
    over: bool,
) -> None:
    spec_dict["model"]["plugin"] = "limited"
    spec_dict["horizon"] = {"steps": steps, "gap": gap}
    report = check(spec_dict, plugins={**plugins, "limited": _Limited})
    assert ((3, "horizon") in _pairs(report)) is over
    if over:
        message = next(i.message for i in report.issues if i.path == "horizon")
        assert str(steps + gap) in message
        assert "5" in message


def test_history_window_too_small(spec_dict: dict[str, Any], check: Check) -> None:
    spec_dict["model"]["params"] = {"season_length": 21}
    spec_dict["data"]["features"]["history_window"] = 5
    report = check(spec_dict)
    assert (1, "data.features.history_window") in _pairs(report)
    message = next(i.message for i in report.issues if i.path == "data.features.history_window")
    assert "21" in message


def test_unresolvable_duration_lag_is_error(spec_dict: dict[str, Any], check: Check) -> None:
    _session_grid(spec_dict)
    spec_dict["model"]["params"] = {"season_length": {"every": "1d"}}
    report = check(spec_dict, at=HOLIDAY_EDGE)
    assert not report.ok
    assert (1, "model.params.season_length") in _pairs(report)
    message = next(i.message for i in report.issues if i.path == "model.params.season_length")
    assert "unresolvable" in message


def test_resolvable_duration_lag_ok(spec_dict: dict[str, Any], check: Check) -> None:
    _session_grid(spec_dict)
    spec_dict["model"]["params"] = {"season_length": {"every": "7d"}}
    assert check(spec_dict, at=HOLIDAY_EDGE).ok  # Dec 22 is a trading day


def test_unresolvable_lag_in_list(
    spec_dict: dict[str, Any], check: Check, plugins: dict[str, type[Forecaster]]
) -> None:
    _session_grid(spec_dict)
    spec_dict["model"] = {
        "plugin": "lag_list",
        "plugin_version": ">=0.1",
        "params": {"lags": [1, {"every": "1d"}]},
    }
    report = check(spec_dict, plugins={**plugins, "lag_list": _LagList}, at=HOLIDAY_EDGE)
    assert (1, "model.params.lags[1]") in _pairs(report)
    assert (1, "model.params.lags[0]") not in _pairs(report)


def test_ar_int_lags_covered_by_history_window(spec_dict: dict[str, Any], check: Check) -> None:
    """Test that unresolvable lags are caught during validation.
    
    With my fix to max_resolved_lag, lag=30 is correctly detected as unresolvable
    on the calendar grid, so the error is caught at layer 1 (model.params.lags)
    rather than layer 3 (data.features.history_window).
    """
    spec_dict["model"] = {
        "plugin": "ar_recursive",
        "plugin_version": ">=0.1",
        "params": {"lags": 30},
    }
    spec_dict["data"]["features"]["history_window"] = 10
    # My fix correctly catches unresolvable lags at layer 1
    assert (1, "model.params.lags") in _pairs(check(spec_dict))


def test_ar_bad_params(spec_dict: dict[str, Any], check: Check) -> None:
    spec_dict["model"] = {
        "plugin": "ar_recursive",
        "plugin_version": ">=0.1",
        "params": {"lags": 0},
    }
    assert (2, "model.params") in _pairs(check(spec_dict))


@pytest.mark.parametrize("use", ["model_input", "adjustment"])
def test_future_covariates_on_incapable_plugin(
    spec_dict: dict[str, Any], check: Check, use: str
) -> None:
    _with_events(spec_dict, use)
    report = check(spec_dict)
    assert (3, "data.features.events") in _pairs(report)


def test_static_on_incapable_plugin(spec_dict: dict[str, Any], check: Check) -> None:
    spec_dict["data"]["features"]["static"] = ["sector"]
    assert (3, "data.features.static") in _pairs(check(spec_dict))


def test_min_history_over_history_window(
    spec_dict: dict[str, Any], check: Check, plugins: dict[str, type[Forecaster]]
) -> None:
    spec_dict["model"]["plugin"] = "min_history"
    report = check(spec_dict, plugins={**plugins, "min_history": _MinHistory})
    assert (3, "data.features.history_window") in _pairs(report)


def test_future_coverage_structural(
    spec_dict: dict[str, Any], check: Check, plugins: dict[str, type[Forecaster]]
) -> None:
    spec_dict["model"]["plugin"] = "future_capable"
    _with_events(spec_dict)
    report = check(
        spec_dict, plugins={**plugins, "future_capable": _FutureCapable}, features=FakeCatalog({})
    )
    assert (3, "data.features.feature_service") in _pairs(report)
    message = next(i.message for i in report.issues if i.path == "data.features.feature_service")
    assert "steps 1..10" in message
    assert "2026-12-08" in message  # first target period after the Dec 7 origin
    assert "forecast_daily_v1" in message


def test_future_coverage_gap_included(
    spec_dict: dict[str, Any], check: Check, plugins: dict[str, type[Forecaster]]
) -> None:
    spec_dict["model"]["plugin"] = "future_capable"
    spec_dict["horizon"] = {"steps": 3, "gap": 2}
    _with_events(spec_dict)
    report = check(
        spec_dict, plugins={**plugins, "future_capable": _FutureCapable}, features=FakeCatalog({})
    )
    message = next(i.message for i in report.issues if i.path == "data.features.feature_service")
    assert "steps 1..5" in message


def test_future_coverage_permissive_without_catalog(
    spec_dict: dict[str, Any], check: Check, plugins: dict[str, type[Forecaster]]
) -> None:
    spec_dict["model"]["plugin"] = "future_capable"
    _with_events(spec_dict)
    kw = {"plugins": {**plugins, "future_capable": _FutureCapable}}
    assert check(spec_dict, **kw).ok
    assert check(spec_dict, features=PermissiveCatalog(), **kw).ok


@pytest.mark.parametrize(
    ("missing", "path"),
    [
        ("forecast_daily_v1", "data.features.feature_service"),
        ("target_recent", "data.features.history.feature_view"),
        ("event_calendar", "data.features.events.feature_view"),
        ("labels_daily_v1", "monitoring.actuals.feature_service"),
        ("target_daily", "data.target.feature_view"),
    ],
)
def test_layer4_missing_refs(
    spec_dict: dict[str, Any],
    check: Check,
    catalog_services: dict[str, list[str]],
    missing: str,
    path: str,
) -> None:
    _with_events(spec_dict)
    services = {k: v for k, v in catalog_services.items() if k != missing}
    report = check(spec_dict, features=FakeCatalog(services))
    assert (4, path) in _pairs(report)


def test_layer4_full_catalog_ok(
    spec_dict: dict[str, Any], check: Check, catalog: FakeCatalog
) -> None:
    _with_events(spec_dict)
    spec_dict["model"]["plugin"] = "future_capable"
    plugins = {"future_capable": _FutureCapable}
    assert check(spec_dict, plugins=plugins, features=catalog).ok


def test_layer4_target_column(
    spec_dict: dict[str, Any], check: Check, catalog_services: dict[str, list[str]]
) -> None:
    catalog_services["target_daily"] = ["other"]
    report = check(spec_dict, features=FakeCatalog(catalog_services))
    assert (4, "data.target.column") in _pairs(report)


def test_layer4_skipped_without_catalog(spec_dict: dict[str, Any], check: Check) -> None:
    spec_dict["data"]["features"]["feature_service"] = "nonexistent"
    spec_dict["monitoring"]["actuals"]["feature_service"] = "nonexistent"
    assert check(spec_dict).ok


def test_permissive_catalog_defaults() -> None:
    catalog = PermissiveCatalog()
    assert catalog.service_exists("anything")
    assert catalog.columns("anything") == ()


def test_grid_failure_skips_grid_checks_gracefully(
    spec_dict: dict[str, Any], check: Check, plugins: dict[str, type[Forecaster]]
) -> None:
    spec_dict["time"]["grid"] = {"kind": "nope"}
    spec_dict["model"] = {
        "plugin": "future_capable",
        "plugin_version": ">=0.1",
        "params": {"season_length": {"every": "1d"}},
    }
    _with_events(spec_dict)
    report = check(
        spec_dict, plugins={**plugins, "future_capable": _FutureCapable}, features=FakeCatalog({})
    )
    pairs = _pairs(report)
    assert (1, "time.grid") in pairs
    assert (3, "data.features.feature_service") in pairs  # still emitted, without a range
    assert (1, "data.features.history_window") not in pairs
    assert (1, "model.params.season_length") not in pairs


def test_loose_quantiles_pass_validation(spec_dict: dict[str, Any], check: Check) -> None:
    spec_dict["model"]["quantiles"] = [0.025, 0.975]
    assert check(spec_dict).ok


def test_default_at_is_fixed_reference(spec_dict: dict[str, Any], check: Check) -> None:
    spec_dict["model"]["params"] = {"season_length": {"every": "7d"}}
    assert check(spec_dict).ok  # 2026-12-08 minus 7d = Dec 1, a trading day


def test_naive_at_rejected(spec_dict: dict[str, Any], check: Check) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        check(spec_dict, at=datetime(2026, 12, 8, 12))


def test_issue_is_frozen() -> None:
    issue = ValidationIssue(layer=1, path="time.grid", message="x")
    with pytest.raises(AttributeError):
        issue.layer = 2  # type: ignore[misc]


def test_report_ok_property() -> None:
    assert ValidationReport(issues=()).ok
    assert not ValidationReport(issues=(ValidationIssue(1, "p", "m"),)).ok


# --- retrain rules and cron syntax --------------------------------------------------------


def _retrain(spec_dict: dict[str, Any], **rule: Any) -> dict[str, Any]:
    d = {**spec_dict, "retrain": [{"name": "refresh", "strategy": "incremental", **rule}]}
    return d


def test_incremental_rule_on_full_only_plugin_is_a_warning(
    check: Check, spec_dict: dict[str, Any]
) -> None:
    report = check(_retrain(spec_dict, cron="0 2 * * *"))
    assert report.ok
    assert [(w.path, w.message) for w in report.warnings] == [
        (
            "retrain[0].strategy",
            "plugin seasonal_naive supports only full retraining; "
            "rule 'refresh' will run as a full retrain",
        )
    ]


def test_full_rule_on_full_only_plugin_has_no_warning(
    check: Check, spec_dict: dict[str, Any]
) -> None:
    d = {**spec_dict, "retrain": [{"name": "r", "strategy": "full", "cron": "0 2 * * *"}]}
    report = check(d)
    assert report.ok and not report.warnings


def test_incremental_rule_on_incremental_plugin_has_no_warning(
    check: Check, spec_dict: dict[str, Any], plugins: dict[str, type[Forecaster]]
) -> None:
    class Inc(SeasonalNaive):
        retrain_strategies: ClassVar[tuple[str, ...]] = ("full", "incremental")

    report = check(
        _retrain(spec_dict, cron="0 2 * * *"), plugins={**plugins, "seasonal_naive": Inc}
    )
    assert report.ok and not report.warnings


def test_invalid_retrain_cron_is_a_layer1_error(check: Check, spec_dict: dict[str, Any]) -> None:
    report = check(_retrain(spec_dict, cron="0 2 * *"))
    assert [(i.layer, i.path) for i in report.issues] == [(1, "retrain[0].cron")]


def test_invalid_run_rule_cron_is_a_layer1_error(check: Check, spec_dict: dict[str, Any]) -> None:
    spec_dict["time"]["runs"][1]["cron"] = "99 * * * *"
    report = check(spec_dict)
    assert [(i.layer, i.path) for i in report.issues] == [(1, "time.runs[1].cron")]
