"""Each broken plugin must fail exactly its own conformance check."""

from __future__ import annotations

import pytest
from broken_plugins import (
    CrossingQuantiles,
    GapIgnorant,
    LossyRoundtrip,
    NoisyButIgnoresExtra,
    NonDeterministic,
    SaveMutatesState,
    UsesUndeclaredCovariate,
    WrongRowCount,
)

from peyto.conformance import (
    CHECK_NAMES,
    ConformanceReport,
    check_output_shape,
    check_roundtrip,
    run_conformance,
)
from peyto.contracts import Forecaster
from peyto.plugins.ar_recursive import ARRecursive
from peyto.plugins.seasonal_naive import SeasonalNaive

ALL_CHECKS = set(CHECK_NAMES)
PREREQUISITE_REASON = "prerequisite failed: deterministic"


@pytest.mark.parametrize("plugin", [SeasonalNaive, ARRecursive])
def test_reference_plugins_pass_all_checks(plugin: type[Forecaster]) -> None:
    report = run_conformance(plugin)
    assert report.failed == {}
    assert report.skipped == {}
    assert set(report.passed) == ALL_CHECKS
    assert report.ok


@pytest.mark.parametrize(
    ("plugin", "expected", "skipped"),
    [
        (CrossingQuantiles, "quantiles_monotone", set()),
        (WrongRowCount, "output_shape", set()),
        (UsesUndeclaredCovariate, "undeclared_covariates_ignored", set()),
        (
            NonDeterministic,
            "deterministic",
            {"roundtrip", "undeclared_covariates_ignored", "gap_consistency"},
        ),
        (GapIgnorant, "gap_consistency", set()),
        (LossyRoundtrip, "roundtrip", set()),
    ],
)
def test_broken_plugin_fails_only_its_check(
    plugin: type[Forecaster], expected: str, skipped: set[str]
) -> None:
    report = run_conformance(plugin)
    assert set(report.failed) == {expected}, report.failed
    assert not report.ok
    assert report.failed[expected]
    assert set(report.skipped) == skipped
    assert set(report.skipped.values()) <= {PREREQUISITE_REASON}
    assert set(report.passed) == ALL_CHECKS - {expected} - skipped


def test_report_ok_property() -> None:
    assert ConformanceReport("p", ("a",), {}).ok
    assert not ConformanceReport("p", (), {"a": "x"}).ok


def test_report_skipped_defaults_to_empty() -> None:
    assert ConformanceReport("p", (), {}).skipped == {}


def test_checks_are_callable_with_only_the_plugin() -> None:
    check_output_shape(SeasonalNaive)
    check_roundtrip(SeasonalNaive)


def test_non_deterministic_plugin_ignoring_extra_column_passes_covariate_check() -> None:
    report = run_conformance(NoisyButIgnoresExtra)
    assert "undeclared_covariates_ignored" in report.passed, report.failed


def test_save_side_effect_does_not_affect_other_checks() -> None:
    report = run_conformance(SaveMutatesState)
    assert set(report.failed) <= {"roundtrip"}, report.failed
    assert "undeclared_covariates_ignored" in report.passed


def test_malformed_plugin_is_reported_not_raised() -> None:
    class NoCapabilities:
        name = "no_caps"

    report = run_conformance(NoCapabilities)  # type: ignore[arg-type]
    assert not report.ok
    assert set(report.failed) == ALL_CHECKS
    assert report.skipped == {}
    assert all(msg.startswith("unexpected ") for msg in report.failed.values())


def test_check_names_include_gap_consistency() -> None:
    assert "gap_consistency" in CHECK_NAMES
