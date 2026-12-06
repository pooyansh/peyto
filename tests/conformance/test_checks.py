"""Each broken plugin must fail exactly its own conformance check."""

from __future__ import annotations

import pytest
from broken_plugins import (
    CrossingQuantiles,
    LossyRoundtrip,
    NonDeterministic,
    UsesUndeclaredCovariate,
    WrongRowCount,
)

from peyto.conformance import ConformanceReport, run_conformance
from peyto.contracts import Forecaster
from peyto.plugins.seasonal_naive import SeasonalNaive

ALL_CHECKS = {
    "output_shape",
    "quantiles_monotone",
    "roundtrip",
    "deterministic",
    "undeclared_covariates_ignored",
    "edge_cases",
}


def test_seasonal_naive_passes_all_checks() -> None:
    report = run_conformance(SeasonalNaive)
    assert report.failed == {}
    assert set(report.passed) == ALL_CHECKS
    assert report.ok


@pytest.mark.parametrize(
    ("plugin", "expected"),
    [
        (CrossingQuantiles, "quantiles_monotone"),
        (WrongRowCount, "output_shape"),
        (UsesUndeclaredCovariate, "undeclared_covariates_ignored"),
        (NonDeterministic, "deterministic"),
        (LossyRoundtrip, "roundtrip"),
    ],
)
def test_broken_plugin_fails_only_its_check(plugin: type[Forecaster], expected: str) -> None:
    report = run_conformance(plugin)
    assert set(report.failed) == {expected}, report.failed
    assert not report.ok
    assert report.failed[expected]


def test_report_ok_property() -> None:
    assert ConformanceReport("p", ("a",), {}).ok
    assert not ConformanceReport("p", (), {"a": "x"}).ok
