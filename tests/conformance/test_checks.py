"""Each broken plugin must fail exactly its own conformance check."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import ClassVar

import pyarrow as pa
import pyarrow.compute as pc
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
from peyto.contracts import Capabilities, Forecaster, ForecastInputs, ForecastOutput
from peyto.plugins._series import Floats
from peyto.plugins.ar_recursive import ARRecursive
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.testing import make_inputs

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


class _JitteredNaive(SeasonalNaive):
    """Non-deterministic: a tiny fresh shift on every value column per predict call."""

    capabilities: ClassVar[Capabilities] = dataclasses.replace(
        SeasonalNaive.capabilities, deterministic=False
    )
    _calls = 0

    def predict(
        self, inputs: ForecastInputs, *, quantiles: tuple[float, ...] = (0.5,)
    ) -> ForecastOutput:  # type: ignore[override]
        out = super().predict(inputs, quantiles=quantiles)
        type(self)._calls += 1
        # 1e-12 * calls stays well within rtol=1e-9 tolerance even after many calls,
        # but is large enough to fail bitwise equality.
        shift = pa.scalar(1e-12 * type(self)._calls)
        table = out.table
        for name in ("mean", *[c for c in table.column_names if c.startswith("q")]):
            idx = table.schema.get_field_index(name)
            table = table.set_column(idx, name, pc.add(table[name], shift))
        return ForecastOutput(table, out.quantiles)


def test_gap_consistency_uses_tolerance_for_non_deterministic_plugin() -> None:
    report = run_conformance(_JitteredNaive)
    assert report.failed == {}, report.failed
    assert "gap_consistency" in report.passed


class _ARWithX(ARRecursive):
    capabilities: ClassVar[Capabilities] = dataclasses.replace(
        ARRecursive.capabilities, future_covariates=True
    )
    future_columns: ClassVar[tuple[str, ...]] = ("x",)

    def _predict_step(
        self, windows: Floats, future: Mapping[str, Floats] | None, step: int
    ) -> Floats:
        assert future is not None
        return super()._predict_step(windows, None, step) + 0.5 * future["x"]


def test_future_covariate_plugin_passes_whole_gate() -> None:
    report = run_conformance(_ARWithX)
    assert report.failed == {}, report.failed
    assert report.skipped == {}
    assert set(report.passed) == ALL_CHECKS


def test_future_covariate_is_really_used() -> None:
    inputs = make_inputs(n_periods=60, horizon=3, gap=1, future_columns=("x",))
    assert inputs.future is not None
    shifted_future = inputs.future.set_column(
        inputs.future.schema.get_field_index("x"), "x", pc.add(inputs.future["x"], 1.0)
    )
    shifted = dataclasses.replace(inputs, future=shifted_future)
    model = _ARWithX().fit(inputs)
    a = model.predict(inputs).table["mean"].to_pylist()
    b = model.predict(shifted).table["mean"].to_pylist()
    assert a != b
