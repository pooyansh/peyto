"""Tests for issue I-7: deterministic checks should tolerate last-ulp float noise."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from peyto.conformance import (
    ConformanceError,
    _Fixture,
    check_deterministic,
    check_gap_consistency,
    run_conformance,
)
from peyto.contracts import ForecastInputs, ForecastOutput, value_columns
from peyto.plugins.seasonal_naive import SeasonalNaive

_QUANTILES = (0.1, 0.5, 0.9)
_VALUE_COLUMNS = value_columns(_QUANTILES)


def _shift_float_columns(table: pa.Table, delta: np.ndarray) -> pa.Table:
    """Add ``delta`` (broadcastable to num_rows) to every value column."""
    for name in _VALUE_COLUMNS:
        idx = table.schema.get_field_index(name)
        table = table.set_column(idx, name, pc.add(table[name], pa.array(delta)))
    return table


class _UlpJitter(SeasonalNaive):
    """Deterministic plugin that adds ulp-level noise after the first predict.

    Simulates BLAS/threading last-ulp jitter. Uses a global counter so the first predict
    has no noise, but all subsequent predicts do. This ensures that when check_deterministic
    compares _fit_predict (later call) to baseline (earlier call), they differ.
    Uses 1e-15 which is tiny but survives floating-point arithmetic.
    """

    name: ClassVar[str] = "test_ulp_jitter"
    _predict_count: ClassVar[int] = 0

    def predict(
        self, inputs: ForecastInputs, *, quantiles: tuple[float, ...] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        type(self)._predict_count += 1
        if type(self)._predict_count > 1:
            # Use 1e-15: tiny but survives floating-point addition to values ~1.0
            noise = np.full(out.table.num_rows, 1e-15)
            table = _shift_float_columns(out.table, noise)
            return ForecastOutput(table, out.quantiles)
        return out


class _LargeDrift(SeasonalNaive):
    """Deterministic plugin that adds 1e-3 to outputs after the first predict."""

    name: ClassVar[str] = "test_large_drift"
    _predict_count: ClassVar[int] = 0

    def predict(
        self, inputs: ForecastInputs, *, quantiles: tuple[float, ...] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        type(self)._predict_count += 1
        if type(self)._predict_count > 1:
            drift = np.full(out.table.num_rows, 1e-3)
            table = _shift_float_columns(out.table, drift)
            return ForecastOutput(table, out.quantiles)
        return out


class _SwappedDs(SeasonalNaive):
    """Deterministic plugin that swaps target ``ds`` values after the first predict."""

    name: ClassVar[str] = "test_swapped_ds"
    _predict_count: ClassVar[int] = 0

    def predict(
        self, inputs: ForecastInputs, *, quantiles: tuple[float, ...] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        type(self)._predict_count += 1
        if type(self)._predict_count > 1:
            table = out.table
            ds_values = table["ds"].to_pylist()
            ds_values.reverse()
            table = table.set_column(
                table.schema.get_field_index("ds"),
                "ds",
                pa.array(ds_values, type=table.schema.field("ds").type),
            )
            return ForecastOutput(table, out.quantiles)
        return out


class _SwappedH(SeasonalNaive):
    """Deterministic plugin that swaps ``h`` values after the first predict."""

    name: ClassVar[str] = "test_swapped_h"
    _predict_count: ClassVar[int] = 0

    def predict(
        self, inputs: ForecastInputs, *, quantiles: tuple[float, ...] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        type(self)._predict_count += 1
        if type(self)._predict_count > 1:
            table = out.table
            h_values = table["h"].to_pylist()
            h_values.reverse()
            table = table.set_column(
                table.schema.get_field_index("h"),
                "h",
                pa.array(h_values, type=pa.int32()),
            )
            return ForecastOutput(table, out.quantiles)
        return out


def _reset_counters() -> None:
    """Reset per-class predict counters so tests are independent."""
    for cls in (_UlpJitter, _LargeDrift, _SwappedDs, _SwappedH):
        cls._predict_count = 0


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestUlpJitterPasses:
    """Plugin with ulp-level jitter passes both deterministic and gap_consistency."""

    def setup_method(self) -> None:
        _reset_counters()

    def test_check_deterministic_passes(self) -> None:
        fixture = _Fixture(_UlpJitter)
        check_deterministic(_UlpJitter, fixture)  # must not raise

    def test_check_gap_consistency_passes(self) -> None:
        fixture = _Fixture(_UlpJitter)
        check_gap_consistency(_UlpJitter, fixture)  # must not raise

    def test_full_conformance_passes(self) -> None:
        report = run_conformance(_UlpJitter)
        assert "deterministic" in report.passed, report.failed
        assert "gap_consistency" in report.passed, report.failed


class TestLargeDriftFails:
    """Plugin off by 1e-3 still fails deterministic and gap_consistency."""

    def setup_method(self) -> None:
        _reset_counters()

    def test_check_deterministic_fails(self) -> None:
        fixture = _Fixture(_LargeDrift)
        try:
            check_deterministic(_LargeDrift, fixture)
        except ConformanceError:
            return
        raise AssertionError("expected ConformanceError from check_deterministic")

    def test_check_gap_consistency_fails(self) -> None:
        fixture = _Fixture(_LargeDrift)
        try:
            check_gap_consistency(_LargeDrift, fixture)
        except ConformanceError:
            return
        raise AssertionError("expected ConformanceError from check_gap_consistency")


class TestNonFloatColumnsMustMatchExactly:
    """Even with float tolerance, non-float columns must match exactly."""

    def setup_method(self) -> None:
        _reset_counters()

    def test_swapped_ds_fails_deterministic(self) -> None:
        fixture = _Fixture(_SwappedDs)
        try:
            check_deterministic(_SwappedDs, fixture)
        except ConformanceError:
            return
        raise AssertionError("expected ConformanceError for swapped ds")

    def test_swapped_h_fails_deterministic(self) -> None:
        fixture = _Fixture(_SwappedH)
        try:
            check_deterministic(_SwappedH, fixture)
        except ConformanceError:
            return
        raise AssertionError("expected ConformanceError for swapped h")
