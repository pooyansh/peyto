"""Tests for the recursive roll-through base."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import ClassVar, Self

import numpy as np
import pyarrow as pa
import pytest
from pydantic import BaseModel

from peyto.contracts import (
    ArtifactManifest,
    Capabilities,
    ForecastInputs,
    InsufficientHistoryError,
)
from peyto.plugins._series import Floats
from peyto.plugins.recursive import RecursiveForecaster
from peyto.testing import history_table

_QS = (0.1, 0.5, 0.9)
_CAPS = Capabilities(
    requires_fit=False,
    global_model=False,
    past_covariates=False,
    future_covariates=False,
    static_covariates=False,
    output="quantile",
    strategy="recursive",
    max_lag=2,
)


class _Params(BaseModel):
    pass


class _Drift(RecursiveForecaster):
    """Next value = last value + 1 (+ future ``x`` when declared)."""

    name: ClassVar[str] = "drift"
    version: ClassVar[str] = "0"
    capabilities: ClassVar[Capabilities] = _CAPS
    params_schema: ClassVar[type[BaseModel]] = _Params
    seen_steps: ClassVar[list[int]] = []

    def _fit_one_step(self, series: Sequence[Floats], seed: int | None) -> None:
        return None

    def _predict_step(
        self, windows: Floats, future: Mapping[str, Floats] | None, step: int
    ) -> Floats:
        self.seen_steps.append(step)
        out = windows[:, -1] + 1.0
        return out + future["x"] if future is not None else out

    def _one_step_residuals(self, series: Sequence[Floats]) -> list[Floats]:
        return [s[1:] - s[:-1] - 1.0 for s in series]

    def _future_columns(self) -> tuple[str, ...]:
        return ("x",)

    def save(self, directory: str) -> ArtifactManifest:
        raise NotImplementedError

    @classmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self:
        raise NotImplementedError


class _DriftX(_Drift):
    capabilities: ClassVar[Capabilities] = dataclasses.replace(_CAPS, future_covariates=True)


def _inputs(
    values: dict[str, list[float]],
    *,
    horizon: int = 3,
    gap: int = 0,
    future: pa.Table | None = None,
) -> ForecastInputs:
    start = datetime(2026, 12, 1, tzinfo=UTC)
    ids, ds, ys = [], [], []
    for sid, vals in values.items():
        ids += [sid] * len(vals)
        ds += [start + timedelta(days=i) for i in range(len(vals))]
        ys += vals
    n = max(len(v) for v in values.values())
    first = n + gap
    return ForecastInputs(
        history=history_table(ids, ds, ys),
        origin=start + timedelta(days=n - 1),
        targets=tuple(start + timedelta(days=first + i) for i in range(horizon)),
        steps_ahead=tuple(range(gap + 1, gap + horizon + 1)),
        future=future,
    )


def test_roll_through_gap_emits_only_requested_steps() -> None:
    inputs = _inputs({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]}, horizon=2, gap=2)
    out = _Drift().predict(inputs, quantiles=_QS).table.to_pydict()
    assert out["series_id"] == ["a", "a", "b", "b"]
    assert out["h"] == [3, 4, 3, 4]
    assert out["mean"] == [6.0, 7.0, 33.0, 34.0]
    assert out["ds"] == list(inputs.targets) * 2


def test_unsorted_history_is_sorted() -> None:
    inputs = _inputs({"a": [1.0, 2.0, 3.0]}, horizon=1)
    shuffled = inputs.history.take([2, 0, 1])
    inputs = dataclasses.replace(inputs, history=shuffled)
    assert _Drift().predict(inputs).table["mean"].to_pylist() == [4.0]


def test_steps_are_rolled_one_at_a_time_up_to_last_step() -> None:
    _Drift.seen_steps.clear()
    _Drift().predict(_inputs({"a": [1.0, 2.0, 3.0]}, horizon=2, gap=1))
    assert _Drift.seen_steps == [1, 2, 3]


def test_quantiles_spread_grows_with_sqrt_step() -> None:
    values = [0.0, 1.0, 3.0, 4.0, 6.0, 7.0]  # drift residuals alternate 0, +1 / 0, ...
    out = _Drift().predict(_inputs({"a": values}, horizon=4), quantiles=_QS).table.to_pydict()
    resid = np.diff(values) - 1.0
    lo, hi = np.quantile(resid, [0.1, 0.9])
    for h, mean, q10, q90 in zip(out["h"], out["mean"], out["q10"], out["q90"], strict=True):
        assert q10 == pytest.approx(mean + lo * np.sqrt(h))
        assert q90 == pytest.approx(mean + hi * np.sqrt(h))


def test_short_history_raises() -> None:
    with pytest.raises(InsufficientHistoryError, match="'a'"):
        _Drift().predict(_inputs({"a": [1.0]}))


def test_non_recursive_strategy_rejected_at_class_definition() -> None:
    with pytest.raises(TypeError, match="recursive"):

        class _Bad(_Drift):
            capabilities: ClassVar[Capabilities] = dataclasses.replace(_CAPS, strategy="direct")


def test_missing_max_lag_rejected_at_class_definition() -> None:
    with pytest.raises(TypeError, match="max_lag"):

        class _Bad(_Drift):
            capabilities: ClassVar[Capabilities] = dataclasses.replace(_CAPS, max_lag=None)


def _future(steps: int, *, skip: int | None = None) -> pa.Table:
    rows = [(sid, h) for sid in ("a", "b") for h in range(1, steps + 1) if h != skip]
    return pa.table(
        {
            "series_id": [r[0] for r in rows],
            "h": pa.array([r[1] for r in rows], pa.int32()),
            "x": [100.0 * h for _, h in rows],
        }
    )


def test_future_row_h_is_read_at_step_h_including_gap_steps() -> None:
    inputs = _inputs({"a": [0.0, 0.0], "b": [5.0, 5.0]}, horizon=2, gap=1, future=_future(3))
    out = _DriftX().predict(inputs).table.to_pydict()
    # y1 = 0 + 1 + 100, y2 = y1 + 1 + 200, y3 = y2 + 1 + 300
    assert out["mean"][:2] == [302.0, 603.0]
    assert out["mean"][2:] == [307.0, 608.0]


def test_future_coverage_enforced_when_declared() -> None:
    inputs = _inputs(
        {"a": [0.0, 0.0], "b": [5.0, 5.0]}, horizon=2, gap=1, future=_future(3, skip=2)
    )
    with pytest.raises(ValueError, match=r"\('a', 2\)"):
        _DriftX().predict(inputs)


def test_future_ignored_when_not_declared() -> None:
    inputs = _inputs({"a": [1.0, 2.0]}, horizon=1)
    assert _Drift().predict(inputs).table["mean"].to_pylist() == [3.0]


class _Leveled(_Drift):
    def _levels(self, series: Sequence[Floats]) -> Floats:
        return np.array([s[-1] for s in series])

    def _predict_step(
        self, windows: Floats, future: Mapping[str, Floats] | None, step: int
    ) -> Floats:
        assert (windows[:, -1] == 0.0).all() or step > 1  # normalised: last value is 0
        return windows[:, -1] + 1.0


def test_levels_are_removed_then_restored() -> None:
    out = _Leveled().predict(_inputs({"a": [7.0, 9.0, 12.0]}, horizon=2))
    assert out.table["mean"].to_pylist() == [13.0, 14.0]


def test_future_series_not_in_history_is_ignored() -> None:
    extra = pa.table(
        {
            "series_id": ["ghost"] * 3,
            "h": pa.array([1, 2, 3], pa.int32()),
            "x": [9.0, 9.0, 9.0],
        }
    )
    future = pa.concat_tables([_future(3), extra])
    inputs = _inputs({"a": [0.0, 0.0], "b": [5.0, 5.0]}, horizon=2, gap=1, future=future)
    out = _DriftX().predict(inputs).table.to_pydict()
    assert out["series_id"] == ["a", "a", "b", "b"]
    assert out["mean"] == [302.0, 603.0, 307.0, 608.0]


class _DriftLag(_Drift):
    """Residuals only where a full lag window exists (empty for series of ``lag`` rows)."""

    def _one_step_residuals(self, series: Sequence[Floats]) -> list[Floats]:
        return [s[2:] - s[1:-1] - 1.0 for s in series]


def test_series_with_too_few_residuals_uses_pooled_spread() -> None:
    long = [0.0, 1.0, 3.0, 4.0, 6.0, 7.0, 9.0, 10.0]
    inputs = _inputs({"a": [0.0, 1.0], "b": long}, horizon=2)
    out = _DriftLag().predict(inputs, quantiles=_QS).table.to_pydict()
    resid = np.diff(long)[1:] - 1.0
    lo, hi = np.quantile(resid, [0.1, 0.9])
    assert lo < hi
    for sid, h, mean, q10, q90 in zip(
        out["series_id"], out["h"], out["mean"], out["q10"], out["q90"], strict=True
    ):
        assert q10 == pytest.approx(mean + lo * np.sqrt(h)), sid
        assert q90 == pytest.approx(mean + hi * np.sqrt(h)), sid


def test_series_with_min_residuals_keeps_own_spread() -> None:
    own = [0.0, 1.0, 3.0, 4.0]  # lag 2 + 2 residual rows -> own spread, not pooled
    other = [0.0, 5.0, 5.0, 10.0, 10.0, 15.0]
    out = _DriftLag().predict(_inputs({"a": own, "b": other}, horizon=1), quantiles=_QS)
    rows = out.table.to_pydict()
    resid = np.diff(own)[1:] - 1.0
    lo, hi = np.quantile(resid, [0.1, 0.9])
    assert rows["q10"][0] == pytest.approx(rows["mean"][0] + lo)
    assert rows["q90"][0] == pytest.approx(rows["mean"][0] + hi)


def test_no_residuals_anywhere_raises_insufficient_history() -> None:
    with pytest.raises(InsufficientHistoryError, match="residual"):
        _DriftLag().predict(_inputs({"a": [0.0, 1.0], "b": [3.0, 4.0]}), quantiles=_QS)
