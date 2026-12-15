"""Behaviour of the ``mlf_gbm`` plugin, run once per engine."""

from __future__ import annotations

import itertools
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pytest
from pydantic import ValidationError

from peyto.conformance import run_conformance
from peyto.contracts import ForecastInputs, InsufficientHistoryError
from peyto.plugins._series import split_series
from peyto.testing import default_grid, make_inputs
from peyto.timegrid import FixedGrid
from peyto_mlforecast import MlfGbm, MlfGbmParams

Engine = Literal["lightgbm", "catboost"]
ENGINES: tuple[Engine, ...] = ("lightgbm", "catboost")
QUANTILES = (0.1, 0.5, 0.9)
FAST: dict[str, Any] = {"num_boost_round": 20, "num_threads": 2}


def _params(engine: Engine, **overrides: Any) -> MlfGbmParams:
    return MlfGbmParams(engine=engine, **{**FAST, **overrides})


def _weekly_inputs(*, n_periods: int = 120, horizon: int = 14, gap: int = 0) -> ForecastInputs:
    return make_inputs(
        FixedGrid(timedelta(days=1), "UTC"),
        n_periods=n_periods,
        horizon=horizon,
        gap=gap,
        at=datetime(2026, 12, 8, 12, tzinfo=UTC),
    )


def _with_history(inputs: ForecastInputs, y: np.ndarray[Any, Any]) -> ForecastInputs:
    history = inputs.history.set_column(2, "y", pa.array(y, pa.float64()))
    return ForecastInputs(
        history=history,
        origin=inputs.origin,
        targets=inputs.targets,
        steps_ahead=inputs.steps_ahead,
        tz=inputs.tz,
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_conformance_passes_on_both_grids_with_and_without_gap(engine: Engine) -> None:
    class Plugin(MlfGbm):
        @classmethod
        def conformance_instance(cls) -> MlfGbm:
            return cls(_params(engine))

    report = run_conformance(Plugin)
    assert report.failed == {}
    assert report.skipped == {}


def test_the_plugin_is_a_global_recursive_model_that_needs_fitting() -> None:
    caps = MlfGbm.capabilities
    assert caps.global_model and caps.requires_fit and caps.strategy == "recursive"


@pytest.mark.parametrize("engine", ENGINES)
def test_forecast_has_requested_targets_and_steps(engine: Engine) -> None:
    inputs = _weekly_inputs(gap=3)
    out = MlfGbm(_params(engine)).fit(inputs).predict(inputs, quantiles=QUANTILES).table
    assert out.num_rows == 3 * inputs.horizon
    assert out["h"].to_pylist()[: inputs.horizon] == list(inputs.steps_ahead)
    assert out["ds"].to_pylist()[: inputs.horizon] == list(inputs.targets)


@pytest.mark.parametrize("engine", ENGINES)
def test_quantiles_never_cross_and_unfitted_levels_are_interpolated(engine: Engine) -> None:
    inputs = _weekly_inputs()
    model = MlfGbm(_params(engine)).fit(inputs)
    out = model.predict(inputs, quantiles=(0.1, 0.3, 0.5, 0.9, 0.99)).table
    cols = [np.asarray(out[c]) for c in ("q10", "q30", "q50", "q90", "q99")]
    assert all((hi >= lo).all() for lo, hi in itertools.pairwise(cols))
    assert np.array_equal(cols[-1], np.asarray(out["q90"]))  # above the top level: nearest


@pytest.mark.parametrize("engine", ENGINES)
def test_forecast_follows_the_weekly_pattern(engine: Engine) -> None:
    inputs = _weekly_inputs()
    out = MlfGbm(_params(engine, num_boost_round=100)).fit(inputs).predict(inputs).table
    _, bounds, _, y = split_series(inputs.history)
    _, hi = bounds[0]
    truth = y[hi - 5 : hi]  # the last cycle of the 5-periodic pattern
    pred = np.asarray(out["mean"])[:5]
    assert np.abs(pred - truth).max() < np.ptp(truth)


@pytest.mark.parametrize("engine", ENGINES)
def test_same_seed_gives_the_same_forecast(engine: Engine) -> None:
    inputs = _weekly_inputs()
    first = MlfGbm(_params(engine)).fit(inputs, seed=7).predict(inputs, quantiles=QUANTILES)
    second = MlfGbm(_params(engine)).fit(inputs, seed=7).predict(inputs, quantiles=QUANTILES)
    assert first.table.equals(second.table)


@pytest.mark.parametrize("engine", ENGINES)
def test_save_then_load_round_trips_the_forecast(engine: Engine, tmp_path: Any) -> None:
    inputs = _weekly_inputs()
    model = MlfGbm(_params(engine)).fit(inputs)
    before = model.predict(inputs, quantiles=QUANTILES).table
    manifest = model.save(str(tmp_path))
    after = MlfGbm.load(str(tmp_path), manifest).predict(inputs, quantiles=QUANTILES).table
    assert set(manifest.files) == {"params", "model_mean", "model_q10", "model_q50", "model_q90"}
    assert before.equals(after)


@pytest.mark.parametrize("engine", ENGINES)
def test_clip_min_keeps_forecasts_non_negative(engine: Engine) -> None:
    inputs = _weekly_inputs()
    rng = np.random.default_rng(1)
    counts = rng.poisson(0.3, inputs.history.num_rows).astype(float)  # mostly zeros
    inputs = _with_history(inputs, counts)
    clipped = MlfGbm(_params(engine, clip_min=0.0)).fit(inputs).predict(inputs, quantiles=QUANTILES)
    for column in ("mean", "q10", "q50", "q90"):
        assert np.asarray(clipped.table[column]).min() >= 0.0


def test_clip_min_raises_a_negative_forecast_to_the_bound() -> None:
    inputs = _weekly_inputs()
    inputs = _with_history(inputs, -50.0 - np.zeros(inputs.history.num_rows))
    model = MlfGbm(_params("lightgbm", clip_min=0.0)).fit(inputs)
    assert np.asarray(model.predict(inputs).table["mean"]).max() == 0.0


@pytest.mark.parametrize("engine", ENGINES)
def test_too_short_history_raises_insufficient_history(engine: Engine) -> None:
    short = _weekly_inputs(n_periods=10)
    with pytest.raises(InsufficientHistoryError):
        MlfGbm(_params(engine)).fit(short)


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError):
        MlfGbm().predict(_weekly_inputs())


def test_predict_on_a_shorter_history_than_the_longest_lag_raises() -> None:
    model = MlfGbm(_params("lightgbm")).fit(_weekly_inputs())
    with pytest.raises(InsufficientHistoryError):
        model.predict(_weekly_inputs(n_periods=10))


def test_calendar_grid_with_unlisted_days_is_supported() -> None:
    inputs = make_inputs(default_grid(), n_periods=80, horizon=5, gap=2)
    out = MlfGbm(_params("lightgbm")).fit(inputs).predict(inputs).table
    assert out.num_rows == 15


@pytest.mark.parametrize(
    "overrides",
    [
        {"lags": []},
        {"lags": [0]},
        {"lags": [1, 1]},
        {"lags": [65]},
        {"lags": ["1d"]},
        {"rolling_windows": [1]},
        {"quantiles": [0.5, 0.5]},
        {"quantiles": [0.123]},
        {"engine": "xgboost"},
        {"unknown": 1},
    ],
)
def test_invalid_params_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        MlfGbmParams(**overrides)


@pytest.mark.parametrize("engine", ENGINES)
def test_constant_series_forecast_that_value_and_survives_save_load(
    engine: Engine, tmp_path: Any
) -> None:
    inputs = _with_history(_weekly_inputs(), np.full(_weekly_inputs().history.num_rows, 4.0))
    model = MlfGbm(_params(engine)).fit(inputs)
    manifest = model.save(str(tmp_path))
    out = MlfGbm.load(str(tmp_path), manifest).predict(inputs, quantiles=QUANTILES).table
    assert np.allclose(np.asarray(out["q90"]), 4.0)
