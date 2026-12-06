"""Tests for the reference recursive AR model."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from peyto.contracts import ForecastInputs, InsufficientHistoryError
from peyto.plugins.ar_recursive import ARRecursive, ARRecursiveParams
from peyto.testing import history_table, make_inputs

_QS = (0.1, 0.5, 0.9)
_PHI = 0.8
_MU = 5.0


def _inputs(values: list[float], horizon: int, gap: int = 0, sid: str = "a") -> ForecastInputs:
    n = len(values)
    start = datetime(2026, 12, 1, tzinfo=UTC)
    return ForecastInputs(
        history=history_table([sid] * n, [start + timedelta(days=i) for i in range(n)], values),
        origin=start + timedelta(days=n - 1),
        targets=tuple(start + timedelta(days=n + gap + i) for i in range(horizon)),
        steps_ahead=tuple(range(gap + 1, gap + horizon + 1)),
    )


def _ar1(n: int = 40, y0: float = 12.0) -> list[float]:
    values = [y0]
    for _ in range(n - 1):
        values.append(_MU + _PHI * (values[-1] - _MU))
    return values


def _model(lags: int = 1) -> ARRecursive:
    return ARRecursive(ARRecursiveParams(lags=lags))


def test_gap_forecast_equals_tail_of_no_gap_forecast() -> None:
    inputs0 = make_inputs(n_series=3, n_periods=60, horizon=5, gap=0)
    inputs2 = make_inputs(n_series=3, n_periods=60, horizon=3, gap=2)
    model = ARRecursive().fit(inputs0)
    full = model.predict(inputs0, quantiles=_QS).table.to_pydict()
    gapped = model.predict(inputs2, quantiles=_QS).table.to_pydict()
    keep = [i for i, h in enumerate(full["h"]) if h >= 3]
    for col in ("series_id", "h", "mean", "q10", "q50", "q90"):
        assert gapped[col] == [full[col][i] for i in keep]


def test_recursion_feeds_back_its_own_prediction() -> None:
    model = _model().fit(_inputs(_noisy_ar1(100), horizon=1))
    spiked = [*_noisy_ar1(30), 100.0]
    out = model.predict(_inputs(spiked, horizon=3), quantiles=_QS).table["mean"].to_numpy()
    coef, intercept = model.coefficients[0], model.intercept
    window = 16  # level window: mean of the 16 values before each point
    values = list(spiked)
    for _ in range(3):
        level = float(np.mean(values[-window:]))
        values.append(level + intercept + coef * (values[-1] - level))
    np.testing.assert_allclose(out, values[-3:], rtol=1e-12)
    assert out[0] != pytest.approx(out[1])


def test_save_load_round_trip(tmp_path: Path) -> None:
    inputs = make_inputs(n_series=3, n_periods=60, horizon=4, gap=1)
    model = ARRecursive(ARRecursiveParams(lags=3)).fit(inputs)
    manifest = model.save(str(tmp_path))
    restored = ARRecursive.load(str(tmp_path), manifest)
    assert restored.params.lags == 3
    assert restored.predict(inputs, quantiles=_QS).table.equals(
        model.predict(inputs, quantiles=_QS).table
    )


def test_insufficient_history_raises_on_fit_and_predict() -> None:
    with pytest.raises(InsufficientHistoryError):
        _model(lags=5).fit(_inputs([1.0, 2.0, 3.0], horizon=1))
    fitted = _model(lags=5).fit(_inputs(_ar1(20), horizon=1))
    with pytest.raises(InsufficientHistoryError, match="'a'"):
        fitted.predict(_inputs([1.0, 2.0, 3.0], horizon=1))


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        _model().predict(_inputs(_ar1(), horizon=1))


@pytest.mark.parametrize("lags", [0, 65])
def test_lags_out_of_range_rejected(lags: int) -> None:
    with pytest.raises(ValidationError):
        ARRecursiveParams(lags=lags)


def test_unknown_param_rejected() -> None:
    with pytest.raises(ValidationError):
        ARRecursiveParams.model_validate({"lags": 2, "bogus": 1})


def test_declared_capabilities() -> None:
    caps = ARRecursive.capabilities
    assert caps.strategy == "recursive"
    assert caps.requires_fit and caps.deterministic and caps.global_model
    assert not (caps.past_covariates or caps.future_covariates or caps.static_covariates)
    assert (ARRecursive.name, ARRecursive.version) == ("ar_recursive", "0.1.0")


def _noisy_ar1(n: int, seed: int = 3) -> list[float]:
    rng = np.random.default_rng(seed)
    values = [_MU]
    for _ in range(n - 1):
        values.append(_MU + _PHI * (values[-1] - _MU) + rng.normal(0.0, 0.5))
    return values


def test_forecast_does_not_depend_on_history_window_length() -> None:
    values = _noisy_ar1(200)
    full = _inputs(values, horizon=5, gap=1)
    model = _model(lags=3).fit(full)
    tail = ForecastInputs(
        history=full.history.slice(full.history.num_rows - 64),
        origin=full.origin,
        targets=full.targets,
        steps_ahead=full.steps_ahead,
    )
    long_out = model.predict(full, quantiles=_QS).table
    short_out = model.predict(tail, quantiles=_QS).table
    np.testing.assert_allclose(
        short_out["mean"].to_numpy(), long_out["mean"].to_numpy(), rtol=1e-12
    )


def test_noisy_ar1_coefficient_is_close_to_phi() -> None:
    model = _model().fit(_inputs(_noisy_ar1(2000), horizon=1))
    assert model.coefficients[0] == pytest.approx(_PHI, abs=0.1)


def test_explosive_training_series_gives_finite_long_rollout() -> None:
    explosive = [1.5**t for t in range(30)]
    inputs = _inputs(explosive, horizon=500)
    model = _model(lags=2).fit(inputs)
    assert model.stationarity_adjusted
    companion = np.zeros((2, 2))
    companion[0] = model.coefficients
    companion[1, 0] = 1.0
    assert np.abs(np.linalg.eigvals(companion)).max() <= 0.999 + 1e-12
    mean = model.predict(inputs, quantiles=_QS).table["mean"].to_numpy()
    assert np.isfinite(mean).all()


def test_stable_fit_is_not_adjusted_and_flag_is_saved(tmp_path: Path) -> None:
    model = _model().fit(_inputs(_noisy_ar1(300), horizon=1))
    assert not model.stationarity_adjusted
    manifest = model.save(str(tmp_path))
    assert manifest.extra["stationarity_adjusted"] is False


def test_adjusted_flag_survives_save_load(tmp_path: Path) -> None:
    model = _model(lags=2).fit(_inputs([1.5**t for t in range(30)], horizon=1))
    restored = ARRecursive.load(str(tmp_path), model.save(str(tmp_path)))
    assert restored.stationarity_adjusted


def test_load_rejects_coefficient_length_mismatch(tmp_path: Path) -> None:
    model = _model(lags=3).fit(_inputs(_noisy_ar1(100), horizon=1))
    manifest = model.save(str(tmp_path))
    (tmp_path / "params.json").write_text('{"lags": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="coef"):
        ARRecursive.load(str(tmp_path), manifest)
