"""``mlf_gbm``: a global gradient-boosted forecaster built on mlforecast.

One model is fitted over all series. Features are lags and rolling means of the target, taken
over the series' own row order (the position of a period in the history), so the plugin works
on any grid, including calendar grids with unlisted days. Multi-step forecasts are recursive:
mlforecast rolls steps ``1..gap+H`` and the rows of ``steps_ahead`` are returned, so a forecast
with a gap equals the tail of the same forecast without one.

Quantiles: one booster per trained quantile level (LightGBM ``objective="quantile"``, CatBoost
``Quantile:alpha=q``) plus a mean model. Every booster is rolled recursively on its own
predictions. At predict time the trained levels are sorted per row (no quantile crossing) and a
requested level between trained ones is interpolated linearly; one outside them takes the
nearest trained level.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol, Self

import numpy as np
import pandas as pd
import pyarrow as pa
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean
from pydantic import BaseModel, ConfigDict, Field, field_validator

from peyto.contracts import (
    ArtifactManifest,
    Capabilities,
    ForecastInputs,
    ForecastOutput,
    InsufficientHistoryError,
    quantile_column,
)
from peyto.plugins._series import Floats, assemble_forecast, split_series, to_us

__all__ = ["MlfGbm", "MlfGbmParams"]

_PARAMS_FILE = "params.json"
_MEAN = "mean"
_MAX_LAG = 64
_ID, _TIME, _TARGET = "unique_id", "ds", "y"
_FILE_SUFFIX = {"lightgbm": "txt", "catboost": "cbm"}
_PERCENT = 100


class _Predictor(Protocol):
    def predict(self, data: Any) -> Any: ...


class _Constant:
    """Stands in for a booster when the whole training target is one value."""

    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, data: Any) -> Floats:
        return np.full(len(data), self.value)


class MlfGbmParams(BaseModel):
    """Parameters of ``mlf_gbm``.

    Attributes:
        engine: Gradient boosting library, ``lightgbm`` or ``catboost``.
        lags: Target lags, in rows of a series (1..64).
        rolling_windows: Window sizes (2..64) of rolling means over the lagged target.
        num_boost_round: Trees per model.
        learning_rate: Boosting learning rate.
        quantiles: Quantile levels with their own model, whole percents in (0, 1).
        seed: Random seed, overridden by the ``seed`` of ``fit`` when that is given.
        num_threads: Threads of the booster; fixed so that runs are repeatable.
        clip_min: Lower bound of every forecast (``0`` for unit sales), or ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    engine: Literal["lightgbm", "catboost"] = "lightgbm"
    lags: list[int] = Field(default_factory=lambda: [1, 7, 14, 28], min_length=1)
    rolling_windows: list[int] = Field(default_factory=lambda: [7, 28])
    num_boost_round: int = Field(default=200, ge=1, le=5000)
    learning_rate: float = Field(default=0.05, gt=0, le=1)
    quantiles: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9], min_length=1)
    seed: int = 0
    num_threads: int = Field(default=4, ge=1, le=64)
    clip_min: float | None = None

    @field_validator("lags")
    @classmethod
    def _check_lags(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value) or not all(1 <= v <= _MAX_LAG for v in value):
            raise ValueError(f"lags must be unique integers in 1..{_MAX_LAG}")
        return sorted(value)

    @field_validator("rolling_windows")
    @classmethod
    def _check_windows(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value) or not all(2 <= v <= _MAX_LAG for v in value):
            raise ValueError(f"rolling_windows must be unique integers in 2..{_MAX_LAG}")
        return sorted(value)

    @field_validator("quantiles")
    @classmethod
    def _check_quantiles(cls, value: list[float]) -> list[float]:
        for q in value:
            quantile_column(q)  # raises ValueError unless a whole percent in (0, 1)
        if len({round(q * _PERCENT) for q in value}) != len(value):
            raise ValueError("quantiles must be unique")
        return sorted(value)


def _model_name(q: float | None) -> str:
    return _MEAN if q is None else quantile_column(q)


class MlfGbm:
    """Global LightGBM or CatBoost forecaster with recursive multi-step prediction."""

    name: ClassVar[str] = "mlf_gbm"
    version: ClassVar[str] = "0.1.0"
    capabilities: ClassVar[Capabilities] = Capabilities(
        requires_fit=True,
        global_model=True,
        past_covariates=False,
        future_covariates=False,
        static_covariates=False,
        output="quantile",
        strategy="recursive",
        max_lag=_MAX_LAG,
        deterministic=True,
    )
    params_schema: ClassVar[type[BaseModel]] = MlfGbmParams

    def __init__(self, params: MlfGbmParams | None = None) -> None:
        self.params = params if params is not None else MlfGbmParams()
        self._models: dict[str, _Predictor] | None = None

    # -- contract ------------------------------------------------------------------------

    def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
        """Fit the mean model and one model per quantile level on all series at once.

        Series with no more rows than the longest lag window are left out of training.

        Raises:
            InsufficientHistoryError: If no series is longer than the longest lag window.
        """
        needed = self._needed()
        ids, bounds, _, y = split_series(inputs.history)
        usable = [(i, lo, hi) for i, (lo, hi) in zip(ids, bounds, strict=True) if hi - lo > needed]
        if not usable:
            raise InsufficientHistoryError(
                f"no series has more than {needed} rows (the longest lag window)"
            )
        frame = _frame([i for i, _, _ in usable], [y[lo:hi] for _, lo, hi in usable])
        if np.ptp(frame[_TARGET].to_numpy()) == 0:
            # Boosters refuse constant data (CatBoost) or learn nothing; the forecast is the value.
            value = float(frame[_TARGET].iloc[0])
            self._models = {_model_name(q): _Constant(value) for q in self._levels()}
            return self
        used_seed = self.params.seed if seed is None else seed
        regressors: dict[str, Any] = {
            _model_name(q): _make_regressor(self.params, q, used_seed) for q in self._levels()
        }
        forecaster = self._mlforecast(regressors)
        forecaster.fit(frame, id_col=_ID, time_col=_TIME, target_col=_TARGET, static_features=[])
        self._models = {
            name: _booster(self.params.engine, reg) for name, reg in forecaster.models_.items()
        }
        return self

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        """Roll steps ``1..max(steps_ahead)`` and return the rows of ``steps_ahead``.

        Raises:
            RuntimeError: If the model is not fitted.
            InsufficientHistoryError: If a series has fewer rows than the longest lag window.
        """
        models = self._fitted()
        qs = tuple(quantiles)
        needed = self._needed()
        ids, bounds, _, y = split_series(inputs.history)
        for sid, (lo, hi) in zip(ids, bounds, strict=True):
            if hi - lo < needed:
                raise InsufficientHistoryError(
                    f"series {sid!r} has {hi - lo} rows, the longest lag window is {needed}"
                )
        n_steps = inputs.future_steps_required
        tails = [y[hi - needed : hi] for _, hi in bounds]
        raw = self._roll(models, ids, tails, n_steps)
        cols = np.asarray(inputs.steps_ahead, dtype=np.int64) - 1
        mean = self._clip(raw[_MEAN][:, cols])
        levels = self._levels_array()
        stacked = np.stack([raw[_model_name(q)][:, cols] for q in levels], axis=-1)
        stacked = self._clip(np.sort(stacked, axis=-1))  # sorted per row: no crossing
        picked = np.stack([_at_level(stacked, levels, q) for q in qs], axis=-1)
        zeros = np.zeros((len(ids), len(qs)))
        table = assemble_forecast(
            inputs, ids, mean, np.ones_like(mean), zeros, qs, to_us(inputs.targets)
        )
        for j, q in enumerate(qs):
            index = table.schema.get_field_index(quantile_column(q))
            table = table.set_column(index, quantile_column(q), pa.array(picked[:, :, j].ravel()))
        return ForecastOutput(table, qs)

    def save(self, directory: str) -> ArtifactManifest:
        """Write ``params.json`` and one booster file per model into ``directory``."""
        models = self._fitted()
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        dumped = self.params.model_dump(mode="json")
        (path / _PARAMS_FILE).write_text(json.dumps(dumped), encoding="utf-8")
        files = {"params": _PARAMS_FILE}
        for name, model in models.items():
            suffix = "json" if isinstance(model, _Constant) else _FILE_SUFFIX[self.params.engine]
            file_name = f"{name}.{suffix}"
            _save_booster(self.params.engine, model, path / file_name)
            files[f"model_{name}"] = file_name
        return ArtifactManifest(
            files=files, plugin=self.name, plugin_version=self.version, params=dumped
        )

    @classmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self:
        """Restore a model saved by :meth:`save`."""
        raw = json.loads(manifest.file_path(directory, "params").read_text("utf-8"))
        instance = cls(MlfGbmParams.model_validate(raw))
        instance._models = {
            _model_name(q): _load_booster(
                instance.params.engine,
                manifest.file_path(directory, f"model_{_model_name(q)}"),
            )
            for q in instance._levels()
        }
        return instance

    # -- internals -----------------------------------------------------------------------

    def _levels(self) -> list[float | None]:
        """Models to train: the mean (``None``) then each quantile level."""
        return [None, *self.params.quantiles]

    def _levels_array(self) -> Floats:
        return np.asarray(self.params.quantiles, dtype=np.float64)

    def _needed(self) -> int:
        """History rows every feature needs: the longest lag or rolling window."""
        return max(self.params.lags + self.params.rolling_windows)

    def _fitted(self) -> dict[str, _Predictor]:
        if self._models is None:
            raise RuntimeError("model is not fitted")
        return self._models

    def _clip(self, values: Floats) -> Floats:
        lower = self.params.clip_min
        return values if lower is None else np.maximum(values, lower)

    def _mlforecast(self, models: Mapping[str, Any]) -> MLForecast:
        windows = self.params.rolling_windows
        return MLForecast(
            models=dict(models),
            freq=1,
            lags=self.params.lags,
            lag_transforms={1: [RollingMean(window_size=w) for w in windows]} if windows else None,
            num_threads=1,
        )

    def _roll(
        self, models: dict[str, _Predictor], ids: list[str], tails: list[Floats], n_steps: int
    ) -> dict[str, Floats]:
        """Predictions ``(n_series, n_steps)`` of every model, each on its own recursion."""
        forecaster = self._mlforecast(models)
        forecaster.preprocess(
            _frame(ids, tails),
            id_col=_ID,
            time_col=_TIME,
            target_col=_TARGET,
            static_features=[],
            dropna=False,
        )
        forecaster.models_ = dict[str, Any](models)
        out = forecaster.predict(n_steps).sort_values([_ID, _TIME], kind="stable")
        order = {sid: i for i, sid in enumerate(sorted(ids))}
        position = [order[sid] for sid in ids]
        return {
            name: out[name].to_numpy(dtype=np.float64).reshape(len(ids), n_steps)[position]
            for name in models
        }


def _frame(ids: list[str], series: Sequence[Floats]) -> pd.DataFrame:
    """Long frame with an integer time index per series (the row position)."""
    lengths = [len(s) for s in series]
    return pd.DataFrame(
        {
            _ID: np.repeat(np.asarray(ids, dtype=object), lengths),
            _TIME: np.concatenate([np.arange(n, dtype=np.int64) for n in lengths]),
            _TARGET: np.concatenate(series) if series else np.empty(0),
        }
    )


def _at_level(stacked: Floats, levels: Floats, q: float) -> Floats:
    """Values at level ``q`` from ``(n_series, n_steps, n_levels)``, interpolating linearly."""
    if q <= levels[0]:
        return np.asarray(stacked[..., 0])
    if q >= levels[-1]:
        return np.asarray(stacked[..., -1])
    hi = int(np.searchsorted(levels, q, side="left"))
    if np.isclose(levels[hi], q):
        return np.asarray(stacked[..., hi])
    weight = (q - levels[hi - 1]) / (levels[hi] - levels[hi - 1])
    return np.asarray(stacked[..., hi - 1] * (1 - weight) + stacked[..., hi] * weight)


# -- engines ---------------------------------------------------------------------------------


def _make_regressor(params: MlfGbmParams, q: float | None, seed: int) -> Any:
    if params.engine == "lightgbm":
        from lightgbm import LGBMRegressor

        objective: dict[str, Any] = {"objective": "regression"}
        if q is not None:
            objective = {"objective": "quantile", "alpha": q}
        return LGBMRegressor(
            n_estimators=params.num_boost_round,
            learning_rate=params.learning_rate,
            random_state=seed,
            n_jobs=params.num_threads,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
            **objective,
        )
    from catboost import CatBoostRegressor

    loss = "RMSE" if q is None else f"Quantile:alpha={q}"
    return CatBoostRegressor(
        iterations=params.num_boost_round,
        learning_rate=params.learning_rate,
        loss_function=loss,
        random_seed=seed,
        thread_count=params.num_threads,
        verbose=0,
        allow_writing_files=False,
    )


def _booster(engine: str, regressor: Any) -> _Predictor:
    """The object whose ``predict`` is used and saved: a LightGBM booster or the regressor."""
    predictor: _Predictor = regressor.booster_ if engine == "lightgbm" else regressor
    return predictor


def _save_booster(engine: str, model: Any, path: Path) -> None:
    if isinstance(model, _Constant):
        path.write_text(json.dumps({"value": model.value}), encoding="utf-8")
    elif engine == "lightgbm":
        model.save_model(str(path))
    else:
        model.save_model(str(path), format="cbm")


def _load_booster(engine: str, path: Path) -> _Predictor:
    if path.suffix == ".json":
        return _Constant(float(json.loads(path.read_text("utf-8"))["value"]))
    if engine == "lightgbm":
        from lightgbm import Booster

        booster: _Predictor = Booster(model_file=str(path))
        return booster
    from catboost import CatBoostRegressor

    regressor: _Predictor = CatBoostRegressor().load_model(str(path), format="cbm")
    return regressor
