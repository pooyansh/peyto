"""Recursive forecasting base: one-step models rolled through gap and horizon in memory.

A recursive model is called once per forecast. It starts from the last ``max_lag`` history
values of every series and loops over steps ``1..max(steps_ahead)``: at step ``h`` it predicts
all series at once, reads row ``h`` of the future frame (when future covariates are declared)
and appends the prediction to its in-memory window. Predictions never go back to the feature
store. The gap is rolled through (steps ``1..gap`` are computed and discarded), so the history
window does not grow with the horizon and a forecast with a gap equals the tail of the same
forecast without one.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Self

import numpy as np
import pyarrow as pa
import pydantic

from peyto.contracts import (
    ArtifactManifest,
    Capabilities,
    ForecastInputs,
    ForecastOutput,
    InsufficientHistoryError,
    check_future_coverage,
)
from peyto.plugins._series import (
    Floats,
    assemble_forecast,
    residual_spread,
    split_series,
    to_us,
)

__all__ = ["RecursiveForecaster"]


class RecursiveForecaster(ABC):
    """Base class turning a one-step model into a multi-step forecaster.

    Subclasses declare ``capabilities`` with ``strategy="recursive"`` and an integer
    ``max_lag`` (checked at class definition) and implement :meth:`_fit_one_step`,
    :meth:`_predict_step`, :meth:`_one_step_residuals`, ``save`` and ``load``. Optionally
    they override :meth:`_levels` (per-series normalisation), :meth:`_lag_window` (instance
    dependent window) and :meth:`_future_columns` (future covariates read per step).

    The future frame, when used, is keyed by ``(series_id, h)`` and must cover every step
    ``1..gap+H``; see :func:`peyto.contracts.check_future_coverage`.

    Quantiles are ``mean + Q_q(one-step residuals) * sqrt(step)``: the empirical residual
    quantiles of each series scaled by ``sqrt(step)``, a simple proxy for error accumulation
    over the rolled steps.
    """

    name: ClassVar[str]
    version: ClassVar[str]
    capabilities: ClassVar[Capabilities]
    params_schema: ClassVar[type[pydantic.BaseModel]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        caps = getattr(cls, "capabilities", None)
        if caps is None:
            return  # still abstract
        if caps.strategy != "recursive":
            raise TypeError(f"{cls.__name__}: capabilities.strategy must be 'recursive'")
        if caps.max_lag is None or caps.max_lag < 1:
            raise TypeError(f"{cls.__name__}: capabilities.max_lag must be an int >= 1")

    # -- hooks ---------------------------------------------------------------------------

    @abstractmethod
    def _fit_one_step(self, series: Sequence[Floats], seed: int | None) -> None:
        """Fit the one-step model on level-removed series (one array per series)."""

    @abstractmethod
    def _predict_step(
        self, windows: Floats, future: Mapping[str, Floats] | None, step: int
    ) -> Floats:
        """Predict the next value of every series at once.

        Args:
            windows: ``(n_series, lag_window)`` level-removed values, oldest first, ending
                with the latest (observed or predicted) value. Read-only view.
            future: Covariate values at ``step`` per column, one entry per series, or ``None``
                when future covariates are not declared.
            step: 1-based step being predicted.

        Returns:
            ``(n_series,)`` level-removed predictions.
        """

    @abstractmethod
    def _one_step_residuals(self, series: Sequence[Floats]) -> list[Floats]:
        """In-sample one-step residuals per series (empty arrays where not computable)."""

    @abstractmethod
    def save(self, directory: str) -> ArtifactManifest:
        """Persist the model into ``directory``."""

    @classmethod
    @abstractmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self:
        """Restore a model saved by :meth:`save`."""

    def _levels(self, series: Sequence[Floats]) -> Floats:
        """Per-series level removed before modelling and added back to the means."""
        return np.zeros(len(series))

    def _lag_window(self) -> int:
        """History values needed per series (defaults to ``capabilities.max_lag``)."""
        assert self.capabilities.max_lag is not None
        return self.capabilities.max_lag

    def _future_columns(self) -> tuple[str, ...]:
        """Future covariate columns read per step when ``future_covariates`` is declared."""
        return ()

    # -- contract ------------------------------------------------------------------------

    def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
        """Fit the one-step model on the level-removed history."""
        _, bounds, _, y = split_series(inputs.history)
        series = [y[lo:hi] for lo, hi in bounds]
        levels = self._levels(series)
        self._fit_one_step([s - lv for s, lv in zip(series, levels, strict=True)], seed)
        return self

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        """Roll steps ``1..max(steps_ahead)`` and return the rows of ``steps_ahead``.

        Raises:
            InsufficientHistoryError: If a series has fewer values than the lag window.
            ValueError: If future covariates are declared and the future frame does not
                cover every series and step ``1..max(steps_ahead)``.
        """
        qs = tuple(quantiles)
        if self.capabilities.future_covariates:
            check_future_coverage(inputs, self._future_columns())
        ids, bounds, _, y = split_series(inputs.history)
        lag = self._lag_window()
        series = [y[lo:hi] for lo, hi in bounds]
        for sid, values in zip(ids, series, strict=True):
            if len(values) < lag:
                raise InsufficientHistoryError(
                    f"series {sid!r} has {len(values)} rows, lag window is {lag}"
                )
        levels = self._levels(series)
        centred = [s - lv for s, lv in zip(series, levels, strict=True)]
        n_steps = inputs.future_steps_required
        rolled = self._roll(inputs, ids, centred, lag, n_steps)
        steps = np.asarray(inputs.steps_ahead, dtype=np.int64)
        mean = rolled[:, steps - 1] + levels[:, None]
        scale = np.broadcast_to(np.sqrt(steps.astype(np.float64)), mean.shape)
        residuals = self._one_step_residuals(centred)
        spread = (
            np.vstack([residual_spread(r, qs) for r in residuals])
            if residuals
            else np.empty((0, len(qs)))
        )
        table = assemble_forecast(inputs, ids, mean, scale, spread, qs, to_us(inputs.targets))
        return ForecastOutput(table, qs)

    # -- internals -----------------------------------------------------------------------

    def _roll(
        self, inputs: ForecastInputs, ids: list[str], centred: list[Floats], lag: int, n_steps: int
    ) -> Floats:
        """Predictions ``(n_series, n_steps)`` for steps ``1..n_steps`` (level-removed)."""
        buffer = np.empty((len(centred), lag + n_steps))
        for i, values in enumerate(centred):
            buffer[i, :lag] = values[len(values) - lag :]
        future = self._future_matrices(inputs, ids, n_steps)
        for step in range(1, n_steps + 1):
            window = buffer[:, step - 1 : step - 1 + lag]
            row = None if future is None else {c: m[:, step - 1] for c, m in future.items()}
            buffer[:, lag + step - 1] = self._predict_step(window, row, step)
        return buffer[:, lag:]

    def _future_matrices(
        self, inputs: ForecastInputs, ids: list[str], n_steps: int
    ) -> dict[str, Floats] | None:
        """Per column ``(n_series, n_steps)`` matrices from the future frame."""
        if not self.capabilities.future_covariates:
            return None
        future = inputs.future
        assert future is not None  # guaranteed by check_future_coverage
        row = {sid: i for i, sid in enumerate(ids)}
        rows = np.fromiter((row[str(s)] for s in future["series_id"].to_pylist()), dtype=np.int64)
        cols = np.asarray(future["h"].cast(pa.int64()).to_numpy(), dtype=np.int64) - 1
        keep = (rows >= 0) & (cols >= 0) & (cols < n_steps)
        out: dict[str, Floats] = {}
        for name in self._future_columns():
            matrix = np.full((len(ids), n_steps), math.nan)
            values = future[name].cast(pa.float64()).to_numpy()
            matrix[rows[keep], cols[keep]] = values[keep]
            out[name] = matrix
        return out
