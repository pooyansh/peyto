"""Reference recursive model: a global linear AR(p) fitted by least squares."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from pydantic import BaseModel, ConfigDict, Field

from peyto.contracts import ArtifactManifest, Capabilities, InsufficientHistoryError
from peyto.plugins._series import Floats
from peyto.plugins.recursive import RecursiveForecaster

__all__ = ["ARRecursive", "ARRecursiveParams"]

_PARAMS_FILE = "params.json"
_COEF_FILE = "coefficients.json"
_MAX_LAGS = 64


class ARRecursiveParams(BaseModel):
    """Parameters: number of autoregressive lags (1..64)."""

    model_config = ConfigDict(extra="forbid")

    lags: int = Field(default=5, ge=1, le=_MAX_LAGS)


class ARRecursive(RecursiveForecaster):
    """Global AR(``lags``) model rolled recursively over gap and horizon.

    Every series is demeaned by the mean of the history it is given (at fit time its
    training history, at predict time the provided history window). One coefficient vector
    plus a shared intercept is fitted by least squares across all series on the demeaned
    values: ``z[t] = c + sum_i phi_i z[t - i]``. Forecasts roll the recursion forward, feeding
    each prediction back as the newest lag, and add the series mean back.

    ``capabilities.max_lag`` is the parameter upper bound (64), so synthetic inputs are
    always long enough; the instance requires ``params.lags`` values per series.
    """

    name: ClassVar[str] = "ar_recursive"
    version: ClassVar[str] = "0.1.0"
    capabilities: ClassVar[Capabilities] = Capabilities(
        requires_fit=True,
        global_model=True,
        past_covariates=False,
        future_covariates=False,
        static_covariates=False,
        output="quantile",
        strategy="recursive",
        max_lag=_MAX_LAGS,
        deterministic=True,
    )
    params_schema: ClassVar[type[BaseModel]] = ARRecursiveParams

    def __init__(self, params: ARRecursiveParams | None = None) -> None:
        self.params = params if params is not None else ARRecursiveParams()
        self._coef: Floats | None = None
        self._intercept = 0.0

    @property
    def coefficients(self) -> Floats:
        """Fitted AR coefficients, lag 1 first.

        Raises:
            RuntimeError: If the model is not fitted.
        """
        return self._fitted()

    @property
    def intercept(self) -> float:
        """Fitted intercept on the demeaned scale."""
        self._fitted()
        return self._intercept

    def _fitted(self) -> Floats:
        if self._coef is None:
            raise RuntimeError("model is not fitted; call fit() first")
        return self._coef

    def _lag_window(self) -> int:
        return self.params.lags

    def _levels(self, series: Sequence[Floats]) -> Floats:
        return np.array([float(s.mean()) if len(s) else 0.0 for s in series])

    def _design(self, values: Floats) -> tuple[Floats, Floats]:
        """Lag matrix (lag 1 first) and targets of one series; empty if too short."""
        lags = self.params.lags
        if len(values) <= lags:
            return np.empty((0, lags)), np.empty(0)
        windows = sliding_window_view(values, lags + 1)
        return windows[:, :lags][:, ::-1], windows[:, lags]

    def _fit_one_step(self, series: Sequence[Floats], seed: int | None) -> None:
        designs = [self._design(s) for s in series]
        x = np.vstack([d[0] for d in designs]) if designs else np.empty((0, self.params.lags))
        y = np.concatenate([d[1] for d in designs]) if designs else np.empty(0)
        if len(y) == 0:
            raise InsufficientHistoryError(
                f"no series has more than {self.params.lags} rows; cannot fit AR"
            )
        design = np.column_stack([x, np.ones(len(y))])
        solution, *_ = np.linalg.lstsq(design, y, rcond=None)
        self._coef = solution[:-1].copy()
        self._intercept = float(solution[-1])

    def _predict_step(
        self, windows: Floats, future: Mapping[str, Floats] | None, step: int
    ) -> Floats:
        coef = self._fitted()
        return windows[:, ::-1] @ coef + self._intercept

    def _one_step_residuals(self, series: Sequence[Floats]) -> list[Floats]:
        coef = self._fitted()
        out: list[Floats] = []
        for values in series:
            x, y = self._design(values)
            out.append(y - (x @ coef + self._intercept))
        return out

    def save(self, directory: str) -> ArtifactManifest:
        """Write ``params.json`` and ``coefficients.json`` into ``directory``.

        Raises:
            RuntimeError: If the model is not fitted.
        """
        coef = self._fitted()
        dumped = self.params.model_dump(mode="json")
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / _PARAMS_FILE).write_text(json.dumps(dumped), encoding="utf-8")
        state = {"coef": coef.tolist(), "intercept": self._intercept}
        (path / _COEF_FILE).write_text(json.dumps(state), encoding="utf-8")
        return ArtifactManifest(
            files={"params": _PARAMS_FILE, "coefficients": _COEF_FILE},
            plugin=self.name,
            plugin_version=self.version,
            params=dumped,
        )

    @classmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self:
        """Restore parameters and coefficients written by :meth:`save`."""
        path = Path(directory)
        params = ARRecursiveParams.model_validate_json(
            (path / manifest.files["params"]).read_text("utf-8")
        )
        state = json.loads((path / manifest.files["coefficients"]).read_text("utf-8"))
        model = cls(params)
        model._coef = np.asarray(state["coef"], dtype=np.float64)
        model._intercept = float(state["intercept"])
        return model
