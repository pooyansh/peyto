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
_LEVEL_WINDOW = 16
_STATIONARY_TOL = 1e-9
_TARGET_RADIUS = 0.999


def _spectral_radius(coef: Floats) -> float:
    """Largest eigenvalue modulus of the AR companion matrix (lag 1 first)."""
    lags = len(coef)
    companion = np.zeros((lags, lags))
    companion[0] = coef
    if lags > 1:
        companion[1:, :-1] = np.eye(lags - 1)
    return float(np.abs(np.linalg.eigvals(companion)).max())


def _make_stationary(coef: Floats) -> tuple[Floats, bool]:
    """Shrink ``coef`` until the AR polynomial is stationary.

    A fit is accepted when every companion eigenvalue has modulus below ``1 - 1e-9``.
    Otherwise ``phi_i`` is replaced by ``phi_i * s**i``, which scales every root of the
    companion matrix by ``s``, with ``s = 0.999 / radius`` so the spectral radius becomes 0.999.

    Returns:
        The (possibly shrunk) coefficients and whether they were adjusted.
    """
    radius = _spectral_radius(coef)
    if radius < 1.0 - _STATIONARY_TOL:
        return coef, False
    factor = _TARGET_RADIUS / radius
    shrunk = coef * factor ** np.arange(1, len(coef) + 1)
    while _spectral_radius(shrunk) > _TARGET_RADIUS:  # guard against rounding
        shrunk = shrunk * (1.0 - 1e-6) ** np.arange(1, len(coef) + 1)
    return shrunk, True


class ARRecursiveParams(BaseModel):
    """Parameters: number of autoregressive lags (1..64)."""

    model_config = ConfigDict(extra="forbid")

    lags: int = Field(default=5, ge=1, le=_MAX_LAGS)


class ARRecursive(RecursiveForecaster):
    """Global AR(``lags``) model rolled recursively over gap and horizon.

    The level of a point is the mean of the ``W = max(lags, 16)`` values before it, in fit
    and in predict alike: at fit time every training point is demeaned by its own trailing
    window, at predict time every rolled step by the mean of the last ``W`` values (observed
    or predicted). A forecast therefore depends only on the last ``W`` history rows, not on
    how many rows are passed. One coefficient vector plus a shared intercept is fitted by
    least squares across all series: ``y[t] - m[t] = c + sum_i phi_i (y[t - i] - m[t])``
    with ``m[t]`` the trailing mean; forecasts add ``m[t]`` back.

    After the least-squares fit the AR polynomial is checked for stationarity (companion
    eigenvalues strictly inside the unit circle, tolerance ``1e-9``). If it is not, the
    coefficients are shrunk (``phi_i * s**i``) until the spectral radius is 0.999;
    :attr:`stationarity_adjusted` and the saved manifest (``extra``) record this.

    ``capabilities.max_lag`` is the parameter upper bound (64), so synthetic inputs are
    always long enough; the instance requires ``max(params.lags, 16)`` values per series.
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
        self._adjusted = False

    @property
    def stationarity_adjusted(self) -> bool:
        """True if the fitted coefficients were shrunk to make the AR polynomial stationary."""
        return self._adjusted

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

    def _level_window(self) -> int:
        return max(self.params.lags, _LEVEL_WINDOW)

    def _lag_window(self) -> int:
        return self._level_window()

    def _design(self, values: Floats) -> tuple[Floats, Floats]:
        """Level-removed lag matrix (lag 1 first) and targets; empty if too short."""
        lags, width = self.params.lags, self._level_window()
        if len(values) <= width:
            return np.empty((0, lags)), np.empty(0)
        windows = sliding_window_view(values, width + 1)
        prior = windows[:, :width]
        level = prior.mean(axis=1)
        x = prior[:, width - lags :][:, ::-1] - level[:, None]
        return x, windows[:, width] - level

    def _fit_one_step(self, series: Sequence[Floats], seed: int | None) -> None:
        designs = [self._design(s) for s in series]
        x = np.vstack([d[0] for d in designs]) if designs else np.empty((0, self.params.lags))
        y = np.concatenate([d[1] for d in designs]) if designs else np.empty(0)
        if len(y) == 0:
            raise InsufficientHistoryError(
                f"no series has more than {self._level_window()} rows; cannot fit AR"
            )
        design = np.column_stack([x, np.ones(len(y))])
        solution, *_ = np.linalg.lstsq(design, y, rcond=None)
        self._coef, self._adjusted = _make_stationary(solution[:-1])
        self._intercept = float(solution[-1])

    def _predict_step(
        self, windows: Floats, future: Mapping[str, Floats] | None, step: int
    ) -> Floats:
        coef = self._fitted()
        level = windows.mean(axis=1)
        recent = windows[:, windows.shape[1] - self.params.lags :][:, ::-1]
        return level + (recent - level[:, None]) @ coef + self._intercept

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
        state = {
            "coef": coef.tolist(),
            "intercept": self._intercept,
            "stationarity_adjusted": self._adjusted,
        }
        (path / _COEF_FILE).write_text(json.dumps(state), encoding="utf-8")
        return ArtifactManifest(
            files={"params": _PARAMS_FILE, "coefficients": _COEF_FILE},
            plugin=self.name,
            plugin_version=self.version,
            params=dumped,
            extra={"stationarity_adjusted": self._adjusted},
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
        coef = np.asarray(state["coef"], dtype=np.float64)
        if coef.shape != (params.lags,):
            raise ValueError(f"coef has {coef.size} entries, params.lags is {params.lags}")
        model._coef = coef
        model._intercept = float(state["intercept"])
        model._adjusted = bool(state.get("stationarity_adjusted", False))
        return model
