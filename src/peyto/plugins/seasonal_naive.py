"""Seasonal naive benchmark: repeat the last season, widen by past seasonal errors."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, Self, cast
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, field_validator

from peyto.contracts import (
    ArtifactManifest,
    Capabilities,
    ForecastInputs,
    ForecastOutput,
    InsufficientHistoryError,
    output_schema,
    quantile_column,
)
from peyto.timegrid import parse_duration

__all__ = ["DurationSpec", "SeasonalNaive", "SeasonalNaiveParams"]

_PARAMS_FILE = "params.json"


class DurationSpec(BaseModel):
    """A wall-clock season such as ``{"every": "1d"}``."""

    model_config = ConfigDict(extra="forbid")

    every: str

    @field_validator("every")
    @classmethod
    def _valid_duration(cls, value: str) -> str:
        parse_duration(value)
        return value


class SeasonalNaiveParams(BaseModel):
    """Parameters: season length in periods (int >= 1) or as a wall-clock duration."""

    model_config = ConfigDict(extra="forbid")

    season_length: int | DurationSpec = 5

    @field_validator("season_length")
    @classmethod
    def _positive(cls, value: int | DurationSpec) -> int | DurationSpec:
        if isinstance(value, int) and value < 1:
            raise ValueError("season_length must be >= 1")
        return value


class SeasonalNaive:
    """Forecast each target with the value one season earlier.

    With an integer season ``m`` the mean at step ``h`` is ``y[n - m + (h - 1) % m]``. With a
    duration season the value at ``target - k * every`` (wall-clock, in the inputs' zone) is
    used, for the smallest ``k`` whose instant is in the history; if none is, the last value
    is used and ``k`` is the number of seasons spanned by ``[first history ds, target]``.
    Quantiles are ``mean + Q_q(seasonal errors) * sqrt(k)``.
    """

    name: ClassVar[str] = "seasonal_naive"
    version: ClassVar[str] = "0.1.0"
    capabilities: ClassVar[Capabilities] = Capabilities(
        requires_fit=False,
        global_model=False,
        past_covariates=False,
        future_covariates=False,
        static_covariates=False,
        output="quantile",
        strategy="multi_output",
        deterministic=True,
        min_history=1,
    )
    params_schema: ClassVar[type[BaseModel]] = SeasonalNaiveParams

    def __init__(self, params: SeasonalNaiveParams | None = None) -> None:
        self.params = params if params is not None else SeasonalNaiveParams()

    def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
        """Nothing to fit; returns self."""
        return self

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        """Forecast every target of every series.

        Raises:
            InsufficientHistoryError: If an integer season exceeds a series' history length.
        """
        qs = tuple(quantiles)
        series = _split_series(inputs.history)
        cols: dict[str, list[Any]] = {"series_id": [], "ds": [], "h": [], "mean": []}
        qcols: dict[str, list[float]] = {quantile_column(q): [] for q in qs}
        season = self.params.season_length
        for sid in sorted(series):
            ds, y = series[sid]
            if isinstance(season, int):
                mean, scale, errors = _int_season(sid, ds, y, season, inputs.steps_ahead)
            else:
                every = parse_duration(season.every)
                mean, scale, errors = _duration_season(inputs, ds, y, every)
            spread = np.quantile(errors, qs) if len(errors) else np.zeros(len(qs))
            cols["series_id"] += [sid] * len(mean)
            cols["ds"] += list(inputs.targets)
            cols["h"] += list(inputs.steps_ahead)
            cols["mean"] += mean
            for i, q in enumerate(qs):
                qcols[quantile_column(q)] += [
                    m + float(spread[i]) * s for m, s in zip(mean, scale, strict=True)
                ]
        schema = output_schema(qs)
        n = len(cols["mean"])
        data: dict[str, pa.Array[Any]] = {
            "series_id": pa.array(cols["series_id"], pa.string()),
            "origin": pa.array([inputs.origin] * n, schema.field("origin").type),
            "ds": pa.array(cols["ds"], schema.field("ds").type),
            "h": pa.array(cols["h"], pa.int32()),
            "mean": pa.array(cols["mean"], pa.float64()),
        }
        data.update({k: pa.array(v, pa.float64()) for k, v in qcols.items()})
        return ForecastOutput(pa.table(data, schema=schema), qs)

    def save(self, directory: str) -> ArtifactManifest:
        """Write ``params.json`` into ``directory``, creating it if needed."""
        dumped = self.params.model_dump(mode="json")
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / _PARAMS_FILE).write_text(json.dumps(dumped), encoding="utf-8")
        return ArtifactManifest(
            files={"params": _PARAMS_FILE},
            plugin=self.name,
            plugin_version=self.version,
            params=dumped,
        )

    @classmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self:
        """Restore from ``params.json``."""
        raw = json.loads((Path(directory) / manifest.files["params"]).read_text("utf-8"))
        return cls(SeasonalNaiveParams.model_validate(raw))


def _split_series(history: pa.Table) -> dict[str, tuple[list[datetime], np.ndarray]]:
    # to_pylist() elements are untyped; the history contract guarantees str ids and
    # tz-aware timestamp ds, so cast once at the boundary.
    ids = cast("list[str]", history["series_id"].to_pylist())
    ds = cast("list[datetime]", history["ds"].to_pylist())
    y = history["y"].to_numpy(zero_copy_only=False).astype(float)
    grouped: dict[str, list[int]] = {}
    for i, sid in enumerate(ids):
        grouped.setdefault(sid, []).append(i)
    result: dict[str, tuple[list[datetime], np.ndarray]] = {}
    for sid, idx in grouped.items():
        idx.sort(key=lambda i: ds[i])
        result[sid] = ([ds[i] for i in idx], y[idx])
    return result


def _int_season(
    sid: str, ds: list[datetime], y: np.ndarray, m: int, steps: Sequence[int]
) -> tuple[list[float], list[float], np.ndarray]:
    n = len(y)
    if n < m:
        raise InsufficientHistoryError(f"series {sid!r} has {n} rows, season_length is {m}")
    mean = [float(y[n - m + ((h - 1) % m)]) for h in steps]
    scale = [math.sqrt(math.ceil(h / m)) for h in steps]
    return mean, scale, y[m:] - y[:-m]


def _duration_season(
    inputs: ForecastInputs, ds: list[datetime], y: np.ndarray, every: timedelta
) -> tuple[list[float], list[float], np.ndarray]:
    tz = ZoneInfo(inputs.tz)
    lookup = dict(zip(ds, y.tolist(), strict=True))
    first = ds[0]
    mean: list[float] = []
    scale: list[float] = []
    for t in inputs.targets:
        local = t.astimezone(tz)
        k_max = max(1, math.ceil((t - first) / every))
        for k in range(1, k_max + 1):
            cand = (local - k * every).astimezone(ds[0].tzinfo)
            if cand <= inputs.origin and cand in lookup:
                mean.append(lookup[cand])
                scale.append(math.sqrt(k))
                break
        else:
            mean.append(float(y[-1]))
            scale.append(math.sqrt(k_max))
    errors = []
    for d, value in lookup.items():
        lagged = (d.astimezone(tz) - every).astimezone(d.tzinfo)
        if lagged in lookup:
            errors.append(value - lookup[lagged])
    return mean, scale, np.asarray(errors, dtype=float)
