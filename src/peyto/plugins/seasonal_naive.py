"""Seasonal naive benchmark: repeat the last season, widen by past seasonal errors."""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, Self
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import pyarrow as pa
from pydantic import BaseModel, ConfigDict

from peyto.contracts import (
    TS_UTC,
    ArtifactManifest,
    Capabilities,
    ForecastInputs,
    ForecastOutput,
    InsufficientHistoryError,
    output_schema,
)
from peyto.timegrid import DurationLag, LagSpec

__all__ = ["SeasonalNaive", "SeasonalNaiveParams"]

_PARAMS_FILE = "params.json"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_US = timedelta(microseconds=1)
_FIRST_WALK = 8
_WALK_GROWTH = 4

_Ints = npt.NDArray[np.int64]
_Floats = npt.NDArray[np.float64]


class SeasonalNaiveParams(BaseModel):
    """Parameters: season length in periods (int >= 1) or as a wall-clock duration."""

    model_config = ConfigDict(extra="forbid")

    season_length: LagSpec = 5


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
        ids, bounds, ds, y = _group_history(inputs.history)
        targets = _to_us(inputs.targets)
        steps = np.asarray(inputs.steps_ahead, dtype=np.int64)
        season = self.params.season_length
        n_series, horizon = len(ids), len(targets)
        mean = np.empty((n_series, horizon))
        scale = np.empty((n_series, horizon))
        spread = np.zeros((n_series, len(qs)))
        if isinstance(season, int):
            fixed_scale = np.sqrt(np.ceil(steps / season))
            for i, (lo, hi) in enumerate(bounds):
                yi = y[lo:hi]
                if len(yi) < season:
                    raise InsufficientHistoryError(
                        f"series {ids[i]!r} has {len(yi)} rows, season_length is {season}"
                    )
                mean[i] = yi[len(yi) - season + (steps - 1) % season]
                scale[i] = fixed_scale
                spread[i] = _spread(yi[season:] - yi[:-season], qs)
        else:
            walker = _DurationSeason(inputs, season, ds, targets)
            for i, (lo, hi) in enumerate(bounds):
                mean[i], scale[i], errors = walker.series(ds[lo:hi], y[lo:hi])
                spread[i] = _spread(errors, qs)
        return ForecastOutput(_assemble(inputs, ids, mean, scale, spread, qs, targets), qs)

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


def _us(value: datetime) -> int:
    return (value - _EPOCH) // _US


def _to_us(values: Sequence[datetime]) -> _Ints:
    return np.fromiter((_us(v) for v in values), dtype=np.int64, count=len(values))


def _from_us(value: int) -> datetime:
    return _EPOCH + value * _US


def _group_history(history: pa.Table) -> tuple[list[str], list[tuple[int, int]], _Ints, _Floats]:
    """Sort by (series, ds) and return ids, row bounds per series, int64 us ds and float y."""
    table = history.select(["series_id", "ds", "y"]).sort_by(
        [("series_id", "ascending"), ("ds", "ascending")]
    )
    encoded = table["series_id"].combine_chunks().dictionary_encode()
    ids = [str(v) for v in encoded.dictionary.to_pylist()]
    codes = encoded.indices.to_numpy(zero_copy_only=False)
    cuts = np.flatnonzero(np.diff(codes)) + 1
    edges = [0, *cuts.tolist(), len(codes)] if len(codes) else [0]
    bounds = list(itertools.pairwise(edges))
    ds = table["ds"].cast(pa.int64()).to_numpy()
    y = table["y"].cast(pa.float64()).to_numpy()
    return ids, bounds, ds, y


def _spread(errors: _Floats, qs: Sequence[float]) -> _Floats:
    return np.quantile(errors, qs) if len(errors) else np.zeros(len(qs))


def _assemble(
    inputs: ForecastInputs,
    ids: list[str],
    mean: _Floats,
    scale: _Floats,
    spread: _Floats,
    qs: tuple[float, ...],
    targets: _Ints,
) -> pa.Table:
    n_series, horizon = mean.shape
    flat_mean = mean.ravel()
    flat_scale = scale.ravel()
    quantile_values = flat_mean[:, None] + np.repeat(spread, horizon, axis=0) * flat_scale[:, None]
    schema = output_schema(qs)
    n_rows = n_series * horizon
    columns: list[pa.Array[Any]] = [
        pa.array(np.repeat(np.asarray(ids, dtype=object), horizon), pa.string()),
        pa.array(
            np.full(n_rows, _us(inputs.origin), dtype=np.int64).view("datetime64[us]"), TS_UTC
        ),
        pa.array(np.tile(targets, n_series).view("datetime64[us]"), TS_UTC),
        pa.array(np.tile(np.asarray(inputs.steps_ahead, dtype=np.int32), n_series)),
        pa.array(flat_mean),
    ]
    columns.extend(pa.array(quantile_values[:, j]) for j in range(len(qs)))
    return pa.table(columns, schema=schema)


@dataclass
class _DurationSeason:
    """Wall-clock season lookups sharing lagged instants across series."""

    inputs: ForecastInputs
    season: DurationLag
    ds: _Ints
    targets: _Ints

    def __post_init__(self) -> None:
        self._every_us = self.season.every // _US
        self._tz = ZoneInfo(self.inputs.tz)
        self._origin = _us(self.inputs.origin)
        self._candidates: list[list[int]] = [[] for _ in self.targets]
        unique = np.unique(self.ds)
        self._unique = unique
        self._unique_lagged = np.fromiter(
            (self._lagged(int(v), 1) for v in unique), dtype=np.int64, count=len(unique)
        )

    def _lagged(self, instant: int, k: int) -> int:
        local = _from_us(instant).astimezone(self._tz)
        return _us((local - k * self.season.every).astimezone(UTC))

    def _upto(self, target_idx: int, k: int) -> _Ints:
        """Instants ``target - j * every`` (wall-clock) for ``j = 1..k``, cached per target."""
        cache = self._candidates[target_idx]
        while len(cache) < k:
            cache.append(self._lagged(int(self.targets[target_idx]), len(cache) + 1))
        return np.asarray(cache[:k], dtype=np.int64)

    def series(self, ds: _Ints, y: _Floats) -> tuple[_Floats, _Floats, _Floats]:
        """Mean, quantile scale and seasonal errors of one series (``ds`` sorted ascending).

        Rows sharing a timestamp are deduplicated, keeping the last.
        """
        keep = np.append(ds[1:] != ds[:-1], True)
        ds, y = ds[keep], y[keep]
        mean = np.empty(len(self.targets))
        scale = np.empty(len(self.targets))
        for j, t in enumerate(self.targets):
            k_max = max(1, -(-(int(t) - int(ds[0])) // self._every_us))
            k, row = self._first_hit(j, k_max, ds)
            mean[j] = y[row] if k else y[-1]
            scale[j] = math.sqrt(k or k_max)
        lagged = self._unique_lagged[np.searchsorted(self._unique, ds)]
        pos = _last_index(ds, lagged)
        valid = (pos >= 0) & (ds[np.maximum(pos, 0)] == lagged)
        return mean, scale, y[valid] - y[pos[valid]]

    def _first_hit(self, target_idx: int, k_max: int, ds: _Ints) -> tuple[int, int]:
        """Smallest ``k <= k_max`` whose instant is in ``ds`` and <= origin, with its row.

        Returns ``(0, -1)`` if there is none.
        """
        upto = min(k_max, _FIRST_WALK)
        while True:
            cands = self._upto(target_idx, upto)
            pos = _last_index(ds, cands)
            hit = (pos >= 0) & (ds[np.maximum(pos, 0)] == cands) & (cands <= self._origin)
            if hit.any():
                first = int(np.argmax(hit))
                return first + 1, int(pos[first])
            if upto == k_max:
                return 0, -1
            upto = min(k_max, upto * _WALK_GROWTH)


def _last_index(sorted_ds: _Ints, values: _Ints) -> _Ints:
    """Index of the last element <= each value (-1 if none)."""
    return np.searchsorted(sorted_ds, values, side="right") - 1
