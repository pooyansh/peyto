"""Plugins that each violate exactly one conformance check."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
import pyarrow as pa

from peyto.contracts import (
    ArtifactManifest,
    ForecastInputs,
    ForecastOutput,
    quantile_column,
    value_columns,
)
from peyto.plugins.seasonal_naive import SeasonalNaive, SeasonalNaiveParams

__all__ = [
    "CrossingQuantiles",
    "GapIgnorant",
    "LossyRoundtrip",
    "NoisyButIgnoresExtra",
    "NonDeterministic",
    "SaveMutatesState",
    "UsesUndeclaredCovariate",
    "WrongRowCount",
]

_LOW, _HIGH = quantile_column(0.1), quantile_column(0.9)


def _rebuild(out: ForecastOutput, table: pa.Table) -> ForecastOutput:
    return ForecastOutput(table, out.quantiles)


def _shift(out: ForecastOutput, deltas: np.ndarray) -> ForecastOutput:
    table = out.table
    for name in value_columns(out.quantiles):
        values = np.asarray(table[name]) + deltas
        table = table.set_column(table.schema.get_field_index(name), name, pa.array(values))
    return _rebuild(out, table)


class CrossingQuantiles(SeasonalNaive):
    """Swaps the lowest and highest conformance quantile columns (q10 and q90)."""

    name: ClassVar[str] = "broken_crossing_quantiles"

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        table = out.table
        if _LOW in table.column_names and _HIGH in table.column_names:
            lo, hi = table[_LOW], table[_HIGH]
            table = table.set_column(table.schema.get_field_index(_LOW), _LOW, hi)
            table = table.set_column(table.schema.get_field_index(_HIGH), _HIGH, lo)
        return _rebuild(out, table)


class WrongRowCount(SeasonalNaive):
    """Drops the last forecast row."""

    name: ClassVar[str] = "broken_wrong_row_count"

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        return _rebuild(out, out.table.slice(0, out.table.num_rows - 1))


class UsesUndeclaredCovariate(SeasonalNaive):
    """Adds the per-series mean of ``x_undeclared`` to every forecast value."""

    name: ClassVar[str] = "broken_undeclared_covariate"

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        if "x_undeclared" not in inputs.history.column_names:
            return out
        hist = inputs.history.to_pydict()
        sums: dict[str, list[float]] = {}
        for sid, x in zip(hist["series_id"], hist["x_undeclared"], strict=True):
            sums.setdefault(sid, []).append(x)
        means = {sid: float(np.mean(v)) for sid, v in sums.items()}
        deltas = np.array([means[s] for s in out.table["series_id"].to_pylist()])
        return _shift(out, deltas)


class NonDeterministic(SeasonalNaive):
    """Draws an unseeded offset at fit time (persisted by save/load) yet claims determinism."""

    name: ClassVar[str] = "broken_non_deterministic"
    _OFFSET_FILE: ClassVar[str] = "offset.json"

    def __init__(self, params: SeasonalNaiveParams | None = None) -> None:
        super().__init__(params)
        self._offset = 0.0

    def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
        self._offset = float(np.random.default_rng().normal())
        return self

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        return _shift(out, np.full(out.table.num_rows, self._offset))

    def save(self, directory: str) -> ArtifactManifest:
        manifest = super().save(directory)
        (Path(directory) / self._OFFSET_FILE).write_text(json.dumps(self._offset), "utf-8")
        return ArtifactManifest(
            files={**manifest.files, "offset": self._OFFSET_FILE},
            plugin=manifest.plugin,
            plugin_version=manifest.plugin_version,
            params=manifest.params,
        )

    @classmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self:
        model = super().load(directory, manifest)
        raw = (Path(directory) / manifest.files["offset"]).read_text("utf-8")
        model._offset = float(json.loads(raw))
        return model


class LossyRoundtrip(SeasonalNaive):
    """Predictions are shifted by +1 after a save/load round trip."""

    name: ClassVar[str] = "broken_lossy_roundtrip"

    def __init__(self, params: SeasonalNaiveParams | None = None) -> None:
        super().__init__(params)
        self._bump = 0.0

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        return _shift(out, np.full(out.table.num_rows, self._bump))

    @classmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self:
        model = super().load(directory, manifest)
        model._bump = 1.0
        return model


class NoisyButIgnoresExtra(SeasonalNaive):
    """Honestly non-deterministic: unseeded fit-time noise, extra columns ignored."""

    name: ClassVar[str] = "noisy_ignores_extra"
    capabilities: ClassVar = dataclasses.replace(SeasonalNaive.capabilities, deterministic=False)

    def __init__(self, params: SeasonalNaiveParams | None = None) -> None:
        super().__init__(params)
        self._offset = 0.0

    def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
        self._offset = float(np.random.default_rng().normal())
        return self

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        return _shift(out, np.full(out.table.num_rows, self._offset))


class SaveMutatesState(SeasonalNaive):
    """Saving clears the offset that predict needs; reloading restores it."""

    name: ClassVar[str] = "save_mutates_state"

    def __init__(self, params: SeasonalNaiveParams | None = None) -> None:
        super().__init__(params)
        self._offset: float | None = 0.0

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        assert self._offset is not None, "state lost"
        return _shift(out, np.full(out.table.num_rows, self._offset))

    def save(self, directory: str) -> ArtifactManifest:
        self._offset = None
        return super().save(directory)

    @classmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self:
        return super().load(directory, manifest)


class GapIgnorant(SeasonalNaive):
    """Restarts the step counter after the gap: forecasts steps 1..H labelled gap+1..gap+H."""

    name: ClassVar[str] = "broken_gap_ignorant"

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        restarted = tuple(range(1, inputs.horizon + 1))
        out = super().predict(
            dataclasses.replace(inputs, steps_ahead=restarted), quantiles=quantiles
        )
        n_series = out.table.num_rows // inputs.horizon
        labels = pa.array(np.tile(np.asarray(inputs.steps_ahead, dtype=np.int32), n_series))
        table = out.table.set_column(out.table.schema.get_field_index("h"), "h", labels)
        return _rebuild(out, table)
