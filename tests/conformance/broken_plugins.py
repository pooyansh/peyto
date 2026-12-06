"""Plugins that each violate exactly one conformance check."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
import pyarrow as pa

from peyto.contracts import ArtifactManifest, ForecastInputs, ForecastOutput
from peyto.plugins.seasonal_naive import SeasonalNaive, SeasonalNaiveParams

__all__ = [
    "CrossingQuantiles",
    "LossyRoundtrip",
    "NonDeterministic",
    "UsesUndeclaredCovariate",
    "WrongRowCount",
]

_VALUE_COLUMNS = ("mean", "q10", "q50", "q90")


def _rebuild(out: ForecastOutput, table: pa.Table) -> ForecastOutput:
    return ForecastOutput(table, out.quantiles)


def _shift(table: pa.Table, deltas: np.ndarray) -> pa.Table:
    for name in table.column_names:
        if name == "mean" or (name.startswith("q") and name[1:].isdigit()):
            idx = table.schema.get_field_index(name)
            values = np.asarray(table[name]) + deltas
            table = table.set_column(idx, name, pa.array(values, pa.float64()))
    return table


class CrossingQuantiles(SeasonalNaive):
    """Swaps the q10 and q90 columns."""

    name: ClassVar[str] = "broken_crossing_quantiles"

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        out = super().predict(inputs, quantiles=quantiles)
        table = out.table
        if "q10" in table.column_names and "q90" in table.column_names:
            lo, hi = table["q10"], table["q90"]
            table = table.set_column(table.schema.get_field_index("q10"), "q10", hi)
            table = table.set_column(table.schema.get_field_index("q90"), "q90", lo)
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
        return _rebuild(out, _shift(out.table, deltas))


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
        return _rebuild(out, _shift(out.table, np.full(out.table.num_rows, self._offset)))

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
        return _rebuild(out, _shift(out.table, np.full(out.table.num_rows, self._bump)))

    @classmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self:
        model = super().load(directory, manifest)
        model._bump = 1.0
        return model
