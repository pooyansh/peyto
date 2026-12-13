"""A mean forecaster that imports ``texttable`` at module level.

The platform image has no ``texttable``, so importing this module fails there; it works in a
model image that was built with the plugin's own dependencies.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
import texttable
from pydantic import BaseModel, ConfigDict

from peyto.contracts import ArtifactManifest, Capabilities, ForecastInputs, ForecastOutput
from peyto.plugins._series import assemble_forecast, residual_spread, split_series, to_us

__all__ = ["NeedsExtraDep", "NeedsExtraDepParams"]

_PARAMS_FILE = "params.json"


class NeedsExtraDepParams(BaseModel):
    """No parameters."""

    model_config = ConfigDict(extra="forbid")


class NeedsExtraDep:
    """Forecast every target with the mean of the series' history."""

    name: ClassVar[str] = "needs_extra_dep"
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
    params_schema: ClassVar[type[BaseModel]] = NeedsExtraDepParams

    def __init__(self, params: NeedsExtraDepParams | None = None) -> None:
        self.params = params if params is not None else NeedsExtraDepParams()

    def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
        """Nothing to fit; returns self."""
        return self

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        """The mean of each series' history at every target, widened by its spread."""
        qs = tuple(quantiles)
        ids, bounds, _, y = split_series(inputs.history)
        targets = to_us(inputs.targets)
        mean = np.empty((len(ids), len(targets)))
        spread = np.zeros((len(ids), len(qs)))
        for i, (lo, hi) in enumerate(bounds):
            mean[i] = y[lo:hi].mean()
            spread[i] = residual_spread(y[lo:hi] - y[lo:hi].mean(), qs)
        scale = np.ones_like(mean)
        return ForecastOutput(assemble_forecast(inputs, ids, mean, scale, spread, qs, targets), qs)

    def summary(self, inputs: ForecastInputs) -> str:
        """A text table of the series' means (the use of ``texttable``)."""
        ids, bounds, _, y = split_series(inputs.history)
        table = texttable.Texttable()
        table.add_rows(
            [
                ["series", "mean"],
                *[[i, y[lo:hi].mean()] for i, (lo, hi) in zip(ids, bounds, strict=True)],
            ]
        )
        return str(table.draw())

    def save(self, directory: str) -> ArtifactManifest:
        """Write ``params.json`` into ``directory``."""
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
        return cls(NeedsExtraDepParams.model_validate(raw))
