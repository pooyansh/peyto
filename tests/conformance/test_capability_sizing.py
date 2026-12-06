"""The gate must size synthetic inputs from each plugin's declared capabilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import ClassVar

import pytest

from peyto.conformance import CHECK_NAMES, run_conformance
from peyto.contracts import Capabilities, Forecaster, ForecastInputs, ForecastOutput
from peyto.plugins.seasonal_naive import SeasonalNaive, SeasonalNaiveParams


class LongSeason(SeasonalNaive):
    """Needs 100 history rows (season_length=100, min_history=100)."""

    name: ClassVar[str] = "sizing_long_season"
    capabilities: ClassVar[Capabilities] = replace(SeasonalNaive.capabilities, min_history=100)

    def __init__(self, params: SeasonalNaiveParams | None = None) -> None:
        super().__init__(params if params is not None else SeasonalNaiveParams(season_length=100))


class VeryLongSeason(SeasonalNaive):
    """Needs more history than the default synthetic daily grid offers before the origin."""

    name: ClassVar[str] = "sizing_very_long_season"
    capabilities: ClassVar[Capabilities] = replace(SeasonalNaive.capabilities, min_history=400)

    def __init__(self, params: SeasonalNaiveParams | None = None) -> None:
        super().__init__(params if params is not None else SeasonalNaiveParams(season_length=400))


class LongLag(SeasonalNaive):
    """Declares max_lag=80 and uses all 80 rows as its season."""

    name: ClassVar[str] = "sizing_long_lag"
    capabilities: ClassVar[Capabilities] = replace(SeasonalNaive.capabilities, max_lag=80)

    def __init__(self, params: SeasonalNaiveParams | None = None) -> None:
        super().__init__(params if params is not None else SeasonalNaiveParams(season_length=80))


class ShortHorizon(SeasonalNaive):
    """Enforces its declared max_horizon=3 (grid periods, gap included)."""

    name: ClassVar[str] = "sizing_short_horizon"
    capabilities: ClassVar[Capabilities] = replace(SeasonalNaive.capabilities, max_horizon=3)

    def predict(
        self, inputs: ForecastInputs, *, quantiles: Sequence[float] = (0.5,)
    ) -> ForecastOutput:
        if max(inputs.steps_ahead) > 3:
            raise ValueError("steps_ahead exceeds declared max_horizon")
        return super().predict(inputs, quantiles=quantiles)


@pytest.mark.parametrize("plugin", [LongSeason, VeryLongSeason, LongLag, ShortHorizon])
def test_capability_sized_plugin_passes_all_checks(plugin: type[Forecaster]) -> None:
    report = run_conformance(plugin)
    assert report.failed == {}
    assert len(report.passed) == len(CHECK_NAMES)
    assert report.ok
