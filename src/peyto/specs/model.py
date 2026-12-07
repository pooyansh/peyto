"""Pydantic models for a ForecastSpec, mirroring the design doc's YAML contract."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from peyto.timegrid import TimeConfig

__all__ = [
    "Actuals",
    "Backtest",
    "ColumnRef",
    "Data",
    "Events",
    "Features",
    "ForecastSpec",
    "Horizon",
    "LagSource",
    "Metadata",
    "ModelSpec",
    "Monitoring",
    "Promotion",
]

_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,40}$"
# Loose on purpose: any levels in (0, 1), not only whole percents — the platform-wide
# quantile decision is still open, so the spec must not pre-empt it.
Quantile = Annotated[float, Field(gt=0.0, lt=1.0)]
_Name = Annotated[str, Field(min_length=1)]


class _SpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Metadata(_SpecModel):
    """Identity of a spec: a machine-safe name and its owning team."""

    name: Annotated[str, Field(pattern=_NAME_PATTERN)]
    owner: _Name


class ColumnRef(_SpecModel):
    """A column read from a feature view (target or history)."""

    feature_view: _Name
    column: _Name


class Events(_SpecModel):
    """Event calendar features; ``adjustment`` means post-model effect, not input."""

    feature_view: _Name
    use: Literal["model_input", "adjustment"] = "model_input"


class LagSource(_SpecModel):
    """Where lag features come from: computed by the plugin or read from the store."""

    source: Literal["plugin", "store"] = "plugin"


class Features(_SpecModel):
    """Feature references and how much history the model needs."""

    feast_project: _Name
    feature_service: _Name
    history: ColumnRef
    static: list[_Name] = Field(default_factory=list)
    events: Events | None = None
    lags: LagSource = Field(default_factory=LagSource)
    history_window: Annotated[int, Field(ge=1)]


class Data(_SpecModel):
    """Source data: series identity, target and features."""

    series_keys: Annotated[list[_Name], Field(min_length=1)]
    target: ColumnRef
    features: Features


class ModelSpec(_SpecModel):
    """Plugin choice and hyperparameters; ``params`` is validated by the plugin's schema."""

    plugin: _Name
    plugin_version: _Name
    params: dict[str, Any] = Field(default_factory=dict)
    quantiles: list[Quantile] = Field(default_factory=lambda: [0.5])
    seed: int | None = None


class Horizon(_SpecModel):
    """Targets are periods ``gap+1 .. gap+steps`` after the origin."""

    steps: Annotated[int, Field(ge=1)]
    gap: Annotated[int, Field(ge=0)] = 0


class Backtest(_SpecModel):
    """Backtest origins and scorecard; ``h`` in breakdowns is the forecast lag."""

    strategy: Literal["expanding", "rolling"]
    n_origins: Annotated[int, Field(ge=1)]
    step: Annotated[int, Field(ge=1)]
    metrics: Annotated[list[_Name], Field(min_length=1)]
    breakdowns: list[_Name] = Field(default_factory=list)


class Promotion(_SpecModel):
    """Promotion gate config, passed through untouched; M5's GateConfig validates it."""

    gate: dict[str, Any] = Field(default_factory=dict)


class Actuals(_SpecModel):
    """Labels read at evaluate's as_of; the same labels used for training."""

    feature_service: _Name


class Monitoring(_SpecModel):
    """Where matured actuals come from."""

    actuals: Actuals


class ForecastSpec(_SpecModel):
    """A registered forecast definition: data, time, model, horizon and evaluation."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    api_version: Literal["forecast.platform/v0"] = Field(
        default="forecast.platform/v0", alias="apiVersion"
    )
    kind: Literal["ForecastSpec"] = "ForecastSpec"
    metadata: Metadata
    data: Data
    time: TimeConfig
    model: ModelSpec
    horizon: Horizon
    backtest: Backtest
    promotion: Promotion = Field(default_factory=Promotion)
    monitoring: Monitoring
