"""Pydantic models for a ForecastSpec, mirroring the design doc's YAML contract."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from peyto.executor.port import PROFILE_NAME_PATTERN, ImageRef
from peyto.timegrid import Duration, TimeConfig

__all__ = [
    "Actuals",
    "Backtest",
    "ColumnRef",
    "Data",
    "DecayTrigger",
    "Events",
    "Features",
    "ForecastSpec",
    "Horizon",
    "LagSource",
    "Metadata",
    "ModelSpec",
    "Monitoring",
    "Promotion",
    "RetrainRule",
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


DEFAULT_COMPUTE = "default"


class ModelSpec(_SpecModel):
    """Plugin choice and hyperparameters; ``params`` is validated by the plugin's schema.

    ``image`` pins the model image the fit runs in (a registry-qualified digest reference) and
    ``compute`` names a deployment-defined resource profile. Both are left out of a dump while
    unset, so specs stored before the fields existed keep their hashes.
    """

    plugin: _Name
    plugin_version: _Name
    params: dict[str, Any] = Field(default_factory=dict)
    quantiles: list[Quantile] = Field(default_factory=lambda: [0.5])
    seed: int | None = None
    image: str | None = None
    compute: Annotated[str, Field(pattern=PROFILE_NAME_PATTERN)] = DEFAULT_COMPUTE

    @field_validator("image")
    @classmethod
    def _image_is_pinned(cls, value: str | None) -> str | None:
        if value is not None:
            ImageRef.parse(value)  # raises ValueError, reported as a validation error
        return value

    @model_serializer(mode="wrap")
    def _omit_unset_placement(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        out: dict[str, Any] = handler(self)
        if self.image is None:
            out.pop("image", None)
        if self.compute == DEFAULT_COMPUTE:
            out.pop("compute", None)
        return out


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
    """Where matured actuals come from, and how stale the online store may get.

    ``online_staleness`` is the longest the last successful materialize may lag before the
    freshness check breaches; unset, the check uses twice the grid's period length. Unset it is
    left out of a dump, so specs stored before the field existed keep their content hash.
    """

    actuals: Actuals
    online_staleness: Duration | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_staleness(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        out: dict[str, Any] = handler(self)
        if self.online_staleness is None:
            out.pop("online_staleness", None)
        return out


class DecayTrigger(_SpecModel):
    """Fires a retrain when skill stays below a threshold for consecutive origins."""

    skill_below: float
    for_origins: Annotated[int, Field(ge=1)]


class RetrainRule(_SpecModel):
    """One retraining rule: a strategy plus a cadence (cron, decay trigger, or both)."""

    name: _Name
    strategy: Literal["full", "incremental"]
    cron: str | None = None
    on: DecayTrigger | None = None
    budget: dict[str, int | float] | None = None
    replay: Annotated[float, Field(ge=0.0, le=1.0)] | None = None
    window: Literal["all"] | Duration | None = None
    promotion: Literal["auto", "approve"] = "auto"

    @model_validator(mode="after")
    def _consistent(self) -> RetrainRule:
        if self.cron is None and self.on is None:
            raise ValueError("at least one of 'cron' or 'on' is required")
        if self.strategy == "full" and (self.budget is not None or self.replay is not None):
            raise ValueError("'budget' and 'replay' apply to incremental rules only")
        if self.strategy == "incremental" and self.window is not None:
            raise ValueError("'window' applies to full rules only")
        return self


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
    retrain: list[RetrainRule] | None = None

    @model_validator(mode="after")
    def _unique_retrain_names(self) -> ForecastSpec:
        names = [r.name for r in self.retrain or []]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"retrain rule names must be unique, duplicated: {dupes}")
        return self
