"""The four validation layers: structure/grid, plugin params, capabilities, feature refs."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Protocol

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from pydantic import TypeAdapter, ValidationError

from peyto.contracts import Forecaster
from peyto.plugins.catalog import PluginInfo
from peyto.specs.model import ForecastSpec
from peyto.timegrid import (
    CalendarSource,
    CronError,
    DurationLag,
    GridError,
    Lag,
    LagSpec,
    TimeGrid,
    build_grid,
    format_duration,
    last_complete,
    max_resolved_lag,
    parse_cron,
    period_starting,
    previous_periods,
    resolve_lag,
    target_periods,
    to_utc,
)

if TYPE_CHECKING:
    from peyto.plugins.catalog import PluginCatalog

__all__ = [
    "DEFAULT_AT",
    "FeatureCatalog",
    "PermissiveCatalog",
    "ValidationIssue",
    "ValidationReport",
    "validate_spec",
]

# Fixed reference instant (the same one peyto.testing.synthetic uses) so validation is
# deterministic regardless of the wall clock; pass ``at`` to probe another instant.
DEFAULT_AT = datetime(2026, 12, 8, 12, tzinfo=UTC)

_LAG_ADAPTER: TypeAdapter[Lag] = TypeAdapter(LagSpec)
_MICROSECOND = timedelta(microseconds=1)


class FeatureCatalog(Protocol):
    """Port over the feature store (Feast from M7); keeps layer 4 storage-agnostic."""

    def service_exists(self, name: str) -> bool:
        """Whether a feature service or view called ``name`` exists."""
        ...

    def columns(self, service: str) -> Sequence[str]:
        """Column names of ``service``; empty when the catalog cannot enumerate them."""
        ...


class PermissiveCatalog:
    """Default until M7: every reference exists, columns are unknown."""

    def service_exists(self, name: str) -> bool:
        """Always True."""
        return True

    def columns(self, service: str) -> Sequence[str]:
        """Always empty (unknown, not 'no columns')."""
        return ()


@dataclass(frozen=True)
class ValidationIssue:
    """One problem found by a validation layer, at a dotted spec path."""

    layer: int
    path: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """All issues of a validation run, in layer order."""

    issues: tuple[ValidationIssue, ...]
    warnings: tuple[ValidationIssue, ...] = ()

    @property
    def ok(self) -> bool:
        """True when no layer found an error (warnings do not count)."""
        return not self.issues


def validate_spec(
    spec: ForecastSpec,
    *,
    plugins: Mapping[str, type[Forecaster]],
    calendars: CalendarSource | None = None,
    features: FeatureCatalog | None = None,
    at: datetime | None = None,
    catalog: PluginCatalog | None = None,
    compute_profiles: Collection[str] | None = None,
) -> ValidationReport:
    """Run all four layers and collect every issue; later layers run even if earlier fail.

    Layer 1 builds the grid and resolves model lags through it (an unresolvable lag is an
    error, never a silent skip — issue I-4). Layer 2 checks params against the plugin's
    schema. Layer 3 cross-checks capabilities. Layer 4 checks feature references, only
    when a real catalog is provided. Grid-dependent checks are skipped when the grid
    cannot be built.

    A plugin that is not installed validates against the model image catalog when ``catalog`` is
    given (its params by JSON schema, which is weaker than the plugin's own pydantic model:
    custom validators run only in the runner). A ``model.image`` pin must be an active catalog
    image of the spec's plugin. ``compute_profiles``, when given, are the known
    ``model.compute`` names.

    Raises:
        ValueError: If ``at`` is naive.
    """
    moment = to_utc(at) if at is not None else DEFAULT_AT
    issues: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    grid = _layer1_grid(spec, calendars, moment, issues)
    _layer1_crons(spec, issues)
    _layer2_compute(spec, compute_profiles, issues)
    plugin = _layer2_params(spec, plugins, catalog, issues)
    if plugin is not None:
        _layer3_capabilities(spec, plugin, grid, features, moment, issues)
        _retrain_warnings(spec, plugin, warnings)
    if features is not None:
        _layer4_features(spec, features, issues)
    return ValidationReport(issues=tuple(issues), warnings=tuple(warnings))


def _layer1_crons(spec: ForecastSpec, issues: list[ValidationIssue]) -> None:
    """Cron syntax of run rules and retrain rules."""
    entries = [(f"time.runs[{i}].cron", r.cron) for i, r in enumerate(spec.time.runs)]
    entries += [(f"retrain[{i}].cron", r.cron) for i, r in enumerate(spec.retrain or [])]
    for path, expr in entries:
        if expr is None:
            continue
        try:
            parse_cron(expr)
        except CronError as exc:
            issues.append(ValidationIssue(1, path, str(exc)))


def _declares_incremental(plugin: PluginInfo) -> bool:
    if plugin.cls is None:
        return plugin.incremental
    return "incremental" in getattr(plugin.cls, "retrain_strategies", ("full",))


def _retrain_warnings(
    spec: ForecastSpec, plugin: PluginInfo, warnings: list[ValidationIssue]
) -> None:
    """Incremental rules on a full-only plugin fall back to full retraining (a warning)."""
    if _declares_incremental(plugin):
        return
    for i, rule in enumerate(spec.retrain or []):
        if rule.strategy == "incremental":
            warnings.append(
                ValidationIssue(
                    3,
                    f"retrain[{i}].strategy",
                    f"plugin {plugin.name} supports only full retraining; "
                    f"rule {rule.name!r} will run as a full retrain",
                )
            )


def _layer1_grid(
    spec: ForecastSpec,
    calendars: CalendarSource | None,
    at: datetime,
    issues: list[ValidationIssue],
) -> TimeGrid | None:
    try:
        grid = build_grid(spec.time.grid, spec.time.timezone, calendars)
    except (GridError, ValueError) as exc:
        issues.append(ValidationIssue(1, "time.grid", str(exc)))
        return None
    lags = _collect_lags(spec.model.params)
    if not lags:
        return grid
    anchor = _anchor_start(grid, at)
    if anchor is None:
        issues.append(
            ValidationIssue(1, "time.grid", f"no grid period at or before {at.isoformat()}")
        )
    else:
        for path, lag in lags:
            if resolve_lag(grid, anchor, lag) is None:
                issues.append(
                    ValidationIssue(
                        1,
                        path,
                        f"lag {_format_lag(lag)} is unresolvable on this grid/calendar "
                        f"at {anchor.isoformat()}",
                    )
                )
    needed = max_resolved_lag(grid, [lag for _, lag in lags], 0, at)
    window = spec.data.features.history_window
    if window < needed:
        issues.append(
            ValidationIssue(
                1,
                "data.features.history_window",
                f"history_window {window} must cover the resolved maximum lag {needed}",
            )
        )
    return grid


def _collect_lags(params: Mapping[str, Any]) -> list[tuple[str, Lag]]:
    """Declared lags with their spec paths; unparseable entries are layer 2's business."""
    out: list[tuple[str, Lag]] = []
    raw = params.get("lags")
    if isinstance(raw, list):
        for i, item in enumerate(raw):
            lag = _parse_lag(item)
            if lag is not None:
                out.append((f"model.params.lags[{i}]", lag))
    elif isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        # AR-style order: an int `lags` is itself a depth in periods.
        out.append(("model.params.lags", raw))
    season = _parse_lag(params.get("season_length"))
    if season is not None:
        out.append(("model.params.season_length", season))
    return out


def _parse_lag(value: Any) -> Lag | None:
    if value is None:
        return None
    try:
        return _LAG_ADAPTER.validate_python(value)
    except ValueError:
        return None


def _anchor_start(grid: TimeGrid, at: datetime) -> datetime | None:
    """Period start to resolve lags from: the period starting at ``at``, else the latest
    before it. Duration lags resolve against period starts, and ``at`` is usually
    mid-period, so resolving from the raw instant would report false failures."""
    hit = period_starting(grid, at)
    if hit is not None:
        return hit.start
    prior = previous_periods(grid, at + _MICROSECOND, 1)
    return prior[0].start if prior else None


def _format_lag(lag: Lag) -> str:
    if isinstance(lag, DurationLag):
        return f"{{'every': '{format_duration(lag.every)}'}}"
    return str(lag)


def _layer2_compute(
    spec: ForecastSpec, profiles: Collection[str] | None, issues: list[ValidationIssue]
) -> None:
    if profiles is not None and spec.model.compute not in profiles:
        issues.append(
            ValidationIssue(
                2,
                "model.compute",
                f"unknown compute profile {spec.model.compute!r}; known: {sorted(profiles)}",
            )
        )


def _layer2_params(
    spec: ForecastSpec,
    plugins: Mapping[str, type[Forecaster]],
    catalog: PluginCatalog | None,
    issues: list[ValidationIssue],
) -> PluginInfo | None:
    plugin = _find_plugin(spec, plugins, catalog, issues)
    if plugin is None:
        return None
    if plugin.cls is not None:
        try:
            plugin.cls.params_schema.model_validate(spec.model.params)
        except ValidationError as exc:
            issues.append(ValidationIssue(2, "model.params", str(exc)))
    else:
        _layer2_json_schema(spec, plugin, issues)
    return plugin


def _layer2_json_schema(
    spec: ForecastSpec, plugin: PluginInfo, issues: list[ValidationIssue]
) -> None:
    """Params of an image-provided plugin against the JSON schema its image reported."""
    import jsonschema

    validator = jsonschema.validators.validator_for(dict(plugin.params_schema))(
        dict(plugin.params_schema)
    )
    for error in sorted(validator.iter_errors(spec.model.params), key=lambda e: list(e.path)):
        where = ".".join(str(part) for part in error.path)
        path = f"model.params.{where}" if where else "model.params"
        issues.append(ValidationIssue(2, path, error.message))


def _find_plugin(
    spec: ForecastSpec,
    plugins: Mapping[str, type[Forecaster]],
    catalog: PluginCatalog | None,
    issues: list[ValidationIssue],
) -> PluginInfo | None:
    """The plugin the spec runs: its pinned image, else the installed class, else a catalog image.

    A problem found on the way is appended to ``issues``; None means nothing usable was found.
    """
    model = spec.model
    try:
        specifier = SpecifierSet(model.plugin_version)
    except InvalidSpecifier as exc:
        issues.append(
            ValidationIssue(
                2,
                "model.plugin_version",
                f"invalid version specifier {model.plugin_version!r}: {exc}",
            )
        )
        specifier = SpecifierSet()  # keep validating params and capabilities
    if model.image is not None:
        return _pinned_image(spec, specifier, catalog, issues)
    cls = plugins.get(model.plugin)
    if cls is not None and _satisfies(cls.version, specifier):
        return PluginInfo.from_class(cls)
    image = catalog.newest_image(model.plugin, str(specifier)) if catalog else None
    if image is not None:
        return image
    if cls is not None:
        issues.append(
            ValidationIssue(
                2,
                "model.plugin_version",
                f"plugin {cls.name!r} version {cls.version!r} does not satisfy "
                f"required range {model.plugin_version!r}",
            )
        )
        return PluginInfo.from_class(cls)
    known = sorted(set(plugins) | {i.name for i in catalog.images()} if catalog else plugins)
    issues.append(
        ValidationIssue(2, "model.plugin", f"unknown plugin {model.plugin!r}; installed: {known}")
    )
    return None


def _satisfies(version: str, specifier: SpecifierSet) -> bool:
    return version in specifier


def _pinned_image(
    spec: ForecastSpec,
    specifier: SpecifierSet,
    catalog: PluginCatalog | None,
    issues: list[ValidationIssue],
) -> PluginInfo | None:
    """The catalog image ``model.image`` pins, when it is active and fits the spec."""
    model = spec.model
    info = catalog.image(model.image) if catalog is not None and model.image else None
    if info is None:
        issues.append(
            ValidationIssue(
                2, "model.image", f"model image {model.image} is not an active catalog image"
            )
        )
        return None
    if info.name != model.plugin:
        issues.append(
            ValidationIssue(
                2,
                "model.image",
                f"image provides plugin {info.name!r}, the spec asks for {model.plugin!r}",
            )
        )
        return None
    if not _satisfies(info.version, specifier):
        issues.append(
            ValidationIssue(
                2,
                "model.plugin_version",
                f"plugin {info.name!r} version {info.version!r} in image {model.image} does not "
                f"satisfy required range {model.plugin_version!r}",
            )
        )
    return info


def _layer3_capabilities(
    spec: ForecastSpec,
    plugin: PluginInfo,
    grid: TimeGrid | None,
    features: FeatureCatalog | None,
    at: datetime,
    issues: list[ValidationIssue],
) -> None:
    caps = plugin.capabilities
    feats = spec.data.features
    total = spec.horizon.steps + spec.horizon.gap
    if feats.events is not None and not caps.future_covariates:
        issues.append(
            ValidationIssue(
                3, "data.features.events", f"plugin {plugin.name!r} cannot use future covariates"
            )
        )
    if feats.static and not caps.static_covariates:
        issues.append(
            ValidationIssue(
                3, "data.features.static", f"plugin {plugin.name!r} cannot use static covariates"
            )
        )
    if caps.max_horizon is not None and total > caps.max_horizon:
        issues.append(
            ValidationIssue(
                3,
                "horizon",
                f"steps + gap = {total} exceeds max_horizon {caps.max_horizon} "
                f"of plugin {plugin.name!r}",
            )
        )
    if caps.min_history > feats.history_window:
        issues.append(
            ValidationIssue(
                3,
                "data.features.history_window",
                f"history_window {feats.history_window} is below min_history "
                f"{caps.min_history} of plugin {plugin.name!r}",
            )
        )
    # Structural future-coverage check: the declared service must exist to be serveable
    # over steps 1..gap+H (a recursive model rolls through the gap too). Full Feast
    # coverage checks land in M7.
    if (
        feats.events is not None
        and features is not None
        and not features.service_exists(feats.feature_service)
    ):
        span = _future_span(grid, spec, at)
        where = f" ({span})" if span else ""
        issues.append(
            ValidationIssue(
                3,
                "data.features.feature_service",
                f"future covariates must be serveable for steps 1..{total}{where}; "
                f"feature service {feats.feature_service!r} not found in catalog",
            )
        )


def _future_span(grid: TimeGrid | None, spec: ForecastSpec, at: datetime) -> str:
    """The range future covariates must cover, from the grid; empty when unavailable."""
    if grid is None:
        return ""
    try:
        origin = last_complete(grid, at, spec.time.data_lag)
        span = target_periods(grid, origin.start, spec.horizon.steps + spec.horizon.gap)
    except ValueError:
        return ""
    return f"{span[0].start.isoformat()} .. {span[-1].end.isoformat()}"


def _layer4_features(
    spec: ForecastSpec, features: FeatureCatalog, issues: list[ValidationIssue]
) -> None:
    feats = spec.data.features
    refs = [
        ("data.features.feature_service", feats.feature_service),
        ("data.target.feature_view", spec.data.target.feature_view),
        ("data.features.history.feature_view", feats.history.feature_view),
        ("monitoring.actuals.feature_service", spec.monitoring.actuals.feature_service),
    ]
    if feats.events is not None:
        refs.append(("data.features.events.feature_view", feats.events.feature_view))
    for path, name in refs:
        if not features.service_exists(name):
            issues.append(
                ValidationIssue(4, path, f"feature reference {name!r} not found in catalog")
            )
    target = spec.data.target
    if features.service_exists(target.feature_view):
        cols = features.columns(target.feature_view)
        # An empty listing means the catalog cannot enumerate columns (permissive default).
        if cols and target.column not in cols:
            issues.append(
                ValidationIssue(
                    4,
                    "data.target.column",
                    f"column {target.column!r} not in {target.feature_view!r} "
                    f"(available: {list(cols)})",
                )
            )
