"""The four validation layers: structure/grid, plugin params, capabilities, feature refs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from pydantic import TypeAdapter, ValidationError

from peyto.contracts import Forecaster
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
) -> ValidationReport:
    """Run all four layers and collect every issue; later layers run even if earlier fail.

    Layer 1 builds the grid and resolves model lags through it (an unresolvable lag is an
    error, never a silent skip — issue I-4). Layer 2 checks params against the plugin's
    schema. Layer 3 cross-checks capabilities. Layer 4 checks feature references, only
    when a real catalog is provided. Grid-dependent checks are skipped when the grid
    cannot be built.

    Raises:
        ValueError: If ``at`` is naive.
    """
    moment = to_utc(at) if at is not None else DEFAULT_AT
    issues: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    grid = _layer1_grid(spec, calendars, moment, issues)
    _layer1_crons(spec, issues)
    plugin = _layer2_params(spec, plugins, issues)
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


def _retrain_warnings(
    spec: ForecastSpec, plugin: type[Forecaster], warnings: list[ValidationIssue]
) -> None:
    """Incremental rules on a full-only plugin fall back to full retraining (a warning)."""
    strategies = getattr(plugin, "retrain_strategies", ("full",))
    if "incremental" in strategies:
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


def _layer2_params(
    spec: ForecastSpec,
    plugins: Mapping[str, type[Forecaster]],
    issues: list[ValidationIssue],
) -> type[Forecaster] | None:
    plugin = plugins.get(spec.model.plugin)
    if plugin is None:
        issues.append(
            ValidationIssue(
                2,
                "model.plugin",
                f"unknown plugin {spec.model.plugin!r}; installed: {sorted(plugins)}",
            )
        )
        return None
    _layer2_plugin_version(spec, plugin, issues)
    try:
        plugin.params_schema.model_validate(spec.model.params)
    except ValidationError as exc:
        issues.append(ValidationIssue(2, "model.params", str(exc)))
    return plugin


def _layer2_plugin_version(
    spec: ForecastSpec,
    plugin: type[Forecaster],
    issues: list[ValidationIssue],
) -> None:
    """Check that the plugin's version satisfies the spec's plugin_version range."""
    specifier_str = spec.model.plugin_version
    plugin_version = plugin.version

    try:
        specifier = SpecifierSet(specifier_str)
    except InvalidSpecifier as exc:
        issues.append(
            ValidationIssue(
                2,
                "model.plugin_version",
                f"invalid version specifier {specifier_str!r}: {exc}",
            )
        )
        return

    if plugin_version not in specifier:
        issues.append(
            ValidationIssue(
                2,
                "model.plugin_version",
                f"plugin {plugin.name!r} version {plugin_version!r} does not satisfy "
                f"required range {specifier_str!r}",
            )
        )


def _layer3_capabilities(
    spec: ForecastSpec,
    plugin: type[Forecaster],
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
