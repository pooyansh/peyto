"""CMP-1 registration gate: behavioural checks every model plugin must pass.

Plugins are instantiated with no arguments (default params), so every plugin must be
constructible and usable with defaults. Synthetic inputs are sized from the plugin's
declared capabilities (min_history, max_lag, max_horizon) so a correct plugin is never
failed for inputs it never claimed to support. A plugin declaring ``future_covariates``
also gets a synthetic future frame for the columns in its ``future_columns`` class
attribute (see ``RecursiveForecaster``), covering steps ``1..gap+H``.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from peyto.contracts import (
    Capabilities,
    Forecaster,
    ForecastInputs,
    InsufficientHistoryError,
    output_schema,
    value_columns,
)
from peyto.testing import default_grid, make_inputs
from peyto.timegrid import CalendarGrid, FixedGrid

__all__ = ["CHECK_NAMES", "ConformanceError", "ConformanceReport", "run_conformance"]

_QUANTILES = (0.1, 0.5, 0.9)
_VALUE_COLUMNS = value_columns(_QUANTILES)
_QUANTILE_COLUMNS = _VALUE_COLUMNS[1:]
_GAPS = (0, 2)
_N_SERIES = 3
_MIN_PERIODS = 60
_HORIZON = 5
# Day of make_inputs' default ``at``; the daily origin is at most one day earlier.
_AT_DAY = date(2026, 12, 8)
_FIXED_AT = datetime(2026, 12, 8, 10, 23, tzinfo=UTC)
_FIXED_LAG = timedelta(minutes=2)
_RTOL = 1e-6  # Non-deterministic tolerance
_ATOL = 0
_DETERMINISTIC_RTOL = 1e-9
_DETERMINISTIC_ATOL = 1e-12


def _instantiate_plugin(plugin_cls: type[Forecaster]) -> Forecaster:
    """Build a plugin instance for conformance checks.

    Uses the optional ``conformance_instance`` classmethod hook if present; otherwise
    falls back to ``plugin_cls()``. This allows plugins that need config or pretrained
    weights at init to pass the gate without making it depend on the network.
    """
    from typing import cast

    hook = getattr(plugin_cls, "conformance_instance", None)
    if hook is not None:
        return cast(Forecaster, hook())
    return plugin_cls()


class ConformanceError(Exception):
    """A conformance check failed; the message says how."""


@dataclass(frozen=True)
class ConformanceReport:
    """Outcome of running all checks against one plugin.

    ``skipped`` maps checks that were not run because a prerequisite check failed to the reason.
    """

    plugin: str
    passed: tuple[str, ...]
    failed: Mapping[str, str]
    skipped: Mapping[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True if no check failed (a skipped check implies a failed prerequisite)."""
        return not self.failed


def _sized_periods(caps: Capabilities) -> int:
    return max(_MIN_PERIODS, caps.min_history, caps.max_lag or 0)


def _sized_horizon(caps: Capabilities, gap: int) -> int:
    # max_horizon counts grid periods including the gap; keep at least one target.
    if caps.max_horizon is None:
        return _HORIZON
    return max(1, min(_HORIZON, caps.max_horizon - gap))


def _daily_grid(n_periods: int) -> CalendarGrid:
    # Two calendar days per period plus a week of slack guarantees enough listed
    # weekdays before the default origin for any sized history.
    return default_grid(first=_AT_DAY - timedelta(days=2 * n_periods + 7))


_KINDS = ("daily", "10min")


def _build(
    kind: str,
    history: int,
    *,
    horizon: int,
    gap: int,
    zero: bool = False,
    extra_covariate: bool = False,
    future_columns: Sequence[str] = (),
) -> ForecastInputs:
    """Synthetic inputs on the ``kind`` grid; same ``history`` gives the same origin and data."""
    if kind == "daily":
        return make_inputs(
            _daily_grid(history),
            n_series=_N_SERIES,
            n_periods=history,
            horizon=horizon,
            gap=gap,
            zero=zero,
            extra_covariate=extra_covariate,
            future_columns=future_columns,
        )
    return make_inputs(
        FixedGrid(timedelta(minutes=10), "UTC"),
        n_series=_N_SERIES,
        n_periods=history,
        horizon=horizon,
        gap=gap,
        at=_FIXED_AT,
        data_lag=_FIXED_LAG,
        zero=zero,
        extra_covariate=extra_covariate,
        future_columns=future_columns,
    )


def _declared_future_columns(caps: Capabilities, plugin_cls: type[Forecaster]) -> tuple[str, ...]:
    """Future columns the plugin reads: its ``future_columns`` class attribute, if declared."""
    if not caps.future_covariates:
        return ()
    return tuple(getattr(plugin_cls, "future_columns", ()))


def _variants(
    plugin_cls: type[Forecaster],
    *,
    n_periods: int | None = None,
    zero: bool = False,
    extra_covariate: bool = False,
) -> list[tuple[str, ForecastInputs]]:
    caps = plugin_cls.capabilities
    history = n_periods if n_periods is not None else _sized_periods(caps)
    future_columns = _declared_future_columns(caps, plugin_cls)
    return [
        (
            f"{kind}/gap={gap}",
            _build(
                kind,
                history,
                horizon=_sized_horizon(caps, gap),
                gap=gap,
                zero=zero,
                extra_covariate=extra_covariate,
                future_columns=future_columns,
            ),
        )
        for gap in _GAPS
        for kind in _KINDS
    ]


def _fit_predict(plugin_cls: type[Forecaster], inputs: ForecastInputs) -> pa.Table:
    model = _instantiate_plugin(plugin_cls).fit(inputs, seed=0)
    return model.predict(inputs, quantiles=_QUANTILES).table


@dataclass
class _Fixture:
    """Input variants for one plugin, built once, with one lazily fitted baseline each."""

    plugin_cls: type[Forecaster]
    variants: list[tuple[str, ForecastInputs]] = field(init=False)
    _baselines: dict[int, tuple[Forecaster, pa.Table]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.variants = _variants(self.plugin_cls)

    def baseline(self, index: int) -> tuple[Forecaster, pa.Table]:
        """Seeded fit on variant ``index`` and its quantile forecast (computed once)."""
        if index not in self._baselines:
            inputs = self.variants[index][1]
            model = _instantiate_plugin(self.plugin_cls).fit(inputs, seed=0)
            self._baselines[index] = (model, model.predict(inputs, quantiles=_QUANTILES).table)
        return self._baselines[index]


def _tables_close(a: pa.Table, b: pa.Table, *, tight: bool) -> bool:
    """Compare two forecast tables with appropriate tolerance.

    Uses ``tight=True`` for deterministic plugins (rtol=1e-9, atol=1e-12) to tolerate
    ulp-level jitter. Uses ``tight=False`` for non-deterministic plugins (rtol=1e-6, atol=0)
    to allow larger numerical differences from save/load or other operations.

    Non-float columns (``series_id``, ``origin``, ``ds``, ``h``) are compared with exact equality.
    """
    if not a.schema.equals(b.schema) or a.num_rows != b.num_rows:
        return False
    others = [n for n in a.column_names if n not in _VALUE_COLUMNS]
    same_keys = bool(a.select(others).equals(b.select(others)))
    rtol = _DETERMINISTIC_RTOL if tight else _RTOL
    atol = _DETERMINISTIC_ATOL if tight else _ATOL
    return same_keys and all(
        np.allclose(np.asarray(a[c]), np.asarray(b[c]), rtol=rtol, atol=atol, equal_nan=True)
        for c in _VALUE_COLUMNS
    )


@dataclass(frozen=True)
class _Check:
    name: str
    run: Callable[[type[Forecaster], _Fixture | None], None]
    requires: tuple[str, ...]


_REGISTRY: list[_Check] = []


def _check(
    name: str, requires: tuple[str, ...] = ()
) -> Callable[[Callable[[type[Forecaster], _Fixture | None], None]], Callable[..., None]]:
    """Register a check under ``name``; prerequisites must be registered before it."""

    def register(
        fn: Callable[[type[Forecaster], _Fixture | None], None],
    ) -> Callable[..., None]:
        known = {c.name for c in _REGISTRY}
        if not set(requires) <= known:
            raise ValueError(f"check {name!r} requires unregistered checks {requires}")
        _REGISTRY.append(_Check(name, fn, requires))
        return fn

    return register


@_check("output_shape")
def check_output_shape(plugin_cls: type[Forecaster], fixture: _Fixture | None = None) -> None:
    """Row count, schema, ds/h alignment and non-NaN mean."""
    fixture = fixture or _Fixture(plugin_cls)
    for i, (label, inputs) in enumerate(fixture.variants):
        table = fixture.baseline(i)[1]
        n_series = len(set(inputs.history["series_id"].to_pylist()))
        if table.num_rows != n_series * inputs.horizon:
            raise ConformanceError(
                f"[{label}] {table.num_rows} rows, expected {n_series * inputs.horizon}"
            )
        if not table.schema.equals(output_schema(_QUANTILES)):
            raise ConformanceError(f"[{label}] schema mismatch:\n{table.schema}")
        rows = table.to_pydict()
        for sid in set(rows["series_id"]):
            idx = [j for j, s in enumerate(rows["series_id"]) if s == sid]
            if [rows["ds"][j] for j in idx] != list(inputs.targets):
                raise ConformanceError(f"[{label}] ds of {sid!r} differs from targets")
            if [rows["h"][j] for j in idx] != list(inputs.steps_ahead):
                raise ConformanceError(f"[{label}] h of {sid!r} differs from steps_ahead")
        if np.isnan(np.asarray(table["mean"])).any():
            raise ConformanceError(f"[{label}] NaN in mean")


@_check("quantiles_monotone")
def check_quantiles_monotone(plugin_cls: type[Forecaster], fixture: _Fixture | None = None) -> None:
    """Quantile columns are non-decreasing in quantile level on every row."""
    fixture = fixture or _Fixture(plugin_cls)
    for i, (label, _) in enumerate(fixture.variants):
        table = fixture.baseline(i)[1]
        values = np.column_stack([np.asarray(table[c]) for c in _QUANTILE_COLUMNS])
        if not (np.diff(values, axis=1) >= 0).all():
            raise ConformanceError(f"[{label}] quantiles cross")


@_check("deterministic")
def check_deterministic(plugin_cls: type[Forecaster], fixture: _Fixture | None = None) -> None:
    """A second fresh seeded run agrees with the baseline, if the plugin declares determinism.

    Uses tolerance (``_tables_close``) rather than bitwise equality so that deterministic
    plugins whose BLAS/threading varies in the last ulp do not fail the gate.
    """
    if not plugin_cls.capabilities.deterministic:
        return
    fixture = fixture or _Fixture(plugin_cls)
    for i, (label, inputs) in enumerate(fixture.variants):
        if not _tables_close(_fit_predict(plugin_cls, inputs), fixture.baseline(i)[1], tight=True):
            raise ConformanceError(f"[{label}] seeded runs differ")


@_check("roundtrip", requires=("deterministic",))
def check_roundtrip(plugin_cls: type[Forecaster], fixture: _Fixture | None = None) -> None:
    """Predictions survive save/load."""
    fixture = fixture or _Fixture(plugin_cls)
    for label, inputs in fixture.variants:
        # A fresh model: save() may have side effects the shared baseline must not see.
        model = _instantiate_plugin(plugin_cls).fit(inputs, seed=0)
        before = model.predict(inputs, quantiles=_QUANTILES).table
        with tempfile.TemporaryDirectory() as tmp:
            restored = plugin_cls.load(tmp, model.save(tmp))
            after = restored.predict(inputs, quantiles=_QUANTILES).table
        if not _tables_close(before, after, tight=plugin_cls.capabilities.deterministic):
            raise ConformanceError(f"[{label}] predictions changed after load")


@_check("undeclared_covariates_ignored", requires=("deterministic",))
def check_undeclared_covariates_ignored(
    plugin_cls: type[Forecaster], fixture: _Fixture | None = None
) -> None:
    """Extra columns must not change forecasts unless past covariates are declared."""
    if plugin_cls.capabilities.past_covariates:
        return
    fixture = fixture or _Fixture(plugin_cls)
    with_extra = _variants(plugin_cls, extra_covariate=True)
    for i, (label, extra) in enumerate(with_extra):
        model, base = fixture.baseline(i)
        if not _tables_close(
            base,
            model.predict(extra, quantiles=_QUANTILES).table,
            tight=plugin_cls.capabilities.deterministic,
        ):
            raise ConformanceError(f"[{label}] predict changed with extra column")
        # Fit-time noise of a non-deterministic plugin would make this comparison flaky.
        if not plugin_cls.capabilities.deterministic:
            continue
        if not _tables_close(base, _fit_predict(plugin_cls, extra), tight=True):
            raise ConformanceError(f"[{label}] fit on extra column changed forecast")


@_check("gap_consistency", requires=("deterministic",))
def check_gap_consistency(plugin_cls: type[Forecaster], fixture: _Fixture | None = None) -> None:
    """A forecast with a gap equals the matching tail of the same forecast without one.

    The gap is rolled through, not published: for the same origin and history, steps
    ``gap+1..gap+H`` must be identical whether they were requested with a gap or as the
    tail of a no-gap forecast (means and quantiles). Uses tolerance (``_tables_close``)
    so that deterministic plugins whose BLAS/threading varies in the last ulp do not
    fail the gate.
    """
    fixture = fixture or _Fixture(plugin_cls)
    caps = plugin_cls.capabilities
    history = _sized_periods(caps)
    for i, (label, inputs) in enumerate(fixture.variants):
        gap = inputs.steps_ahead[0] - 1
        if gap == 0:
            continue
        kind = label.split("/")[0]
        # Sized so gap + H stays within max_horizon, exactly like the gap variant itself.
        no_gap = _build(
            kind,
            history,
            horizon=gap + inputs.horizon,
            gap=0,
            future_columns=_declared_future_columns(caps, plugin_cls),
        )
        model, with_gap = fixture.baseline(i)
        full = model.predict(no_gap, quantiles=_QUANTILES).table
        tail = full.filter(pc.greater(full["h"], pa.scalar(gap, pa.int32())))
        if not _tables_close(tail, with_gap, tight=plugin_cls.capabilities.deterministic):
            raise ConformanceError(f"[{label}] gap forecast differs from tail of no-gap forecast")


@_check("edge_cases")
def check_edge_cases(plugin_cls: type[Forecaster], fixture: _Fixture | None = None) -> None:
    """All-zero series and single-row histories are handled gracefully."""
    for label, inputs in _variants(plugin_cls, zero=True):
        table = _fit_predict(plugin_cls, inputs)
        if not all(np.isfinite(np.asarray(table[c])).all() for c in _VALUE_COLUMNS):
            raise ConformanceError(f"[{label}] non-finite output for all-zero series")
    for label, inputs in _variants(plugin_cls, n_periods=1):
        try:
            table = _fit_predict(plugin_cls, inputs)
        except InsufficientHistoryError:
            continue
        if not all(np.isfinite(np.asarray(table[c])).all() for c in _VALUE_COLUMNS):
            raise ConformanceError(f"[{label}] non-finite output for one-row history")


CHECK_NAMES: tuple[str, ...] = tuple(c.name for c in _REGISTRY)


def run_conformance(plugin_cls: type[Forecaster]) -> ConformanceReport:
    """Run all checks; failures and unexpected exceptions are reported, not raised.

    A check whose prerequisite failed (or was skipped) is recorded as skipped.
    """
    try:
        fixture = _Fixture(plugin_cls)
    except Exception as exc:
        message = f"unexpected {type(exc).__name__}: {exc}"
        name = getattr(plugin_cls, "name", plugin_cls.__name__)
        return ConformanceReport(name, (), {c.name: message for c in _REGISTRY})
    passed: list[str] = []
    failed: dict[str, str] = {}
    skipped: dict[str, str] = {}
    for check in _REGISTRY:
        unmet = next((r for r in check.requires if r in failed or r in skipped), None)
        if unmet is not None:
            skipped[check.name] = f"prerequisite failed: {unmet}"
            continue
        try:
            check.run(plugin_cls, fixture)
        except ConformanceError as exc:
            failed[check.name] = str(exc)
        except Exception as exc:
            failed[check.name] = f"unexpected {type(exc).__name__}: {exc}"
        else:
            passed.append(check.name)
    return ConformanceReport(plugin_cls.name, tuple(passed), failed, skipped)
