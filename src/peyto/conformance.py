"""CMP-1 registration gate: behavioural checks every model plugin must pass.

Plugins are instantiated with no arguments (default params), so every plugin must be
constructible and usable with defaults. Synthetic inputs are sized from the plugin's
declared capabilities (min_history, max_lag, max_horizon) so a correct plugin is never
failed for inputs it never claimed to support.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pyarrow as pa

from peyto.contracts import (
    Capabilities,
    Forecaster,
    ForecastInputs,
    InsufficientHistoryError,
    output_schema,
)
from peyto.testing import default_grid, make_inputs
from peyto.timegrid import CalendarGrid, FixedGrid

__all__ = ["ConformanceError", "ConformanceReport", "run_conformance"]

_QUANTILES = (0.1, 0.5, 0.9)
_GAPS = (0, 2)
_N_SERIES = 3
_MIN_PERIODS = 60
_HORIZON = 5
# Day of make_inputs' default ``at``; the daily origin is at most one day earlier.
_AT_DAY = date(2026, 12, 8)
_FIXED_AT = datetime(2026, 12, 8, 10, 23, tzinfo=UTC)
_FIXED_LAG = timedelta(minutes=2)
_RTOL = 1e-6


class ConformanceError(Exception):
    """A conformance check failed."""

    def __init__(self, check: str, detail: str) -> None:
        super().__init__(f"{check}: {detail}")
        self.check = check
        self.detail = detail


@dataclass(frozen=True)
class ConformanceReport:
    """Outcome of running all checks against one plugin."""

    plugin: str
    passed: tuple[str, ...]
    failed: Mapping[str, str]

    @property
    def ok(self) -> bool:
        """True if no check failed."""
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


def _variants(
    plugin_cls: type[Forecaster],
    *,
    n_periods: int | None = None,
    zero: bool = False,
    extra_covariate: bool = False,
) -> list[tuple[str, ForecastInputs]]:
    caps = plugin_cls.capabilities
    history = n_periods if n_periods is not None else _sized_periods(caps)
    out: list[tuple[str, ForecastInputs]] = []
    for gap in _GAPS:
        horizon = _sized_horizon(caps, gap)
        out.append(
            (
                f"daily/gap={gap}",
                make_inputs(
                    _daily_grid(history),
                    n_series=_N_SERIES,
                    n_periods=history,
                    horizon=horizon,
                    gap=gap,
                    zero=zero,
                    extra_covariate=extra_covariate,
                ),
            )
        )
        out.append(
            (
                f"10min/gap={gap}",
                make_inputs(
                    FixedGrid(timedelta(minutes=10), "UTC"),
                    n_series=_N_SERIES,
                    n_periods=history,
                    horizon=horizon,
                    gap=gap,
                    at=_FIXED_AT,
                    data_lag=_FIXED_LAG,
                    zero=zero,
                    extra_covariate=extra_covariate,
                ),
            )
        )
    return out


def _fit_predict(plugin_cls: type[Forecaster], inputs: ForecastInputs) -> pa.Table:
    return plugin_cls().fit(inputs, seed=0).predict(inputs, quantiles=_QUANTILES).table


def _value_columns(table: pa.Table) -> list[str]:
    return [n for n in table.column_names if n == "mean" or n.startswith("q")]


def _tables_close(a: pa.Table, b: pa.Table, *, exact: bool) -> bool:
    if exact:
        return bool(a.equals(b))
    if not a.schema.equals(b.schema) or a.num_rows != b.num_rows:
        return False
    cols = _value_columns(a)
    others = [n for n in a.column_names if n not in cols]
    same_keys = bool(a.select(others).equals(b.select(others)))
    return same_keys and all(
        np.allclose(np.asarray(a[c]), np.asarray(b[c]), rtol=_RTOL, equal_nan=True) for c in cols
    )


def check_output_shape(plugin_cls: type[Forecaster]) -> None:
    """Row count, schema, ds/h alignment and non-NaN mean."""
    name = "output_shape"
    for label, inputs in _variants(plugin_cls):
        table = _fit_predict(plugin_cls, inputs)
        n_series = len(set(inputs.history["series_id"].to_pylist()))
        if table.num_rows != n_series * inputs.horizon:
            raise ConformanceError(
                name, f"[{label}] {table.num_rows} rows, expected {n_series * inputs.horizon}"
            )
        if not table.schema.equals(output_schema(_QUANTILES)):
            raise ConformanceError(name, f"[{label}] schema mismatch:\n{table.schema}")
        rows = table.to_pydict()
        for sid in set(rows["series_id"]):
            idx = [i for i, s in enumerate(rows["series_id"]) if s == sid]
            if [rows["ds"][i] for i in idx] != list(inputs.targets):
                raise ConformanceError(name, f"[{label}] ds of {sid!r} differs from targets")
            if [rows["h"][i] for i in idx] != list(inputs.steps_ahead):
                raise ConformanceError(name, f"[{label}] h of {sid!r} differs from steps_ahead")
        if np.isnan(np.asarray(table["mean"])).any():
            raise ConformanceError(name, f"[{label}] NaN in mean")


def check_quantiles_monotone(plugin_cls: type[Forecaster]) -> None:
    """q10 <= q50 <= q90 on every row."""
    for label, inputs in _variants(plugin_cls):
        table = _fit_predict(plugin_cls, inputs)
        q10, q50, q90 = (np.asarray(table[c]) for c in ("q10", "q50", "q90"))
        if not ((q10 <= q50) & (q50 <= q90)).all():
            raise ConformanceError("quantiles_monotone", f"[{label}] quantiles cross")


def check_roundtrip(plugin_cls: type[Forecaster]) -> None:
    """Predictions survive save/load."""
    exact = plugin_cls.capabilities.deterministic
    for label, inputs in _variants(plugin_cls):
        model = plugin_cls().fit(inputs, seed=0)
        before = model.predict(inputs, quantiles=_QUANTILES).table
        with tempfile.TemporaryDirectory() as tmp:
            manifest = model.save(tmp)
            restored = plugin_cls.load(tmp, manifest)
            after = restored.predict(inputs, quantiles=_QUANTILES).table
        if not _tables_close(before, after, exact=exact):
            raise ConformanceError("roundtrip", f"[{label}] predictions changed after load")


def check_deterministic(plugin_cls: type[Forecaster]) -> None:
    """Two fresh seeded runs agree, if the plugin declares determinism."""
    if not plugin_cls.capabilities.deterministic:
        return
    for label, inputs in _variants(plugin_cls):
        if not _fit_predict(plugin_cls, inputs).equals(_fit_predict(plugin_cls, inputs)):
            raise ConformanceError("deterministic", f"[{label}] seeded runs differ")


def check_undeclared_covariates_ignored(plugin_cls: type[Forecaster]) -> None:
    """Extra columns must not change forecasts unless past covariates are declared.

    The same fitted instance must predict identically with and without the extra column. If
    two fresh fits on plain inputs already agree, a fresh fit on the extra-column inputs must
    agree too (otherwise a fit-time difference cannot be attributed to the covariate).
    """
    if plugin_cls.capabilities.past_covariates:
        return
    name = "undeclared_covariates_ignored"
    for (label, plain), (_, extra) in zip(
        _variants(plugin_cls), _variants(plugin_cls, extra_covariate=True), strict=True
    ):
        model = plugin_cls().fit(plain, seed=0)
        base = model.predict(plain, quantiles=_QUANTILES).table
        if not _tables_close(base, model.predict(extra, quantiles=_QUANTILES).table, exact=False):
            raise ConformanceError(name, f"[{label}] predict changed with extra column")
        if _tables_close(base, _fit_predict(plugin_cls, plain), exact=False) and not _tables_close(
            base, _fit_predict(plugin_cls, extra), exact=False
        ):
            raise ConformanceError(name, f"[{label}] fit on extra column changed forecast")


def check_edge_cases(plugin_cls: type[Forecaster]) -> None:
    """All-zero series and single-row histories are handled gracefully."""
    name = "edge_cases"
    for label, inputs in _variants(plugin_cls, zero=True):
        table = _fit_predict(plugin_cls, inputs)
        if not all(np.isfinite(np.asarray(table[c])).all() for c in _value_columns(table)):
            raise ConformanceError(name, f"[{label}] non-finite output for all-zero series")
    for label, inputs in _variants(plugin_cls, n_periods=1):
        try:
            table = _fit_predict(plugin_cls, inputs)
        except InsufficientHistoryError:
            continue
        if not all(np.isfinite(np.asarray(table[c])).all() for c in _value_columns(table)):
            raise ConformanceError(name, f"[{label}] non-finite output for one-row history")


_CHECKS: tuple[tuple[str, Callable[[type[Forecaster]], None]], ...] = (
    ("output_shape", check_output_shape),
    ("quantiles_monotone", check_quantiles_monotone),
    ("roundtrip", check_roundtrip),
    ("deterministic", check_deterministic),
    ("undeclared_covariates_ignored", check_undeclared_covariates_ignored),
    ("edge_cases", check_edge_cases),
)


def run_conformance(plugin_cls: type[Forecaster]) -> ConformanceReport:
    """Run all six checks; check failures and unexpected exceptions are reported, not raised."""
    passed: list[str] = []
    failed: dict[str, str] = {}
    for name, check in _CHECKS:
        try:
            check(plugin_cls)
        except ConformanceError as exc:
            failed[name] = exc.detail
        except Exception as exc:
            failed[name] = f"unexpected {type(exc).__name__}: {exc}"
        else:
            passed.append(name)
    return ConformanceReport(plugin_cls.name, tuple(passed), failed)
