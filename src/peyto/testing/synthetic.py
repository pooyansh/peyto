"""Deterministic synthetic forecast inputs on any time grid."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pyarrow as pa

from peyto.contracts import TS_UTC, ForecastInputs
from peyto.testing.calendars import weekdays
from peyto.timegrid import CalendarGrid, TimeGrid, last_complete, target_periods
from peyto.timegrid.period import next_periods, previous_periods

__all__ = ["default_grid", "history_table", "make_inputs"]

_CYCLE = 5
_PATTERN = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
_NOISE_SCALE = 0.1
_LEVEL_STEP = 10.0
_DEFAULT_AT = datetime(2026, 12, 8, 12, tzinfo=UTC)
_FIRST_DAY = date(2026, 6, 1)
_LAST_DAY = date(2027, 6, 30)


def default_grid(*, first: date = _FIRST_DAY) -> CalendarGrid:
    """Daily grid over weekdays ``first``..2027-06-30 in America/Toronto.

    Args:
        first: Earliest possible listed day; defaults to 2026-06-01. Pass an earlier date
            when more history before the origin is needed.
    """
    return CalendarGrid(weekdays(first, _LAST_DAY), "America/Toronto")


def history_table(
    series_ids: Sequence[str] | pa.Array[Any] | np.ndarray[Any, Any],
    ds: Sequence[datetime] | pa.Array[Any] | np.ndarray[Any, Any],
    y: Sequence[float] | pa.Array[Any] | np.ndarray[Any, Any],
    **extra_columns: Any,
) -> pa.Table:
    """Build a history table with string ``series_id``, UTC ``ds`` and float ``y`` columns.

    Args:
        series_ids: Series id per row.
        ds: Timestamp per row (tz-aware datetimes or numpy datetime64).
        y: Target value per row.
        **extra_columns: Additional columns, converted with ``pa.array``.
    """
    columns: dict[str, pa.Array[Any]] = {
        "series_id": pa.array(series_ids, pa.string()),
        "ds": pa.array(ds, TS_UTC),
        "y": pa.array(y, pa.float64()),
    }
    columns.update({name: pa.array(values) for name, values in extra_columns.items()})
    return pa.table(columns)


def make_inputs(
    grid: TimeGrid | None = None,
    *,
    n_series: int = 3,
    n_periods: int = 60,
    horizon: int = 5,
    gap: int = 0,
    at: datetime | None = None,
    data_lag: timedelta = timedelta(0),
    seed: int = 0,
    zero: bool = False,
    extra_covariate: bool = False,
    future_columns: Sequence[str] = (),
) -> ForecastInputs:
    """Build ``ForecastInputs`` with a seasonal-plus-noise history on ``grid``.

    Args:
        grid: Time grid; defaults to :func:`default_grid`.
        n_series: Number of series, named ``s0``..``s{n-1}``.
        n_periods: History length per series, ending at the origin.
        horizon: Number of target periods.
        gap: Periods skipped between origin and the first target.
        at: Wall-clock instant used to find the origin; defaults to 2026-12-08 12:00 UTC.
        data_lag: Delay before a period's data is available.
        seed: Seed for the noise.
        zero: Make ``y`` all zeros.
        extra_covariate: Add an undeclared random float column ``x_undeclared``.
        future_columns: Names of future covariate columns. When non-empty, ``future`` is a
            frame keyed by ``(series_id, h)`` covering steps ``1..gap+horizon`` (gap steps
            included) with the period start ``ds`` of each step and deterministic values that
            depend only on series, step and column, never on ``seed`` or ``n_periods``.

    Raises:
        ValueError: If the grid has fewer than ``n_periods`` periods up to the origin.
    """
    grid = grid if grid is not None else default_grid()
    origin = last_complete(grid, at if at is not None else _DEFAULT_AT, data_lag)
    earlier = previous_periods(grid, origin.start, n_periods - 1) if n_periods > 1 else ()
    if earlier is None:
        raise ValueError(f"grid has fewer than {n_periods} periods up to the origin")
    periods = (*earlier, origin)

    rng = np.random.default_rng(seed)
    n_rows = n_series * n_periods
    position = np.tile(np.arange(n_periods), n_series)
    levels = np.repeat(np.arange(n_series) * _LEVEL_STEP + _LEVEL_STEP, n_periods)
    noise = rng.normal(0.0, _NOISE_SCALE, n_rows)
    y = np.zeros(n_rows) if zero else levels + _PATTERN[position % _CYCLE] + noise

    ds = [p.start for p in periods] * n_series
    series_ids = np.repeat([f"s{i}" for i in range(n_series)], n_periods)
    extra = {"x_undeclared": rng.normal(size=n_rows)} if extra_covariate else {}

    targets = target_periods(grid, origin.start, horizon, gap)
    return ForecastInputs(
        history=history_table(series_ids, ds, y, **extra),
        origin=origin.start,
        targets=tuple(p.start for p in targets),
        steps_ahead=tuple(range(gap + 1, gap + horizon + 1)),
        tz=grid.tz.key,
        future=_future_table(grid, origin.start, n_series, gap + horizon, future_columns),
    )


def _future_table(
    grid: TimeGrid, origin: datetime, n_series: int, n_steps: int, columns: Sequence[str]
) -> pa.Table | None:
    """Future frame ``(series_id, h, ds, *columns)`` for steps ``1..n_steps``, or None."""
    if not columns:
        return None
    starts = [p.start for p in next_periods(grid, origin, n_steps)]
    steps = np.arange(1, n_steps + 1)
    data: dict[str, pa.Array[Any]] = {
        "series_id": pa.array(np.repeat([f"s{i}" for i in range(n_series)], n_steps), pa.string()),
        "h": pa.array(np.tile(steps, n_series), pa.int32()),
        "ds": pa.array(starts * n_series, TS_UTC),
    }
    series_index = np.repeat(np.arange(n_series), n_steps)
    for j, name in enumerate(columns):
        data[name] = pa.array(np.sin(0.7 * np.tile(steps, n_series) + series_index + 1.3 * j))
    return pa.table(data)
