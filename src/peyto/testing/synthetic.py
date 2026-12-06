"""Deterministic synthetic forecast inputs on any time grid."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pyarrow as pa

from peyto.contracts import ForecastInputs
from peyto.timegrid import CalendarGrid, TimeGrid, last_complete, target_periods
from peyto.timegrid.period import previous_periods

__all__ = ["default_grid", "make_inputs"]

_CYCLE = 5
_PATTERN = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
_NOISE_SCALE = 0.1
_LEVEL_STEP = 10.0
_DEFAULT_AT = datetime(2026, 12, 8, 12, tzinfo=UTC)
_FIRST_DAY = date(2026, 6, 1)
_LAST_DAY = date(2027, 6, 30)
_WEEKDAY_LIMIT = 5


def default_grid(*, first: date = _FIRST_DAY) -> CalendarGrid:
    """Daily grid over weekdays ``first``..2027-06-30 in America/Toronto.

    Args:
        first: Earliest possible listed day; defaults to 2026-06-01. Pass an earlier date
            when more history before the origin is needed.
    """
    n_days = (_LAST_DAY - first).days + 1
    days = (first + timedelta(days=i) for i in range(n_days))
    return CalendarGrid([d for d in days if d.weekday() < _WEEKDAY_LIMIT], "America/Toronto")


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
    columns: dict[str, pa.Array[Any]] = {
        "series_id": pa.array(
            np.repeat([f"s{i}" for i in range(n_series)], n_periods), pa.string()
        ),
        "ds": pa.array(ds, pa.timestamp("us", tz="UTC")),
        "y": pa.array(y, pa.float64()),
    }
    if extra_covariate:
        columns["x_undeclared"] = pa.array(rng.normal(size=n_rows), pa.float64())

    targets = target_periods(grid, origin.start, horizon, gap)
    return ForecastInputs(
        history=pa.table(columns),
        origin=origin.start,
        targets=tuple(p.start for p in targets),
        steps_ahead=tuple(range(gap + 1, gap + horizon + 1)),
        tz=grid.tz.key,
    )
