"""Build ``ForecastInputs`` from a feature source and derive backtest origins."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from peyto.contracts import TS_UTC, ForecastInputs
from peyto.features import FeatureSource
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, previous_periods, target_periods, to_utc

__all__ = ["StaleHistory", "backtest_origins", "build_inputs", "history_start", "training_window"]


class StaleHistory(Exception):
    """History does not end at the origin for some series (late load)."""

    def __init__(self, origin: datetime, stale: Sequence[str]) -> None:
        self.origin = origin
        self.stale = tuple(stale)
        super().__init__(f"history stale at origin {origin.isoformat()} for series: {self.stale}")


def history_start(grid: TimeGrid, origin: datetime, window: int) -> datetime:
    """Start of the oldest of the ``window`` periods ending with the origin period.

    Raises:
        ValueError: If ``window < 1`` or the grid has too few earlier periods.
    """
    origin = to_utc(origin)
    if window < 1:
        raise ValueError("window must be >= 1")
    if window == 1:
        return origin
    earlier = previous_periods(grid, origin, window - 1)
    if earlier is None:
        raise ValueError(f"grid has fewer than {window} periods up to {origin.isoformat()}")
    return earlier[0].start


def training_window(spec: ForecastSpec) -> int | None:
    """Periods of history a fit sees: the spec's ``history_window`` when rolling, else all."""
    return spec.data.features.history_window if spec.backtest.strategy == "rolling" else None


def _stale_series(history: pa.Table, expected: Sequence[str] | None, origin: datetime) -> list[str]:
    """Series (seen or expected) whose newest observation is not exactly at ``origin``."""
    newest = history.group_by("series_id").aggregate([("ds", "max")])
    is_fresh = pc.equal(newest["ds_max"], pa.scalar(origin, TS_UTC))
    ids: Any = newest["series_id"]
    fresh: set[str] = set(ids.filter(is_fresh).to_pylist())
    names = sorted(set(ids.to_pylist()) | set(expected or ()))
    return [n for n in names if n not in fresh]


def _slice_history(
    history: pa.Table, start: datetime | None, end: datetime, series: Sequence[str] | None
) -> pa.Table:
    """Rows of a pre-read ``history`` with ``start <= ds <= end`` (and in ``series``)."""
    ds = history["ds"]
    keep = pc.less_equal(ds, pa.scalar(end, TS_UTC))
    if start is not None:
        keep = pc.and_(keep, pc.greater_equal(ds, pa.scalar(start, TS_UTC)))
    if series is not None:
        keep = pc.and_(keep, pc.is_in(history["series_id"], pa.array(list(series), pa.string())))
    return history.filter(keep)


def build_inputs(
    spec: ForecastSpec,
    grid: TimeGrid,
    source: FeatureSource,
    *,
    origin: datetime,
    as_of: datetime,
    window: int | None,
    series: Sequence[str] | None = None,
    require_fresh: bool = True,
    history: pa.Table | None = None,
) -> ForecastInputs:
    """Read point-in-time history and assemble inputs for one origin.

    Args:
        spec: Forecast spec (horizon, time zone, target dataset).
        grid: Time grid of the forecast.
        source: Feature source to read from.
        origin: Origin period start.
        as_of: Knowledge time for the read.
        window: Number of periods ending at the origin; None reads all history.
        series: Restrict to these series; None means all.
        require_fresh: Require every series' last ``ds`` to equal the origin. The expected
            series are ``series`` when given, else every series the source knows at ``as_of``,
            so one whose loads stopped (no rows in the window) counts as stale.
        history: A pre-read observation table (as known at ``as_of``) covering at least the
            window; when given it is sliced instead of reading ``source`` again.

    Returns:
        Inputs with targets ``gap+1..gap+steps`` after the origin.

    Raises:
        StaleHistory: If ``require_fresh`` and any series (or a requested one with no rows)
            does not end at the origin.
    """
    origin = to_utc(origin)
    start = None if window is None else history_start(grid, origin, window)
    if history is None:
        # The grid's periods bound what a joining adapter (Feast) has to ask for; with no
        # window (all history) there is no lower bound, so the adapter derives candidates.
        # ``grid.periods`` is half-open, so the origin period itself is added.
        periods = (
            None if start is None else [*(p.start for p in grid.periods(start, origin)), origin]
        )
        observed = source.history(
            spec.data.target.feature_view,
            start=start,
            end=origin,
            as_of=as_of,
            series=series,
            periods=periods,
        )
    else:
        observed = _slice_history(history, start, origin, series)
    if require_fresh:
        expected = (
            series
            if series is not None
            else source.series(spec.data.target.feature_view, as_of=as_of)
        )
        stale = _stale_series(observed, expected, origin)
        if stale or observed.num_rows == 0:
            raise StaleHistory(origin, stale)
    steps, gap = spec.horizon.steps, spec.horizon.gap
    targets = target_periods(grid, origin, steps, gap)
    return ForecastInputs(
        history=observed,
        origin=origin,
        targets=tuple(p.start for p in targets),
        steps_ahead=tuple(range(gap + 1, gap + steps + 1)),
        tz=spec.time.timezone,
    )


def backtest_origins(
    spec: ForecastSpec, grid: TimeGrid, last_observed: datetime
) -> tuple[datetime, ...]:
    """Backtest origins, ascending, ``step`` periods apart.

    The newest origin is the latest one whose ``gap+steps`` targets are all at or before
    ``last_observed``.

    Raises:
        ValueError: If the grid has too little history for the requested origins.
    """
    last_observed = to_utc(last_observed)
    horizon = spec.horizon.gap + spec.horizon.steps
    lead = previous_periods(grid, last_observed, horizon)
    if lead is None:
        raise ValueError("grid has too little history for the backtest horizon")
    newest = lead[0].start
    n_origins = spec.backtest.n_origins
    n_back = (n_origins - 1) * spec.backtest.step
    if n_back == 0:
        return (newest,)
    earlier = previous_periods(grid, newest, n_back)
    if earlier is None:
        raise ValueError("grid has too little history for the requested backtest origins")
    chain = [*(p.start for p in earlier), newest]
    return tuple(chain[-1 - k * spec.backtest.step] for k in reversed(range(n_origins)))
