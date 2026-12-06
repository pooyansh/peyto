"""Shared helpers for plugins that work on per-series numpy arrays."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa

from peyto.contracts import TS_UTC, ForecastInputs, output_schema

__all__ = [
    "Floats",
    "Ints",
    "assemble_forecast",
    "residual_spread",
    "split_series",
    "to_us",
    "us",
]

Ints = npt.NDArray[np.int64]
Floats = npt.NDArray[np.float64]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_US = timedelta(microseconds=1)


def us(value: datetime) -> int:
    """Microseconds since the Unix epoch of a tz-aware datetime."""
    return (value - _EPOCH) // _US


def to_us(values: Sequence[datetime]) -> Ints:
    """Vector of :func:`us` values."""
    return np.fromiter((us(v) for v in values), dtype=np.int64, count=len(values))


def split_series(history: pa.Table) -> tuple[list[str], list[tuple[int, int]], Ints, Floats]:
    """Sort by (series, ds) and return ids, row bounds per series, int64 us ds and float y.

    Args:
        history: Table with ``series_id``, ``ds`` and ``y`` columns.

    Returns:
        ``(ids, bounds, ds, y)`` where ``bounds[i]`` is the ``[lo, hi)`` row range of
        ``ids[i]`` in the sorted ``ds`` and ``y`` arrays.
    """
    table = history.select(["series_id", "ds", "y"]).sort_by(
        [("series_id", "ascending"), ("ds", "ascending")]
    )
    encoded = table["series_id"].combine_chunks().dictionary_encode()
    ids = [str(v) for v in encoded.dictionary.to_pylist()]
    codes = encoded.indices.to_numpy(zero_copy_only=False)
    cuts = np.flatnonzero(np.diff(codes)) + 1
    edges = [0, *cuts.tolist(), len(codes)] if len(codes) else [0]
    bounds = list(itertools.pairwise(edges))
    ds = table["ds"].cast(pa.int64()).to_numpy()
    y = table["y"].cast(pa.float64()).to_numpy()
    return ids, bounds, ds, y


def residual_spread(errors: Floats, qs: Sequence[float]) -> Floats:
    """Empirical quantiles of ``errors`` (zeros if there are none)."""
    return np.quantile(errors, qs) if len(errors) else np.zeros(len(qs))


def assemble_forecast(
    inputs: ForecastInputs,
    ids: list[str],
    mean: Floats,
    scale: Floats,
    spread: Floats,
    qs: tuple[float, ...],
    targets: Ints,
) -> pa.Table:
    """Build the forecast table: quantile = ``mean + spread * scale`` per series and target.

    Args:
        inputs: Source of origin and ``steps_ahead``.
        ids: Series ids, one per row of ``mean``.
        mean: ``(n_series, horizon)`` mean forecasts.
        scale: ``(n_series, horizon)`` spread multipliers.
        spread: ``(n_series, n_quantiles)`` base quantile offsets.
        qs: Quantile levels.
        targets: Target period starts in microseconds, length ``horizon``.
    """
    n_series, horizon = mean.shape
    flat_mean = mean.ravel()
    flat_scale = scale.ravel()
    quantile_values = flat_mean[:, None] + np.repeat(spread, horizon, axis=0) * flat_scale[:, None]
    n_rows = n_series * horizon
    columns: list[pa.Array[Any]] = [
        pa.array(np.repeat(np.asarray(ids, dtype=object), horizon), pa.string()),
        pa.array(np.full(n_rows, us(inputs.origin), dtype=np.int64).view("datetime64[us]"), TS_UTC),
        pa.array(np.tile(targets, n_series).view("datetime64[us]"), TS_UTC),
        pa.array(np.tile(np.asarray(inputs.steps_ahead, dtype=np.int32), n_series)),
        pa.array(flat_mean),
    ]
    columns.extend(pa.array(quantile_values[:, j]) for j in range(len(qs)))
    return pa.table(columns, schema=output_schema(qs))
