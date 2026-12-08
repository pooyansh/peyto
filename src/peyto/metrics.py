"""Forecast scoring metrics for backtests and the promotion gate (pure numpy/pyarrow)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

__all__ = ["bias", "coverage", "mae", "mase", "score_forecasts", "skill", "summarize", "wape"]

_CELL_KEY = ("series_id", "origin", "ds")
_LO, _HI = "q10", "q90"


def _arrays(*values: Sequence[float] | np.ndarray) -> list[np.ndarray]:
    arrs = [np.asarray(v, dtype=np.float64) for v in values]
    if len({a.shape for a in arrs}) > 1:
        raise ValueError(f"length mismatch: {[a.shape for a in arrs]}")
    return arrs


def wape(y: Sequence[float] | np.ndarray, yhat: Sequence[float] | np.ndarray) -> float:
    """Weighted absolute percentage error ``sum|y-yhat| / sum|y|``, ignoring NaN pairs.

    Returns:
        The WAPE, or ``nan`` when ``sum|y| == 0`` or no valid pairs remain.

    Raises:
        ValueError: If the inputs differ in length.
    """
    a, b = _arrays(y, yhat)
    ok = ~(np.isnan(a) | np.isnan(b))
    denom = float(np.abs(a[ok]).sum())
    if denom == 0.0:
        return float("nan")
    return float(np.abs(a[ok] - b[ok]).sum() / denom)


def mae(y: Sequence[float] | np.ndarray, yhat: Sequence[float] | np.ndarray) -> float:
    """Mean absolute error, ignoring NaN pairs (``nan`` if none remain).

    Raises:
        ValueError: If the inputs differ in length.
    """
    a, b = _arrays(y, yhat)
    ok = ~(np.isnan(a) | np.isnan(b))
    if not ok.any():
        return float("nan")
    return float(np.abs(a[ok] - b[ok]).mean())


def bias(y: Sequence[float] | np.ndarray, yhat: Sequence[float] | np.ndarray) -> float:
    """Mean error ``mean(yhat - y)`` (positive means over-forecast), ignoring NaN pairs.

    Returns:
        The bias, or ``nan`` when no valid pairs remain.

    Raises:
        ValueError: If the inputs differ in length.
    """
    a, b = _arrays(y, yhat)
    ok = ~(np.isnan(a) | np.isnan(b))
    if not ok.any():
        return float("nan")
    return float((b[ok] - a[ok]).mean())


def mase(
    y: Sequence[float] | np.ndarray,
    yhat: Sequence[float] | np.ndarray,
    history: Sequence[float] | np.ndarray,
    season: int = 1,
) -> float:
    """Mean absolute scaled error: forecast MAE over the in-sample seasonal-naive MAE.

    The scale is ``mean(|history[t] - history[t - season]|)`` over the in-sample ``history``
    (one series, oldest first, NaN pairs ignored).

    Returns:
        The MASE, or ``nan`` when the history is not longer than ``season`` or its scale is 0.

    Raises:
        ValueError: If ``season < 1`` or ``y`` and ``yhat`` differ in length.
    """
    if season < 1:
        raise ValueError("season must be >= 1")
    train = np.asarray(history, dtype=np.float64)
    if train.size <= season:
        return float("nan")
    scale = mae(train[season:], train[:-season])
    if np.isnan(scale) or scale == 0.0:
        return float("nan")
    return mae(y, yhat) / scale


def coverage(
    y: Sequence[float] | np.ndarray,
    lo: Sequence[float] | np.ndarray,
    hi: Sequence[float] | np.ndarray,
) -> float:
    """Fraction of observations with ``lo <= y <= hi``, ignoring NaN triples.

    Raises:
        ValueError: If the inputs differ in length.
    """
    a, low, high = _arrays(y, lo, hi)
    ok = ~(np.isnan(a) | np.isnan(low) | np.isnan(high))
    if not ok.any():
        return float("nan")
    return float(((a[ok] >= low[ok]) & (a[ok] <= high[ok])).mean())


def skill(model_err: float, bench_err: float) -> float:
    """Skill score ``1 - model_err / bench_err`` (``nan`` if ``bench_err == 0``)."""
    if bench_err == 0:
        return float("nan")
    return 1.0 - model_err / bench_err


def _join(left: pa.Table, right: pa.Table, keys: list[str]) -> pa.Table:
    """Native Arrow inner join on ``keys``; row order is unspecified (callers sort).

    Raises:
        ValueError: If a non-key column name appears on both sides, which Arrow would
            silently suffix or reject.
    """
    clash = (set(left.column_names) & set(right.column_names)) - set(keys)
    if clash:
        raise ValueError(f"non-key columns present on both sides: {sorted(clash)}")
    return left.join(right, keys=keys, join_type="inner")


def score_forecasts(forecast: pa.Table, actuals: pa.Table) -> pa.Table:
    """Join forecasts to actuals on ``(series_id, ds)`` and compute absolute error.

    Inner join, so cells without a matured actual drop out.

    Args:
        forecast: Columns series_id, origin, ds, h, mean (and optional quantile columns).
        actuals: Columns series_id, ds, y.

    Returns:
        Table with series_id, origin, ds, h, y, mean, abs_err (+ q10/q90 when present).
    """
    joined = _join(forecast, actuals.select(["series_id", "ds", "y"]), ["series_id", "ds"])
    cols = ["series_id", "origin", "ds", "h", "y", "mean"]
    cols += [c for c in (_LO, _HI) if c in joined.column_names]
    out = joined.select(cols)
    err = pc.abs(pc.subtract(out["y"], out["mean"]))
    out = out.append_column("abs_err", err)
    return out.sort_by([("series_id", "ascending"), ("origin", "ascending"), ("ds", "ascending")])


def summarize(cells: pa.Table, bench_cells: pa.Table | None) -> dict[str, float]:
    """Aggregate scored cells into headline metrics.

    Returns:
        ``wape``, ``mae``, ``n_cells``; ``coverage80`` when q10 and q90 exist; and
        ``skill_vs_snaive`` when a benchmark is given, computed on the cells shared by both
        (same series_id, origin, ds).
    """
    y = cells["y"].to_numpy(zero_copy_only=False)
    mean = cells["mean"].to_numpy(zero_copy_only=False)
    result: dict[str, float] = {
        "wape": wape(y, mean),
        "mae": mae(y, mean),
        "n_cells": float(cells.num_rows),
    }
    if _LO in cells.column_names and _HI in cells.column_names:
        lo = cells[_LO].to_numpy(zero_copy_only=False)
        hi = cells[_HI].to_numpy(zero_copy_only=False)
        result["coverage80"] = coverage(y, lo, hi)
    if bench_cells is not None:
        result["skill_vs_snaive"] = _skill_on_shared(cells, bench_cells)
    return result


def _skill_on_shared(cells: pa.Table, bench_cells: pa.Table) -> float:
    model = cells.select([*_CELL_KEY, "y", "mean"])
    bench = bench_cells.select([*_CELL_KEY, "mean"]).rename_columns([*_CELL_KEY, "bench_mean"])
    shared = _join(model, bench, list(_CELL_KEY))
    y = shared["y"].to_numpy(zero_copy_only=False)
    return skill(
        wape(y, shared["mean"].to_numpy(zero_copy_only=False)),
        wape(y, shared["bench_mean"].to_numpy(zero_copy_only=False)),
    )
