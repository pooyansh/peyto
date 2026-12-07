"""Map a ``ForecastOutput`` onto forecast rows and sanity-check it before publishing."""

from __future__ import annotations

import itertools
import math
from datetime import datetime
from typing import Any
from uuid import UUID

from peyto.contracts import ForecastOutput

__all__ = ["sanity_check", "to_rows"]

_QUANTILE_COLUMNS = ("q10", "q50", "q90")


def to_rows(
    output: ForecastOutput,
    *,
    spec: str,
    origin: datetime,
    job_id: UUID,
    attempt: int,
    model_version: int,
) -> list[dict[str, Any]]:
    """Map ``mean`` to ``yhat`` and ``q10``/``q50``/``q90`` when present (else None).

    Args:
        output: The model's forecast table.
        spec: Spec name.
        origin: Forecast origin of the job.
        job_id: Job id (pinned by the staging table's CHECK).
        attempt: Attempt number of the lease.
        model_version: Registry version that produced the forecast.

    Returns:
        One dict per forecast row with the twelve published columns.
    """
    data = output.table.to_pydict()
    present = [c for c in _QUANTILE_COLUMNS if c in data]
    rows: list[dict[str, Any]] = []
    for i, series_id in enumerate(data["series_id"]):
        row: dict[str, Any] = {
            "spec": spec,
            "origin": origin,
            "job_id": job_id,
            "attempt": attempt,
            "model_version": model_version,
            "series_id": series_id,
            "ds": data["ds"][i],
            "h": data["h"][i],
            "yhat": data["mean"][i],
        }
        for col in _QUANTILE_COLUMNS:
            row[col] = data[col][i] if col in present else None
        rows.append(row)
    return rows


def sanity_check(output: ForecastOutput, *, n_series: int, horizon: int) -> list[str]:
    """Return the reasons the output is unfit to publish (empty list = fine).

    Checks: row count equals ``n_series * horizon``, all values finite, quantiles monotone
    per row, and no duplicate ``(series_id, ds)``.
    """
    data = output.table.to_pydict()
    problems: list[str] = []
    n_rows = output.table.num_rows
    if n_rows != n_series * horizon:
        problems.append(f"row count {n_rows} != {n_series} series x {horizon} steps")

    value_names = [c for c in ("mean", *_QUANTILE_COLUMNS) if c in data]
    if any(v is None or not math.isfinite(v) for c in value_names for v in data[c]):
        problems.append("non-finite values: forecast values must be finite")

    quantile_names = [c for c in _QUANTILE_COLUMNS if c in data]
    for i in range(n_rows):
        values = [data[c][i] for c in quantile_names]
        if any(a is None or b is None or a > b for a, b in itertools.pairwise(values)):
            problems.append(f"quantiles not monotone at row {i}")
            break

    keys = list(zip(data["series_id"], data["ds"], strict=True))
    if len(set(keys)) != len(keys):
        problems.append("duplicate (series_id, ds) rows")
    return problems
