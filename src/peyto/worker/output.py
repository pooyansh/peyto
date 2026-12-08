"""Map a ``ForecastOutput`` onto forecast rows and sanity-check it before publishing."""

from __future__ import annotations

import itertools
import re
from datetime import datetime
from typing import Any
from uuid import UUID

import pyarrow as pa
import pyarrow.compute as pc

from peyto.contracts import ForecastOutput, value_columns
from peyto.publish import FORECAST_COLUMNS

__all__ = ["sanity_check", "to_rows"]

_QUANTILE_COLUMN = re.compile(r"q\d{2}")
# Published quantile columns, straight from the published column list.
_QUANTILE_COLUMNS = tuple(c for c in FORECAST_COLUMNS if _QUANTILE_COLUMN.fullmatch(c))
_KEY_COLUMNS = ["series_id", "ds"]


def to_rows(
    output: ForecastOutput,
    *,
    spec: str,
    origin: datetime,
    job_id: UUID,
    attempt: int,
    model_version: int,
) -> list[dict[str, Any]]:
    """Map ``mean`` to ``yhat`` and the published ``q..`` columns when present (else None).

    Args:
        output: The model's forecast table.
        spec: Spec name.
        origin: Forecast origin of the job.
        job_id: Job id (pinned by the staging table's CHECK).
        attempt: Attempt number of the lease.
        model_version: Registry version that produced the forecast.

    Returns:
        One dict per forecast row, keyed by :data:`peyto.publish.FORECAST_COLUMNS`.
    """
    data = output.table.to_pydict()
    constants = {
        "spec": spec,
        "origin": origin,
        "job_id": job_id,
        "attempt": attempt,
        "model_version": model_version,
    }
    n_rows = output.table.num_rows
    per_row = {"series_id": data["series_id"], "ds": data["ds"], "h": data["h"]}
    per_row["yhat"] = data["mean"]
    for col in _QUANTILE_COLUMNS:
        per_row[col] = data.get(col, [None] * n_rows)
    rows = [{**constants, **{c: values[i] for c, values in per_row.items()}} for i in range(n_rows)]
    return rows


def _non_finite(table: pa.Table, columns: tuple[str, ...]) -> bool:
    """True if any value column has a null, NaN or infinity."""
    for name in columns:
        checked: Any = pc.is_finite(table[name])
        finite: Any = pc.fill_null(checked, False)
        if not pc.all(finite).as_py():
            return True
    return False


def _first_non_monotone(table: pa.Table, columns: tuple[str, ...]) -> int | None:
    """Index of the first row whose quantile columns decrease (or are null), or None."""
    bad: Any = None
    for lower, upper in itertools.pairwise(columns):
        greater: Any = pc.greater(table[lower], table[upper])
        decreasing: Any = pc.fill_null(greater, True)
        bad = decreasing if bad is None else pc.or_(bad, decreasing)
    if bad is None:
        return None
    index: int = pc.index(bad, True).as_py()
    return None if index < 0 else index


def _has_duplicate_keys(table: pa.Table) -> bool:
    counts = table.group_by(_KEY_COLUMNS).aggregate([(_KEY_COLUMNS[0], "count")])
    most = pc.max(counts[f"{_KEY_COLUMNS[0]}_count"]).as_py()
    return most is not None and most > 1


def sanity_check(output: ForecastOutput, *, n_series: int, horizon: int) -> list[str]:
    """Return the reasons the output is unfit to publish (empty list = fine).

    Checks: row count equals ``n_series * horizon``, every value column (the mean and each
    requested quantile) finite, quantiles monotone per row, and no duplicate
    ``(series_id, ds)``.
    """
    table = output.table
    problems: list[str] = []
    if table.num_rows != n_series * horizon:
        problems.append(f"row count {table.num_rows} != {n_series} series x {horizon} steps")
    if _non_finite(table, value_columns(output.quantiles)):
        problems.append("non-finite values: forecast values must be finite")
    ascending = value_columns(sorted(output.quantiles))[1:]
    bad_row = _first_non_monotone(table, ascending)
    if bad_row is not None:
        problems.append(f"quantiles not monotone at row {bad_row}")
    if _has_duplicate_keys(table):
        problems.append("duplicate (series_id, ds) rows")
    return problems
