"""Unit tests for forecast output mapping and sanity checks."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pyarrow as pa
import pytest

from peyto.contracts import ForecastOutput, output_schema, quantile_column
from peyto.worker.output import sanity_check, to_rows

ORIGIN = datetime(2026, 12, 8, 12, tzinfo=UTC)


def _output(
    series: list[str],
    horizon: int,
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
    *,
    q_values: dict[str, float] | None = None,
    mean: float = 5.0,
) -> ForecastOutput:
    cols: dict[str, list[object]] = {
        "series_id": [],
        "origin": [],
        "ds": [],
        "h": [],
        "mean": [],
    }
    qcols = {quantile_column(q): [] for q in quantiles}
    for sid in series:
        for h in range(1, horizon + 1):
            cols["series_id"].append(sid)
            cols["origin"].append(ORIGIN)
            cols["ds"].append(ORIGIN + timedelta(minutes=10 * h))
            cols["h"].append(h)
            cols["mean"].append(mean)
            for name, values in qcols.items():
                values.append((q_values or {"q10": 1.0, "q50": 5.0, "q90": 9.0})[name])
    table = pa.table({**cols, **qcols}, schema=output_schema(quantiles))
    return ForecastOutput(table=table, quantiles=quantiles)


def test_to_rows_maps_mean_and_quantiles() -> None:
    job = uuid4()
    rows = to_rows(
        _output(["a"], 2), spec="s", origin=ORIGIN, job_id=job, attempt=2, model_version=3
    )
    assert len(rows) == 2
    first = rows[0]
    assert first["spec"] == "s"
    assert first["origin"] == ORIGIN
    assert first["job_id"] == job
    assert first["attempt"] == 2
    assert first["model_version"] == 3
    assert (first["series_id"], first["h"], first["yhat"]) == ("a", 1, 5.0)
    assert (first["q10"], first["q50"], first["q90"]) == (1.0, 5.0, 9.0)
    assert first["ds"] == ORIGIN + timedelta(minutes=10)


def test_to_rows_without_quantiles_sets_none() -> None:
    rows = to_rows(
        _output(["a"], 1, quantiles=()),
        spec="s",
        origin=ORIGIN,
        job_id=uuid4(),
        attempt=1,
        model_version=1,
    )
    assert rows[0]["q10"] is None and rows[0]["q50"] is None and rows[0]["q90"] is None


def test_to_rows_partial_quantiles() -> None:
    rows = to_rows(
        _output(["a"], 1, quantiles=(0.5,), q_values={"q50": 4.0}),
        spec="s",
        origin=ORIGIN,
        job_id=uuid4(),
        attempt=1,
        model_version=1,
    )
    assert rows[0]["q50"] == 4.0 and rows[0]["q10"] is None


def test_sanity_check_clean_output_passes() -> None:
    assert sanity_check(_output(["a", "b"], 3), n_series=2, horizon=3) == []


def test_sanity_check_flags_row_count() -> None:
    problems = sanity_check(_output(["a"], 3), n_series=2, horizon=3)
    assert any("row count" in p for p in problems)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_sanity_check_flags_non_finite(bad: float) -> None:
    problems = sanity_check(_output(["a"], 2, mean=bad), n_series=1, horizon=2)
    assert any("finite" in p for p in problems)


def test_sanity_check_flags_non_monotone_quantiles() -> None:
    out = _output(["a"], 2, q_values={"q10": 6.0, "q50": 5.0, "q90": 9.0})
    assert any("monotone" in p for p in sanity_check(out, n_series=1, horizon=2))


def test_sanity_check_flags_duplicates() -> None:
    out = _output(["a", "a"], 2)
    problems = sanity_check(out, n_series=2, horizon=2)
    assert any("duplicate" in p for p in problems)


def test_sanity_check_covers_every_quantile_not_just_the_published_three() -> None:
    quantiles = (0.05, 0.5, 0.95)
    out = _output(["a"], 2, quantiles, q_values={"q05": 1.0, "q50": 5.0, "q95": math.inf})
    assert any("finite" in p for p in sanity_check(out, n_series=1, horizon=2))
    swapped = _output(["a"], 2, quantiles, q_values={"q05": 1.0, "q50": 5.0, "q95": 4.0})
    assert any("row 0" in p for p in sanity_check(swapped, n_series=1, horizon=2))


def test_sanity_check_reports_the_first_non_monotone_row() -> None:
    out = _output(["a"], 3)
    table = out.table.set_column(
        out.table.schema.get_field_index("q10"), "q10", pa.array([1.0, 7.0, 1.0], pa.float64())
    )
    problems = sanity_check(ForecastOutput(table, out.quantiles), n_series=1, horizon=3)
    assert problems == ["quantiles not monotone at row 1"]


def test_to_rows_keys_are_the_published_columns() -> None:
    from peyto.publish import FORECAST_COLUMNS

    rows = to_rows(
        _output(["a"], 1), spec="s", origin=ORIGIN, job_id=uuid4(), attempt=1, model_version=1
    )
    assert set(rows[0]) == set(FORECAST_COLUMNS)
