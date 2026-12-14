"""Tests for the forecaster contract."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, Self
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pydantic
import pytest

from peyto.contracts import (
    ArtifactManifest,
    Capabilities,
    Forecaster,
    ForecastInputs,
    ForecastOutput,
    InsufficientHistoryError,
    LeakageError,
    check_future_coverage,
    output_schema,
    quantile_column,
)
from peyto.testing import history_table

ORIGIN = datetime(2026, 12, 8, tzinfo=UTC)
TS = pa.timestamp("us", tz="UTC")


def history(*days: int, ds_type: pa.DataType = TS) -> pa.Table:
    ds = [datetime(2026, 12, d, tzinfo=UTC) for d in days]
    table = history_table(["a"] * len(days), ds, [1.0] * len(days))
    if ds_type != TS:
        table = table.set_column(1, "ds", table["ds"].cast(ds_type))
    return table


def make(**overrides: Any) -> ForecastInputs:
    kwargs: dict[str, Any] = {
        "history": history(6, 7, 8),
        "origin": ORIGIN,
        "targets": (ORIGIN + timedelta(days=1), ORIGIN + timedelta(days=2)),
        "steps_ahead": (1, 2),
    }
    kwargs.update(overrides)
    return ForecastInputs(**kwargs)


def test_valid_construction_and_horizon() -> None:
    inputs = make()
    assert inputs.horizon == 2
    assert inputs.tz == "UTC"


def test_origin_and_targets_are_normalised_to_utc() -> None:
    toronto = ZoneInfo("America/Toronto")
    origin = datetime(2026, 12, 7, 19, 0, tzinfo=toronto)  # 2026-12-08 00:00 UTC
    target = datetime(2026, 12, 8, 19, 0, tzinfo=toronto)
    inputs = make(origin=origin, targets=(target,), steps_ahead=(1,), tz="America/Toronto")
    assert inputs.origin == ORIGIN
    assert inputs.origin.utcoffset() == timedelta(0)
    assert inputs.targets[0].tzinfo is UTC or inputs.targets[0].utcoffset() == timedelta(0)


def test_naive_origin_rejected() -> None:
    with pytest.raises(ValueError, match="aware"):
        make(origin=datetime(2026, 12, 8))


def test_naive_target_rejected() -> None:
    with pytest.raises(ValueError, match="aware"):
        make(targets=(datetime(2026, 12, 9),), steps_ahead=(1,))


def test_history_ds_must_be_tz_aware_timestamp() -> None:
    with pytest.raises(ValueError, match="ds"):
        make(history=history(6, 7, ds_type=pa.timestamp("us")))
    with pytest.raises(ValueError, match="ds"):
        make(history=history(6, 7, ds_type=pa.date32()))


@pytest.mark.parametrize("missing", ["series_id", "ds", "y"])
def test_history_missing_required_column_rejected(missing: str) -> None:
    with pytest.raises(ValueError, match=missing):
        make(history=history(6, 7).drop_columns([missing]))


def test_history_after_origin_is_leakage() -> None:
    with pytest.raises(LeakageError):
        make(history=history(6, 9))


def test_history_at_origin_is_allowed() -> None:
    assert make(history=history(8)).horizon == 2


def test_empty_history_is_allowed() -> None:
    assert make(history=history()).horizon == 2


def test_empty_targets_rejected() -> None:
    with pytest.raises(ValueError, match="targets"):
        make(targets=(), steps_ahead=())


def test_non_increasing_targets_rejected() -> None:
    t = ORIGIN + timedelta(days=1)
    with pytest.raises(ValueError, match="increasing"):
        make(targets=(t, t), steps_ahead=(1, 2))


def test_target_not_after_origin_rejected() -> None:
    with pytest.raises(ValueError, match="origin"):
        make(targets=(ORIGIN,), steps_ahead=(1,))


def test_steps_ahead_length_mismatch_rejected() -> None:
    with pytest.raises(ValueError, match="steps_ahead"):
        make(steps_ahead=(1,))


def test_steps_ahead_not_increasing_rejected() -> None:
    with pytest.raises(ValueError, match="steps_ahead"):
        make(steps_ahead=(2, 2))


def test_steps_ahead_must_start_at_one_or_more() -> None:
    with pytest.raises(ValueError, match="steps_ahead"):
        make(steps_ahead=(0, 1))


def test_invalid_tz_rejected() -> None:
    with pytest.raises(ValueError, match="time zone"):
        make(tz="Mars/Olympus")


def test_error_types_are_value_errors() -> None:
    assert issubclass(LeakageError, ValueError)
    assert issubclass(InsufficientHistoryError, ValueError)


@pytest.mark.parametrize(
    ("q", "expected"), [(0.1, "q10"), (0.5, "q50"), (0.05, "q05"), (0.99, "q99"), (0.29, "q29")]
)
def test_quantile_column(q: float, expected: str) -> None:
    assert quantile_column(q) == expected


@pytest.mark.parametrize("q", [0.0, 1.0, -0.1, 1.5, 0.125, 0.001])
def test_quantile_column_invalid(q: float) -> None:
    with pytest.raises(ValueError, match="quantile"):
        quantile_column(q)


def test_output_schema_fields() -> None:
    schema = output_schema([0.9, 0.1])
    assert schema.names == ["series_id", "origin", "ds", "h", "mean", "q90", "q10"]
    assert schema.field("series_id").type == pa.string()
    assert schema.field("origin").type == TS
    assert schema.field("ds").type == TS
    assert schema.field("h").type == pa.int32()
    assert all(schema.field(n).type == pa.float64() for n in ("mean", "q90", "q10"))


def test_output_schema_without_quantiles() -> None:
    assert output_schema([]).names == ["series_id", "origin", "ds", "h", "mean"]


def test_output_schema_duplicate_quantiles_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        output_schema([0.5, 0.5])


def test_forecast_output_accepts_matching_schema() -> None:
    table = output_schema([0.5]).empty_table()
    assert ForecastOutput(table=table, quantiles=(0.5,)).table is table


def test_forecast_output_rejects_mismatched_schema() -> None:
    with pytest.raises(ValueError, match="schema"):
        ForecastOutput(table=output_schema([0.5]).empty_table(), quantiles=(0.1,))


def test_manifest_extra_defaults_to_empty() -> None:
    m = ArtifactManifest(files={}, plugin="p", plugin_version="1", params={})
    assert dict(m.extra) == {}


class _Params(pydantic.BaseModel):
    pass


class _Dummy:
    name: ClassVar[str] = "dummy"
    version: ClassVar[str] = "1"
    capabilities: ClassVar[Capabilities] = Capabilities(
        requires_fit=False,
        global_model=True,
        past_covariates=False,
        future_covariates=False,
        static_covariates=False,
        output="point",
    )
    params_schema: ClassVar[type[pydantic.BaseModel]] = _Params

    def fit(self, inputs: ForecastInputs, *, seed: int | None = None) -> Self:
        return self

    def predict(self, inputs: ForecastInputs, *, quantiles: Any = (0.5,)) -> ForecastOutput:
        return ForecastOutput(output_schema(tuple(quantiles)).empty_table(), tuple(quantiles))

    def save(self, directory: str) -> ArtifactManifest:
        return ArtifactManifest({}, self.name, self.version, {})

    @classmethod
    def load(cls, directory: str, manifest: ArtifactManifest) -> Self:
        return cls()


def test_dummy_satisfies_forecaster_protocol() -> None:
    assert isinstance(_Dummy(), Forecaster)
    assert not isinstance(object(), Forecaster)


def test_capabilities_defaults() -> None:
    caps = _Dummy.capabilities
    assert caps.strategy == "multi_output"
    assert caps.min_history == 1
    assert caps.hardware == "cpu"
    assert caps.deterministic is True
    assert caps.max_lag is None
    assert caps.max_horizon is None


def test_history_ds_is_cast_to_utc_microseconds() -> None:
    toronto = pa.timestamp("ns", tz="America/Toronto")
    inputs = make(history=history(6, 7, 8, ds_type=toronto))
    assert inputs.history.schema.field("ds").type == TS
    assert inputs.history["ds"].to_pylist()[-1] == ORIGIN


def test_nanosecond_history_is_floored_to_microseconds() -> None:
    table = history(6, 7, 8, ds_type=pa.timestamp("ns", tz="UTC"))
    ns = table["ds"].cast(pa.int64()).to_pylist()
    ns[0] += 1_000_000_001 - 1_000_000_000
    table = table.set_column(1, "ds", pa.array(ns, pa.int64()).cast(pa.timestamp("ns", tz="UTC")))
    inputs = make(history=table)
    assert inputs.history["ds"].type == TS
    expected = datetime(2026, 12, 6, tzinfo=UTC)
    assert inputs.history["ds"][0].as_py() == expected


def _future(steps: range, *, x: bool = True, skip: tuple[str, int] | None = None) -> pa.Table:
    rows = [("a", h) for h in steps if ("a", h) != skip]
    cols: dict[str, Any] = {
        "series_id": pa.array([r[0] for r in rows], pa.string()),
        "h": pa.array([r[1] for r in rows], pa.int32()),
    }
    if x:
        cols["x"] = pa.array([float(r[1]) for r in rows])
    return pa.table(cols)


def _with_future(future: pa.Table | None, gap: int = 2) -> ForecastInputs:
    return make(
        targets=(datetime(2026, 12, 9, tzinfo=UTC), datetime(2026, 12, 10, tzinfo=UTC)),
        steps_ahead=(gap + 1, gap + 2),
        future=future,
    )


def test_future_steps_required_is_last_step() -> None:
    assert _with_future(None, gap=2).future_steps_required == 4


def test_future_coverage_complete_passes() -> None:
    check_future_coverage(_with_future(_future(range(1, 5))), ["x"])


def test_future_coverage_missing_step_in_gap_names_pair() -> None:
    inputs = _with_future(_future(range(1, 5), skip=("a", 2)))
    with pytest.raises(ValueError, match=r"\('a', 2\)"):
        check_future_coverage(inputs, ["x"])


def test_future_coverage_missing_column_rejected() -> None:
    with pytest.raises(ValueError, match="'x'"):
        check_future_coverage(_with_future(_future(range(1, 5), x=False)), ["x"])


def test_future_coverage_requires_future_table() -> None:
    with pytest.raises(ValueError, match="future"):
        check_future_coverage(_with_future(None), ["x"])


def test_future_coverage_requires_key_columns() -> None:
    future = _future(range(1, 5)).drop_columns(["h"])
    with pytest.raises(ValueError, match="'h'"):
        check_future_coverage(_with_future(future), ["x"])


def test_future_coverage_rejects_null_covariate_naming_pair() -> None:
    future = _future(range(1, 5))
    xs = future["x"].to_pylist()
    xs[1] = None
    future = future.set_column(2, "x", pa.array(xs, pa.float64()))
    with pytest.raises(ValueError, match=r"null.*'x'.*\('a', 2\)"):
        check_future_coverage(_with_future(future), ["x"])


@pytest.mark.parametrize("column", ["series_id", "h"])
def test_future_coverage_rejects_null_keys(column: str) -> None:
    future = _future(range(1, 5))
    values = future[column].to_pylist()
    values[0] = None
    idx = future.schema.get_field_index(column)
    future = future.set_column(idx, column, pa.array(values, future.schema.field(column).type))
    with pytest.raises(ValueError, match=f"null.*'{column}'"):
        check_future_coverage(_with_future(future), ["x"])


def test_future_coverage_rejects_duplicate_keys_naming_pair() -> None:
    future = pa.concat_tables([_future(range(1, 5)), _future(range(3, 4))])
    with pytest.raises(ValueError, match=r"duplicate.*\('a', 3\)"):
        check_future_coverage(_with_future(future), ["x"])


def test_history_series_id_non_string_rejected() -> None:
    ds = [datetime(2026, 12, d, tzinfo=UTC) for d in (6, 7, 8)]
    table = pa.table(
        {
            "series_id": pa.array([1, 2, 3], pa.int64()),
            "ds": pa.array(ds, TS),
            "y": pa.array([1.0, 2.0, 3.0], pa.float64()),
        }
    )
    with pytest.raises(ValueError, match="series_id"):
        make(history=table)


def test_history_series_id_nulls_rejected() -> None:
    ds = [datetime(2026, 12, d, tzinfo=UTC) for d in (6, 7, 8)]
    table = pa.table(
        {
            "series_id": pa.array(["a", None, "c"], pa.string()),
            "ds": pa.array(ds, TS),
            "y": pa.array([1.0, 2.0, 3.0], pa.float64()),
        }
    )
    with pytest.raises(ValueError, match="series_id"):
        make(history=table)


def test_history_y_int_type_rejected() -> None:
    ds = [datetime(2026, 12, d, tzinfo=UTC) for d in (6, 7, 8)]
    table = pa.table(
        {
            "series_id": pa.array(["a", "a", "a"], pa.string()),
            "ds": pa.array(ds, TS),
            "y": pa.array([1, 2, 3], pa.int64()),
        }
    )
    with pytest.raises(ValueError, match="y"):
        make(history=table)


def test_history_y_nulls_rejected() -> None:
    ds = [datetime(2026, 12, d, tzinfo=UTC) for d in (6, 7, 8)]
    table = pa.table(
        {
            "series_id": pa.array(["a", "a", "a"], pa.string()),
            "ds": pa.array(ds, TS),
            "y": pa.array([1.0, None, 3.0], pa.float64()),
        }
    )
    with pytest.raises(ValueError, match="y"):
        make(history=table)


def test_history_duplicate_series_ds_rejected() -> None:
    ds = [datetime(2026, 12, 6, tzinfo=UTC), datetime(2026, 12, 6, tzinfo=UTC)]
    table = pa.table(
        {
            "series_id": pa.array(["a", "a"], pa.string()),
            "ds": pa.array(ds, TS),
            "y": pa.array([1.0, 2.0], pa.float64()),
        }
    )
    with pytest.raises(ValueError, match=r"duplicate.*\(a, 2026-12-06"):
        make(history=table)


def test_history_duplicate_subdaily_shows_time_in_message() -> None:
    """On sub-daily grids, duplicates on the same day should show different times in error."""
    ds = [
        datetime(2026, 12, 6, 10, 10, tzinfo=UTC),
        datetime(2026, 12, 6, 10, 20, tzinfo=UTC),
        datetime(2026, 12, 6, 10, 10, tzinfo=UTC),  # duplicate
        datetime(2026, 12, 6, 10, 20, tzinfo=UTC),  # duplicate
    ]
    table = pa.table(
        {
            "series_id": pa.array(["a", "a", "a", "a"], pa.string()),
            "ds": pa.array(ds, TS),
            "y": pa.array([1.0, 2.0, 3.0, 4.0], pa.float64()),
        }
    )
    with pytest.raises(ValueError, match=r"duplicate.*10:10:00.*10:20:00"):
        make(history=table)


def test_history_valid_large_table_is_fast() -> None:
    """1M rows should validate in well under 1 second (vectorised pyarrow compute)."""
    import time

    n_series = 100
    n_per = 10_000
    n = n_series * n_per
    # Build unique (series_id, ds) pairs: each series gets its own block of consecutive dates.
    series_ids = np.repeat([f"s{i}" for i in range(n_series)], n_per)
    day_offsets = np.tile(np.arange(n_per), n_series)
    base = np.datetime64("2020-01-01", "D")
    ds_values = (base + day_offsets).astype("datetime64[us]")
    # pyarrow needs tz-aware timestamps; attach UTC after conversion
    ds_pa = pa.array(ds_values, pa.timestamp("us", tz="UTC"))
    y_values = np.random.default_rng(0).standard_normal(n)
    table = pa.table(
        {
            "series_id": pa.array(series_ids, pa.string()),
            "ds": ds_pa,
            "y": pa.array(y_values, pa.float64()),
        }
    )
    # Origin must be after the last ds (2020-01-01 + 9999 days ≈ 2047-05-18).
    late_origin = datetime(2050, 1, 1, tzinfo=UTC)

    start = time.perf_counter()
    inputs = ForecastInputs(
        history=table,
        origin=late_origin,
        targets=(datetime(2050, 1, 2, tzinfo=UTC), datetime(2050, 1, 3, tzinfo=UTC)),
        steps_ahead=(1, 2),
    )
    elapsed = time.perf_counter() - start

    assert inputs.horizon == 2
    # Measured on M-series Mac: ~0.05 s for 1M rows; allow generous upper bound.
    assert elapsed < 1.0, f"validation took {elapsed:.3f}s, expected < 1.0s"


@pytest.mark.parametrize("name", ["../outside.json", "/etc/passwd", "sub/../../x.json"])
def test_artifact_file_path_refuses_names_that_leave_the_directory(
    tmp_path: Path, name: str
) -> None:
    manifest = ArtifactManifest(files={"params": name}, plugin="p", plugin_version="1", params={})
    with pytest.raises(ValueError, match="outside the artifact directory"):
        manifest.file_path(tmp_path, "params")


def test_artifact_file_path_refuses_a_symlink_out_of_the_directory(tmp_path: Path) -> None:
    outside = tmp_path / "secret.json"
    outside.write_text("{}")
    inside = tmp_path / "art"
    inside.mkdir()
    (inside / "params.json").symlink_to(outside)
    manifest = ArtifactManifest(
        files={"params": "params.json"}, plugin="p", plugin_version="1", params={}
    )
    with pytest.raises(ValueError, match="outside"):
        manifest.file_path(inside, "params")


def test_artifact_file_path_accepts_a_plain_name(tmp_path: Path) -> None:
    manifest = ArtifactManifest(
        files={"params": "params.json"}, plugin="p", plugin_version="1", params={}
    )
    assert manifest.file_path(tmp_path, "params") == tmp_path.resolve() / "params.json"
