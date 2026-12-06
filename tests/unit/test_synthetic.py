"""Tests for the synthetic input builder."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pyarrow.compute as pc

from peyto.testing import default_grid, make_inputs
from peyto.timegrid import FixedGrid


def test_same_seed_gives_equal_tables() -> None:
    assert make_inputs(seed=3).history.equals(make_inputs(seed=3).history)


def test_different_seed_gives_different_values() -> None:
    assert not make_inputs(seed=1).history.equals(make_inputs(seed=2).history)


def test_row_count_and_series_ids() -> None:
    inputs = make_inputs(n_series=4, n_periods=20)
    assert inputs.history.num_rows == 80
    assert set(inputs.history["series_id"].to_pylist()) == {"s0", "s1", "s2", "s3"}


def test_max_ds_equals_origin() -> None:
    inputs = make_inputs()
    assert pc.max(inputs.history["ds"]).as_py() == inputs.origin
    # 2026-12-08 12:00 UTC is Tuesday noon in Toronto: last complete day is Monday the 7th.
    assert inputs.origin == datetime(2026, 12, 7, 5, tzinfo=UTC)


def test_gap_targets_and_steps() -> None:
    inputs = make_inputs(horizon=3, gap=2)
    assert inputs.steps_ahead == (3, 4, 5)
    assert inputs.horizon == 3
    # origin Mon 12-07; gap skips Tue/Wed; targets Thu, Fri, Mon (local midnights, EST).
    assert [t.date().isoformat() for t in inputs.targets] == [
        "2026-12-10",
        "2026-12-11",
        "2026-12-14",
    ]
    assert inputs.tz == "America/Toronto"


def test_fixed_grid_with_data_lag() -> None:
    grid = FixedGrid(timedelta(minutes=10), "UTC")
    inputs = make_inputs(
        grid,
        n_periods=12,
        horizon=2,
        at=datetime(2026, 12, 8, 10, 23, tzinfo=UTC),
        data_lag=timedelta(minutes=2),
    )
    assert inputs.origin == datetime(2026, 12, 8, 10, 10, tzinfo=UTC)
    assert inputs.targets[0] == datetime(2026, 12, 8, 10, 20, tzinfo=UTC)
    assert inputs.tz == "UTC"
    assert inputs.history.num_rows == 3 * 12


def test_zero_gives_all_zero_y() -> None:
    y = make_inputs(zero=True).history["y"]
    assert pc.max(y).as_py() == 0.0
    assert pc.min(y).as_py() == 0.0


def test_extra_covariate_adds_column() -> None:
    assert "x_undeclared" not in make_inputs().history.column_names
    inputs = make_inputs(extra_covariate=True)
    assert "x_undeclared" in inputs.history.column_names


def test_default_grid_is_daily_toronto() -> None:
    assert default_grid().tz.key == "America/Toronto"
