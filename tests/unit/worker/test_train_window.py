"""The train job's ``window`` (from a retrain rule) overrides the spec's training window."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from peyto.specs.model import ForecastSpec
from peyto.timegrid import FixedGrid
from peyto.worker.inputs import history_start, payload_window

ORIGIN = datetime(2026, 12, 1, tzinfo=UTC)
GRID = FixedGrid(timedelta(minutes=10), "UTC")


def _spec(strategy: str) -> ForecastSpec:
    return ForecastSpec.model_validate(
        {
            "metadata": {"name": "t", "owner": "o"},
            "data": {
                "series_keys": ["entity_id"],
                "target": {"feature_view": "target_daily", "column": "y"},
                "features": {
                    "feast_project": "p",
                    "feature_service": "fs",
                    "history_window": 30,
                    "history": {"feature_view": "h", "column": "y"},
                },
            },
            "time": {
                "timezone": "UTC",
                "grid": {"kind": "fixed", "every": "10m"},
                "data_lag": "1h",
                "runs": [{"name": "tick", "on": "period", "steps": ["predict"]}],
            },
            "model": {"plugin": "seasonal_naive", "plugin_version": ">=0.1,<1"},
            "horizon": {"steps": 3, "gap": 0},
            "backtest": {"strategy": strategy, "n_origins": 3, "step": 2, "metrics": ["wape"]},
            "monitoring": {"actuals": {"feature_service": "l"}},
        }
    )


def test_payload_without_window_keeps_the_spec_rule() -> None:
    assert payload_window({}, _spec("rolling"), GRID, ORIGIN) == 30
    assert payload_window({}, _spec("expanding"), GRID, ORIGIN) is None


def test_all_reads_the_whole_history_even_for_a_rolling_spec() -> None:
    assert payload_window({"window": "all"}, _spec("rolling"), GRID, ORIGIN) is None


@pytest.mark.parametrize(("window", "periods"), [("1h", 6), ("30m", 3), ("10m", 1), ("1m", 1)])
def test_duration_counts_the_periods_ending_at_the_origin(window: str, periods: int) -> None:
    got = payload_window({"window": window}, _spec("expanding"), GRID, ORIGIN)
    assert got == periods


def test_ninety_days_on_a_daily_grid_is_exactly_ninety_periods() -> None:
    daily = FixedGrid(timedelta(days=1), "UTC")
    got = payload_window({"window": "90d"}, _spec("expanding"), daily, ORIGIN)
    assert got == 90
    start = history_start(daily, ORIGIN, got)
    assert len(daily.periods(start, ORIGIN + timedelta(microseconds=1))) == 90


def test_invalid_duration_is_rejected() -> None:
    with pytest.raises(ValueError):
        payload_window({"window": "soon"}, _spec("expanding"), GRID, ORIGIN)
