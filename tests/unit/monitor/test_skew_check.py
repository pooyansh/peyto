"""online_skew and staleness_limit without I/O: fake online windows, in-memory offline source."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from peyto.features import InMemoryFeatureSource
from peyto.features.online import OnlineWindow
from peyto.features.port import observation_table
from peyto.monitor.checks.base import Observation
from peyto.monitor.checks.freshness import staleness_limit
from peyto.monitor.checks.skew import MAX_DETAIL_CELLS, online_skew
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, build_grid

DATASET = "target_values"
WINDOW = 4
STEP = timedelta(minutes=10)
T0 = datetime(2026, 3, 2, tzinfo=UTC)
LOADED = T0 + timedelta(hours=3)
MATERIALIZED = T0 + timedelta(hours=4)
STARTS = [T0 + i * STEP for i in range(8)]
ORIGIN = STARTS[-1]


def _spec(staleness: str | None = None) -> ForecastSpec:
    monitoring: dict[str, Any] = {"actuals": {"feature_service": "labels"}}
    if staleness:
        monitoring["online_staleness"] = staleness
    return ForecastSpec.model_validate(
        {
            "metadata": {"name": "s", "owner": "o"},
            "data": {
                "series_keys": ["entity_id"],
                "target": {"feature_view": DATASET, "column": "y"},
                "features": {
                    "feast_project": "p",
                    "feature_service": "fs",
                    "history": {"feature_view": "target_recent", "column": "y_window"},
                    "lags": {"source": "plugin"},
                    "history_window": WINDOW,
                },
            },
            "time": {
                "timezone": "UTC",
                "grid": {"kind": "fixed", "every": "10m"},
                "data_lag": "1m",
                "runs": [{"name": "r", "on": "period", "steps": ["predict"]}],
            },
            "model": {
                "plugin": "seasonal_naive",
                "plugin_version": ">=0.1,<1",
                "params": {},
                "quantiles": [0.5],
                "seed": 1,
            },
            "horizon": {"steps": 2, "gap": 0},
            "backtest": {"strategy": "expanding", "n_origins": 1, "step": 1, "metrics": ["wape"]},
            "monitoring": monitoring,
        }
    )


def _grid() -> TimeGrid:
    return build_grid({"kind": "fixed", "every": "10m"}, "UTC")


def _window(sid: str, ys: Sequence[float], end: datetime = ORIGIN) -> OnlineWindow:
    n = len(ys)
    ds = [end - (n - 1 - i) * STEP for i in range(n)]
    return OnlineWindow(sid, pa.array(ds, pa.timestamp("us", "UTC")), pa.array(ys), end)


class FakeOnline:
    def __init__(self, windows: dict[str, OnlineWindow]) -> None:
        self.windows = windows

    def raw_windows(self, series: Sequence[str]) -> dict[str, OnlineWindow | None]:
        return {s: self.windows.get(s) for s in series}


class NanDroppingSource(InMemoryFeatureSource):
    """Like the Feast offline read, which drops NaN (I-21)."""

    def history(self, dataset: str, **kwargs: Any) -> pa.Table:
        table = super().history(dataset, **kwargs)
        return table.filter(pc.invert(pc.is_nan(table["y"])))


def _offline(values: dict[str, list[float]], loaded: datetime = LOADED) -> NanDroppingSource:
    source = NanDroppingSource()
    for sid, ys in values.items():
        n = len(ys)
        source.add(DATASET, observation_table([sid] * n, STARTS[-n:], ys), loaded)
    return source


def _skew(
    online: FakeOnline,
    offline: InMemoryFeatureSource,
    *,
    k: int = 10,
    seed: int = 0,
    as_of: datetime = MATERIALIZED,
) -> Observation:
    return online_skew(online, offline, _spec(), _grid(), as_of, k, random.Random(seed))


def test_equal_windows_are_not_breached() -> None:
    ys = [1.0, 2.0, 3.0, 4.0]
    obs = _skew(FakeOnline({"a": _window("a", ys)}), _offline({"a": ys}))
    assert (obs.check, obs.key, obs.value, obs.breached) == ("online_skew", "s", 0.0, False)
    assert obs.details["sampled"] == 1


def test_values_within_rtol_are_equal_and_beyond_are_not() -> None:
    ys = [1.0, 2.0, 3.0, 4.0]
    close = [1.0, 2.0, 3.0 * (1 + 1e-10), 4.0]
    assert not _skew(FakeOnline({"a": _window("a", close)}), _offline({"a": ys})).breached
    far = [1.0, 2.0, 3.0 * (1 + 1e-6), 4.0]
    assert _skew(FakeOnline({"a": _window("a", far)}), _offline({"a": ys})).breached


def test_a_differing_value_is_reported_with_series_and_period() -> None:
    online = FakeOnline({"a": _window("a", [1.0, 2.0, 3.0, 4.0])})
    obs = _skew(online, _offline({"a": [1.0, 2.0, 3.5, 4.0]}))
    assert obs.breached
    assert obs.value == 1.0
    assert obs.details["mismatches"] == [{"series": "a", "ds": STARTS[-2].isoformat()}]


def test_an_online_nan_equals_a_cell_missing_offline() -> None:
    online = FakeOnline({"a": _window("a", [1.0, math.nan, 3.0, 4.0])})
    assert not _skew(online, _offline({"a": [1.0, math.nan, 3.0, 4.0]})).breached


def test_an_online_nan_against_an_offline_number_is_a_mismatch() -> None:
    online = FakeOnline({"a": _window("a", [1.0, math.nan, 3.0, 4.0])})
    assert _skew(online, _offline({"a": [1.0, 2.0, 3.0, 4.0]})).breached


def test_a_value_present_on_one_side_only_is_a_mismatch() -> None:
    online = FakeOnline({"a": _window("a", [1.0, 2.0, 4.0], end=ORIGIN)})  # no value at -3
    assert _skew(online, _offline({"a": [1.0, 2.0, 3.0, 4.0]})).breached
    full = FakeOnline({"a": _window("a", [1.0, 2.0, 3.0, 4.0])})
    assert _skew(full, _offline({"a": [2.0, 3.0, 4.0]})).breached


def test_a_correction_loaded_after_the_window_but_read_later_is_skew() -> None:
    ys = [1.0, 2.0, 3.0, 4.0]
    offline = _offline({"a": ys})
    corrected = observation_table(["a"], [STARTS[-2]], [30.0])
    offline.add(DATASET, corrected, MATERIALIZED + timedelta(hours=1))
    online = FakeOnline({"a": _window("a", ys)})

    assert not _skew(online, offline, as_of=MATERIALIZED).breached
    assert _skew(online, offline, as_of=MATERIALIZED + timedelta(hours=2)).breached


def test_series_without_an_online_window_are_not_sampled() -> None:
    ys = [1.0, 2.0, 3.0, 4.0]
    obs = _skew(FakeOnline({"a": _window("a", ys)}), _offline({"a": ys, "ghost": ys}))
    assert obs.details["sampled"] == 1
    assert not obs.breached


def test_no_online_windows_is_not_breached_and_samples_nothing() -> None:
    obs = _skew(FakeOnline({}), _offline({"a": [1.0, 2.0, 3.0, 4.0]}))
    assert (obs.value, obs.breached, obs.details["sampled"]) == (0.0, False, 0)


def test_sampling_is_deterministic_for_a_seed_and_capped_at_k() -> None:
    ys = [1.0, 2.0, 3.0, 4.0]
    ids = [f"s{i:02d}" for i in range(12)]
    # Only the series the seed picks can show skew, so the mismatch count identifies the sample.
    online = FakeOnline({sid: _window(sid, ys) for sid in ids})
    offline = _offline({sid: [1.0, 2.0, 3.0, 5.0] for sid in ids})
    first = _skew(online, offline, k=4, seed=7)
    again = _skew(online, offline, k=4, seed=7)
    other = _skew(online, offline, k=4, seed=8)
    assert first.details == again.details
    assert first.details["sampled"] == 4 == first.value
    assert {m["series"] for m in first.details["mismatches"]} != {
        m["series"] for m in other.details["mismatches"]
    }


def test_the_offline_history_is_read_once_for_all_sampled_series() -> None:
    class Counting(NanDroppingSource):
        calls = 0

        def history(self, dataset: str, **kwargs: Any) -> pa.Table:
            Counting.calls += 1
            return super().history(dataset, **kwargs)

    ys = [1.0, 2.0, 3.0, 4.0]
    ids = ["a", "b", "c"]
    offline = Counting()
    for sid in ids:
        offline.add(DATASET, observation_table([sid] * 4, STARTS[-4:], ys), LOADED)
    online = FakeOnline({sid: _window(sid, ys) for sid in ids})
    obs = _skew(online, offline, k=3)
    assert obs.details["sampled"] == 3 and not obs.breached
    assert Counting.calls == 1


def test_mismatch_details_are_capped() -> None:
    ids = [f"s{i:02d}" for i in range(MAX_DETAIL_CELLS + 5)]
    online = FakeOnline({sid: _window(sid, [1.0, 2.0, 3.0, 4.0]) for sid in ids})
    offline = _offline({sid: [9.0, 9.0, 9.0, 9.0] for sid in ids})
    obs = _skew(online, offline, k=len(ids))
    assert obs.value == 4 * len(ids)
    assert len(obs.details["mismatches"]) == MAX_DETAIL_CELLS
    assert obs.details["truncated"] is True


def test_staleness_limit_defaults_to_twice_the_period_length() -> None:
    assert staleness_limit(_spec(), _grid(), T0 + timedelta(hours=1)) == timedelta(minutes=20)


def test_staleness_limit_prefers_the_spec_value() -> None:
    assert staleness_limit(_spec("3h"), _grid(), T0) == timedelta(hours=3)


@pytest.mark.parametrize("period", ["1h", "1d"])
def test_staleness_limit_follows_the_grid(period: str) -> None:
    grid = build_grid({"kind": "fixed", "every": period}, "UTC")
    got = staleness_limit(_spec(), grid, T0 + timedelta(days=5))
    assert got == 2 * (timedelta(hours=1) if period == "1h" else timedelta(days=1))
