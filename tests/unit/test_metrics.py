"""Tests for peyto.metrics."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pytest

from peyto.metrics import bias, coverage, mae, mase, score_forecasts, skill, summarize, wape

T0 = datetime(2025, 1, 1, tzinfo=UTC)
D = [T0 + timedelta(days=i) for i in range(1, 4)]


def _fc(means: list[float], ds: list[datetime] = D, sid: str = "a", q: bool = False) -> pa.Table:
    data: dict[str, list[object]] = {
        "series_id": [sid] * len(ds),
        "origin": [T0] * len(ds),
        "ds": list(ds),
        "h": list(range(1, len(ds) + 1)),
        "mean": list(means),
    }
    if q:
        data["q10"] = [m - 1 for m in means]
        data["q90"] = [m + 1 for m in means]
    return pa.table(data)


def _act(ys: list[float], ds: list[datetime] = D, sid: str = "a") -> pa.Table:
    return pa.table({"series_id": [sid] * len(ds), "ds": list(ds), "y": list(ys)})


def test_wape_hand_computed() -> None:
    assert wape([10, 20], [12, 16]) == pytest.approx(6 / 30)


def test_wape_zero_denominator_is_nan() -> None:
    assert math.isnan(wape([0, 0], [1, 1]))


def test_wape_and_mae_ignore_nan_pairs() -> None:
    assert wape([10, math.nan, 10], [12, 5, 8]) == pytest.approx(0.2)
    assert mae([10, math.nan, 10], [12, 5, 8]) == pytest.approx(2.0)


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        wape([1, 2], [1])
    with pytest.raises(ValueError):
        coverage([1], [0, 0], [2, 2])


def test_coverage_inclusive_bounds() -> None:
    assert coverage([1, 2, 5], [1, 0, 0], [2, 1, 4]) == pytest.approx(1 / 3)


def test_skill_values() -> None:
    assert skill(0.1, 0.2) == pytest.approx(0.5)
    assert math.isnan(skill(0.1, 0.0))


def test_score_forecasts_drops_unmatched_and_computes_error() -> None:
    out = score_forecasts(_fc([1.0, 2.0, 3.0]), _act([2.0, 2.0], D[:2]))
    assert out.num_rows == 2
    assert out.column_names == ["series_id", "origin", "ds", "h", "y", "mean", "abs_err"]
    assert out["abs_err"].to_pylist() == [1.0, 0.0]


def test_score_forecasts_keeps_quantiles_when_present() -> None:
    out = score_forecasts(_fc([1.0, 2.0, 3.0], q=True), _act([1.0, 2.0, 3.0]))
    assert out.column_names[-3:] == ["q10", "q90", "abs_err"]


def test_summarize_without_quantiles_has_no_coverage() -> None:
    cells = score_forecasts(_fc([12.0, 8.0, 10.0]), _act([10.0, 10.0, 10.0]))
    res = summarize(cells, None)
    assert res["wape"] == pytest.approx(4 / 30)
    assert res["mae"] == pytest.approx(4 / 3)
    assert res["n_cells"] == 3
    assert "coverage80" not in res
    assert "skill_vs_snaive" not in res


def test_summarize_coverage_with_quantiles() -> None:
    cells = score_forecasts(_fc([10.0, 10.0, 20.0], q=True), _act([10.0, 10.5, 10.0]))
    assert summarize(cells, None)["coverage80"] == pytest.approx(2 / 3)


def test_skill_uses_only_intersection_of_cells() -> None:
    cells = score_forecasts(_fc([11.0, 11.0, 11.0]), _act([10.0, 10.0, 10.0]))
    # benchmark misses D[2]; on shared cells model wape 0.1, bench wape 0.2
    bench = score_forecasts(_fc([12.0, 12.0], D[:2]), _act([10.0, 10.0], D[:2]))
    assert summarize(cells, bench)["skill_vs_snaive"] == pytest.approx(0.5)


def test_score_forecasts_output_sorted_regardless_of_input_order() -> None:
    fc = pa.concat_tables([_fc([3.0, 2.0, 1.0], sid="b"), _fc([1.0, 2.0, 3.0], sid="a")])
    act = pa.concat_tables([_act([1.0, 2.0, 3.0], sid="b"), _act([1.0, 2.0, 3.0], sid="a")])
    out = score_forecasts(fc.take([5, 0, 3, 1, 4, 2]), act)
    assert out["series_id"].to_pylist() == ["a"] * 3 + ["b"] * 3
    assert out["ds"].to_pylist() == D + D


def test_bias_is_mean_of_yhat_minus_y_positive_when_over_forecast() -> None:
    assert bias([3.0, 5.0], [2.0, 7.0]) == pytest.approx(0.5, abs=1e-9)
    assert bias([1.0, 2.0], [3.0, 4.0]) == pytest.approx(2.0, abs=1e-9)


def test_bias_ignores_nan_pairs_and_all_nan_is_nan() -> None:
    assert bias([3.0, math.nan, 5.0], [2.0, 9.0, 7.0]) == pytest.approx(0.5, abs=1e-9)
    assert math.isnan(bias([math.nan], [1.0]))


def test_mase_hand_computed_for_season_1_and_2() -> None:
    history = [1.0, 2.0, 4.0, 7.0, 11.0]
    # forecast MAE = (|3-2| + |5-7|) / 2 = 1.5
    assert mase([3.0, 5.0], [2.0, 7.0], history, 1) == pytest.approx(1.5 / 2.5, abs=1e-9)
    # season 2 scale = (3 + 5 + 7) / 3 = 5
    assert mase([3.0, 5.0], [2.0, 7.0], history, 2) == pytest.approx(0.3, abs=1e-9)


def test_mase_degenerate_scales_are_nan() -> None:
    assert math.isnan(mase([1.0], [2.0], [5.0, 5.0, 5.0], 1))
    assert math.isnan(mase([1.0], [2.0], [1.0, 2.0], 2))
    with pytest.raises(ValueError, match="season"):
        mase([1.0], [2.0], [1.0, 2.0, 3.0], 0)
