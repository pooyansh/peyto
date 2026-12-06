"""Tests for the seasonal naive benchmark."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from pydantic import ValidationError

from peyto.contracts import ArtifactManifest, ForecastInputs, InsufficientHistoryError
from peyto.plugins.seasonal_naive import SeasonalNaive, SeasonalNaiveParams
from peyto.testing import MARKET_TZ, history_table, make_inputs, session_market_grid
from peyto.timegrid import DurationLag, FixedGrid

_QS = (0.1, 0.5, 0.9)


def _daily_inputs(values: list[float], horizon: int = 7, gap: int = 0) -> ForecastInputs:
    n = len(values)
    start = datetime(2026, 12, 1, tzinfo=UTC)
    ds = [start + timedelta(days=i) for i in range(n)]
    origin = ds[-1]
    first = n + gap
    targets = tuple(start + timedelta(days=first + i) for i in range(horizon))
    return ForecastInputs(
        history=history_table(["a"] * n, ds, values),
        origin=origin,
        targets=targets,
        steps_ahead=tuple(range(gap + 1, gap + horizon + 1)),
    )


def _predict(inputs: ForecastInputs, params: SeasonalNaiveParams | None = None) -> dict[str, list]:
    model = SeasonalNaive(params).fit(inputs)
    return model.predict(inputs, quantiles=_QS).table.to_pydict()


def test_mean_repeats_last_season() -> None:
    out = _predict(
        _daily_inputs([float(i) for i in range(1, 11)]), SeasonalNaiveParams(season_length=5)
    )
    assert out["mean"] == [6, 7, 8, 9, 10, 6, 7]


def test_ds_and_h_match_inputs_and_gap_shifts_means() -> None:
    values = [float(i) for i in range(1, 11)]
    base = _daily_inputs(values)
    gapped = _daily_inputs(values, gap=2)
    out = _predict(gapped)
    assert out["h"] == [3, 4, 5, 6, 7, 8, 9]
    assert out["ds"] == list(gapped.targets)
    assert out["mean"][:3] == _predict(base)["mean"][2:5]


def test_quantiles_ordered_on_noisy_data() -> None:
    out = _predict(make_inputs(seed=4, horizon=12))
    assert all(a <= b <= c for a, b, c in zip(out["q10"], out["q50"], out["q90"], strict=True))


def test_constant_series_all_quantiles_equal_mean() -> None:
    out = _predict(_daily_inputs([3.0] * 12))
    assert out["q10"] == out["mean"] == out["q50"] == out["q90"]


def test_short_series_raises_insufficient_history() -> None:
    with pytest.raises(InsufficientHistoryError):
        _predict(_daily_inputs([1.0, 2.0, 3.0]))


@pytest.mark.parametrize(
    "bad", [{"season_length": 0}, {"bogus": 1}, {"season_length": {"every": "x"}}]
)
def test_params_reject_invalid(bad: dict) -> None:
    with pytest.raises(ValidationError):
        SeasonalNaiveParams(**bad)


def test_params_accept_duration_spec() -> None:
    params = SeasonalNaiveParams(season_length={"every": "1d"})  # type: ignore[arg-type]
    assert params.season_length == DurationLag(timedelta(days=1))
    assert params.model_dump(mode="json") == {"season_length": {"every": "1d"}}


@pytest.mark.parametrize("saved", [5, {"every": "1d"}])
def test_load_accepts_previously_saved_params(tmp_path: Path, saved: object) -> None:
    (tmp_path / "params.json").write_text(json.dumps({"season_length": saved}), "utf-8")
    manifest = ArtifactManifest({"params": "params.json"}, "seasonal_naive", "0.1.0", {})
    loaded = SeasonalNaive.load(str(tmp_path), manifest)
    assert loaded.params.model_dump(mode="json") == {"season_length": saved}


def test_save_load_predict_is_identical(tmp_path) -> None:  # type: ignore[no-untyped-def]
    inputs = make_inputs(seed=2)
    model = SeasonalNaive(SeasonalNaiveParams(season_length=3)).fit(inputs)
    manifest = model.save(str(tmp_path))
    assert manifest.files == {"params": "params.json"}
    loaded = SeasonalNaive.load(str(tmp_path), manifest)
    assert loaded.predict(inputs, quantiles=_QS).table.equals(
        model.predict(inputs, quantiles=_QS).table
    )


def test_save_creates_missing_directory(tmp_path: Path) -> None:
    inputs = make_inputs(seed=2)
    model = SeasonalNaive().fit(inputs)
    directory = tmp_path / "nested" / "model"
    manifest = model.save(str(directory))
    loaded = SeasonalNaive.load(str(directory), manifest)
    assert loaded.predict(inputs, quantiles=_QS).table.equals(
        model.predict(inputs, quantiles=_QS).table
    )


def test_fixed_ten_minute_grid() -> None:
    inputs = make_inputs(FixedGrid(timedelta(minutes=10), "UTC"), horizon=6, n_series=2)
    table = SeasonalNaive().fit(inputs).predict(inputs, quantiles=_QS).table
    assert table.num_rows == 12
    assert np.isfinite(np.asarray(table["mean"])).all()


def test_duration_season_on_session_calendar_matches_previous_day() -> None:
    grid = session_market_grid()
    origin_end = datetime(2026, 12, 7, 22, tzinfo=UTC)  # after Monday close
    periods = grid.periods(datetime(2026, 12, 1, tzinfo=UTC), origin_end)
    tz = ZoneInfo(MARKET_TZ)

    def minute_of_day(p: datetime) -> float:
        loc = p.astimezone(tz)
        return float(loc.hour * 60 + loc.minute)

    ds = [p.start for p in periods]
    history = history_table(["a"] * len(ds), ds, [minute_of_day(d) for d in ds])
    targets = tuple(
        p.start
        for p in grid.periods(
            datetime(2026, 12, 8, 12, tzinfo=UTC), datetime(2026, 12, 9, 3, tzinfo=UTC)
        )
    )
    inputs = ForecastInputs(
        history=history,
        origin=ds[-1],
        targets=targets,
        steps_ahead=tuple(range(1, len(targets) + 1)),
        tz=MARKET_TZ,
    )
    params = SeasonalNaiveParams(season_length={"every": "1d"})
    out = SeasonalNaive(params).fit(inputs).predict(inputs, quantiles=_QS).table.to_pydict()
    assert len(out["mean"]) == len(targets) > 30
    assert out["mean"] == [minute_of_day(t) for t in targets]


def test_duplicate_history_row_does_not_change_duration_season_forecast() -> None:
    inputs = _daily_inputs([float(v) for v in range(1, 21)], horizon=3)
    params = SeasonalNaiveParams(season_length=DurationLag(timedelta(days=2)))
    base = _predict(inputs, params)
    rows = inputs.history.take([*range(inputs.history.num_rows), 7])
    dup = ForecastInputs(
        history=rows,
        origin=inputs.origin,
        targets=inputs.targets,
        steps_ahead=inputs.steps_ahead,
    )
    assert _predict(dup, params) == base
