"""The helpers shared by the M5 notebooks."""

from __future__ import annotations

import io
import json
import urllib.error
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from showcase.notebooks import m5_lib as lib

SPEC = lib.repo_root() / "showcase" / "specs" / "m5_ca1_units.yaml"


def _frame() -> pd.DataFrame:
    days = pd.date_range("2016-01-04", periods=14)  # a Monday start, two full weeks
    rows = [
        {"series_id": sid, "day": day, "y": float(y)}
        for sid, values in {"a": [0, 4] * 7, "b": [5] * 14}.items()
        for day, y in zip(days, values, strict=True)
    ]
    return pd.DataFrame(rows)


def test_series_summary_counts_series_rows_and_days() -> None:
    summary = lib.series_summary(_frame())

    assert (summary["series"], summary["rows"], summary["days"]) == (2, 28, 14)
    assert str(summary["first_day"]) == "2016-01-04"
    assert str(summary["last_day"]) == "2016-01-17"


def test_day_of_week_is_monday_first_with_the_mean_daily_total() -> None:
    by_day = lib.day_of_week(_frame())

    assert list(by_day.index) == lib.WEEKDAYS
    # a alternates 0 and 4 by day, so a weekday sees both across the two weeks: (5 + 9) / 2
    assert by_day.to_dict() == dict.fromkeys(lib.WEEKDAYS, 7.0)


def test_zero_share_and_top_series() -> None:
    frame = _frame()

    assert lib.zero_share(frame).to_dict() == {"a": 0.5, "b": 0.0}
    top = lib.top_series(frame, 1)
    assert list(top.index) == ["b"] and top.loc["b", "total"] == 70.0


def test_events_vs_sales_splits_event_and_snap_days() -> None:
    frame = _frame()
    days = sorted(frame["day"].unique())
    events = pd.DataFrame(
        {
            "day": days,
            "event_name_1": ["X"] + [None] * 13,
            "event_name_2": [None] * 14,
            "snap_CA": [1, 1] + [0] * 12,
        }
    )

    table = lib.events_vs_sales(frame, events).set_index("group")

    assert table.loc["event day", "days"] == 1
    assert table.loc["no event", "days"] == 13
    assert table.loc["SNAP day", "days"] == 2
    assert table.loc["SNAP day", "mean_units"] == pytest.approx(7.0)


def test_local_spec_reads_both_views_from_one_dataset() -> None:
    doc = lib.local_spec(SPEC, n_origins=2)

    assert doc["data"]["target"]["feature_view"] == lib.DATASET
    assert doc["data"]["features"]["history"] == {"feature_view": lib.DATASET, "column": "y"}
    assert doc["backtest"]["n_origins"] == 2


def test_missing_data_message_has_the_loader_command(tmp_path: Path) -> None:
    message = lib.missing_data_message(tmp_path / "m5.parquet")

    assert lib.LOAD_COMMAND in message


def test_load_events_is_none_when_the_file_is_missing(tmp_path: Path) -> None:
    assert lib.load_events(tmp_path / "nope.parquet") is None


def test_fetch_forecasts_without_a_key_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(lib.API_KEY_ENV, raising=False)

    with pytest.raises(lib.ApiUnavailable, match=lib.API_KEY_ENV):
        lib.fetch_forecasts("m5_ca1_units", [datetime(2016, 4, 3, tzinfo=UTC)], ["a"])


def test_fetch_forecasts_reports_an_unreachable_api(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(lib.urllib.request, "urlopen", refuse)

    with pytest.raises(lib.ApiUnavailable, match="cannot reach"):
        lib.fetch_forecasts("s", [datetime(2016, 4, 3, tzinfo=UTC)], ["a"], key="k")


def test_fetch_forecasts_sends_the_key_and_returns_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    page = {
        "items": [
            {
                "series_id": "a",
                "ds": "2016-04-03T07:00:00Z",
                "h": 1,
                "yhat": 2.0,
                "q10": 1.0,
                "q90": 3.0,
            }
        ]
    }

    def answer(request: Any, timeout: float) -> io.StringIO:
        seen.append(request)
        return io.StringIO(json.dumps(page))

    monkeypatch.setattr(lib.urllib.request, "urlopen", answer)
    origin = datetime(2016, 4, 3, 7, tzinfo=UTC)

    frame = lib.fetch_forecasts("s", [origin], ["a"], base_url="http://x:1/", key="secret")

    assert seen[0].get_header("X-api-key") == "secret"
    assert seen[0].full_url.startswith("http://x:1/v1/forecasts?spec=s&origin=")
    assert list(frame["series_id"]) == ["a"] and frame.loc[0, "origin"] == origin
