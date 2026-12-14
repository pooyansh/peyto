"""M5 loader: subsetting, the day mapping and the time columns, on a recorded tiny fixture."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from peyto.features.load import read_observation_file
from showcase.data.common import DownloadError, download, write_observations
from showcase.data.m5 import build_events, build_observations, main

FIXTURES = Path(__file__).parents[2] / "fixtures" / "showcase"
CALENDAR = FIXTURES / "m5_calendar.csv"
SALES = FIXTURES / "m5_sales.csv"


def _rows(**kw: object) -> list[dict[str, object]]:
    return build_observations(CALENDAR, SALES, **kw).to_pylist()  # type: ignore[arg-type]


def test_store_subset_keeps_the_top_items_by_total_units_named_item_underscore_store() -> None:
    rows = _rows(store="CA_1", top=2)
    assert {r["series_id"] for r in rows} == {"FOODS_1_002_CA_1", "HOBBIES_1_001_CA_1"}
    assert len(rows) == 2 * 7


def test_other_stores_are_excluded_unless_every_store_is_asked_for() -> None:
    only_ca = {r["series_id"] for r in _rows(store="CA_1", top=None)}
    everything = {r["series_id"] for r in _rows(store=None, top=None)}
    assert "FOODS_1_001_TX_1" not in only_ca
    assert "FOODS_1_001_TX_1" in everything
    assert len(only_ca) == 4


def test_d_columns_map_to_calendar_dates_and_values_follow() -> None:
    rows = [r for r in _rows(store="CA_1", top=None) if r["series_id"] == "FOODS_1_001_CA_1"]
    assert [r["y"] for r in rows] == [1.0, 2.0, 0.0, 1.0, 3.0, 0.0, 1.0]


def test_ds_is_local_midnight_in_los_angeles_across_the_dst_change() -> None:
    rows = [r for r in _rows(store="CA_1", top=1) if r["series_id"] == "FOODS_1_002_CA_1"]
    starts = [r["ds"] for r in rows]
    assert starts[0] == datetime(2016, 3, 10, 8, tzinfo=UTC)  # PST, UTC-8
    assert starts[2] == datetime(2016, 3, 12, 8, tzinfo=UTC)
    assert starts[3] == datetime(2016, 3, 13, 8, tzinfo=UTC)  # the change happens at 02:00
    assert starts[4] == datetime(2016, 3, 14, 7, tzinfo=UTC)  # PDT, UTC-7


def test_event_timestamp_is_the_next_local_midnight() -> None:
    rows = _rows(store="CA_1", top=1)
    assert rows[0]["event_timestamp"] == datetime(2016, 3, 11, 8, tzinfo=UTC)
    assert rows[3]["event_timestamp"] == datetime(2016, 3, 14, 7, tzinfo=UTC)  # across the change


def test_unknown_store_is_an_error() -> None:
    with pytest.raises(ValueError, match="no rows for store"):
        build_observations(CALENDAR, SALES, store="WI_9", top=None)


def test_the_output_is_accepted_by_the_peyto_load_reader(tmp_path: Path) -> None:
    path = tmp_path / "m5.parquet"
    write_observations(build_observations(CALENDAR, SALES, store="CA_1", top=None), path)
    batches = read_observation_file(path, datetime(2026, 1, 1, tzinfo=UTC))
    assert sum(t.num_rows for _, t in batches) == 4 * 7
    assert batches[0][0] == datetime(2016, 3, 11, 8, tzinfo=UTC)


def test_events_table_has_names_types_snap_flags_and_nulls_where_there_is_no_event() -> None:
    events = build_events(CALENDAR)
    rows = events.to_pylist()
    assert events.num_rows == 8
    assert rows[0]["event_name_1"] is None
    assert rows[3]["event_name_1"] == "DaylightSavingStarts"
    assert rows[5]["event_type_2"] == "Cultural"
    assert [r["snap_CA"] for r in rows[:3]] == [0, 1, 1]
    assert rows[0]["ds"] == datetime(2016, 3, 10, 8, tzinfo=UTC)


def test_write_observations_rejects_a_table_with_the_wrong_schema(tmp_path: Path) -> None:
    table = build_observations(CALENDAR, SALES).drop_columns(["y"])
    with pytest.raises(ValueError, match="schema"):
        write_observations(table, tmp_path / "bad.parquet")


def test_download_refuses_non_https_urls(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="https"):
        download("http://example.com/x.csv", tmp_path / "x.csv")


def test_download_reuses_a_cached_file_with_the_right_checksum(tmp_path: Path) -> None:
    cached = tmp_path / "calendar.csv"
    cached.write_text("hello")
    # md5("hello"); a matching cached file is returned without any network access
    assert download("https://invalid.example/x", cached, md5="5d41402abc4b2a76b9719d911017c592")


def test_cli_writes_observations_and_events_from_cached_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from showcase.data import m5

    monkeypatch.setattr(m5, "fetch", lambda cache_dir: m5.M5Source(CALENDAR, SALES))
    out = tmp_path / "m5.parquet"
    assert main(["--out", str(out), "--store", "CA_1", "--top", "2"]) == 0
    assert pq.read_table(out).num_rows == 2 * 7
    assert pq.read_table(tmp_path / "m5_events.parquet").num_rows == 8
