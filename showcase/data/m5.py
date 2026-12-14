"""M5 (Walmart unit sales) from Zenodo to observation Parquet files.

Source: Zenodo record 10.5281/zenodo.10203108, a copy of the Kaggle "M5 Forecasting -
Accuracy" data (research and demo use only; never redistribute). Only ``calendar.csv`` and
``sales_train_evaluation.csv`` are used. Output:

* observations (``series_id``, ``ds``, ``y``, ``event_timestamp``) of a store's top items, or of
  every series with ``--full``; ``ds`` is local midnight of the day in America/Los_Angeles as UTC
  (the period start of a daily grid in that zone) and ``event_timestamp`` the next local midnight,
  when the day's total is known;
* ``m5_events.parquet``: event names and types and the SNAP flags per day (a fixture for later
  known-future inputs).

Run: ``uv run python -m showcase.data.m5 --out showcase/out/m5.parquet``.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from showcase.data.common import (
    CACHE_DIR,
    download,
    local_midnight_utc,
    next_day_midnight_utc,
    write_observations,
)

__all__ = ["M5Source", "build_events", "build_observations", "fetch", "main"]

TZ = "America/Los_Angeles"
RECORD_URL = "https://zenodo.org/api/records/10203108/files"
# md5 as published by the Zenodo record API (https://zenodo.org/api/records/10203108).
CALENDAR = ("calendar.csv", "3ffeab2991b0c8e861d008b39ea4c95c")
SALES = ("sales_train_evaluation.csv", "b806dfc9f30a745102b708c09951f6aa")
DEFAULT_STORE = "CA_1"
DEFAULT_TOP = 200
_DAY_PREFIX = "d_"
_EVENT_COLUMNS = ("event_name_1", "event_type_1", "event_name_2", "event_type_2")
_SNAP_COLUMNS = ("snap_CA", "snap_TX", "snap_WI")
_US: pa.DataType = pa.timestamp("us", tz="UTC")
_OBSERVATIONS = pa.schema(
    [
        ("series_id", pa.string()),
        ("ds", _US),
        ("y", pa.float64()),
        ("event_timestamp", _US),
    ]
)


@dataclass(frozen=True)
class M5Source:
    """Paths of the two downloaded M5 files."""

    calendar: Path
    sales: Path


def fetch(cache_dir: Path = CACHE_DIR) -> M5Source:
    """Download (or reuse) and verify the M5 files under ``cache_dir``."""
    paths = [
        download(f"{RECORD_URL}/{name}/content", cache_dir / "m5" / name, md5=md5)
        for name, md5 in (CALENDAR, SALES)
    ]
    return M5Source(calendar=paths[0], sales=paths[1])


def _read_calendar(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _top_rows(totals: npt.NDArray[np.float64], ids: list[str], top: int | None) -> list[int]:
    """Row indices of the ``top`` largest totals (ties by id), ordered by series id."""
    by_id = sorted(range(len(ids)), key=lambda i: ids[i])
    if top is not None and top < len(by_id):
        # sorted() is stable, so equal totals keep their id order.
        by_id = sorted(by_id, key=lambda i: -totals[i])[:top]
        by_id.sort(key=lambda i: ids[i])
    return by_id


def build_observations(
    calendar_csv: Path,
    sales_csv: Path,
    *,
    store: str | None = DEFAULT_STORE,
    top: int | None = DEFAULT_TOP,
) -> pa.Table:
    """Observation table of daily unit sales.

    Args:
        calendar_csv: M5 ``calendar.csv`` (maps ``d_N`` to a date).
        sales_csv: M5 ``sales_train_evaluation.csv``: a row per item and store, a column per day.
        store: Keep only this ``store_id``; ``None`` keeps every store.
        top: Keep this many series with the largest total units (ties broken by id); ``None``
            keeps all.

    Returns:
        A table with ``series_id`` (``item_id + "_" + store_id``), ``ds``, ``y`` and
        ``event_timestamp``, ordered by series and day.

    Raises:
        ValueError: If the store has no rows or a sales day is missing from the calendar.
    """
    dates = {row["d"]: date.fromisoformat(row["date"]) for row in _read_calendar(calendar_csv)}
    sales = pacsv.read_csv(sales_csv)
    if store is not None:
        sales = sales.filter(pc.equal(sales["store_id"], pa.scalar(store)))
    if sales.num_rows == 0:
        raise ValueError(f"no rows for store {store!r}")
    day_columns = [c for c in sales.column_names if c.startswith(_DAY_PREFIX)]
    unknown = [c for c in day_columns if c not in dates]
    if unknown:
        raise ValueError(f"sales days missing from the calendar: {unknown[:3]}")
    units = np.column_stack([sales[c].to_numpy() for c in day_columns]).astype(np.float64)
    ids = [
        f"{item}_{shop}"
        for item, shop in zip(
            sales["item_id"].to_pylist(), sales["store_id"].to_pylist(), strict=True
        )
    ]
    keep = _top_rows(units.sum(axis=1), ids, top)
    days = [dates[c] for c in day_columns]
    n_days = len(days)
    starts = _micros([local_midnight_utc(d, TZ) for d in days])
    known = _micros([next_day_midnight_utc(d, TZ) for d in days])
    kept_ids = pa.array([ids[i] for i in keep], pa.string())
    return pa.table(
        {
            "series_id": pa.DictionaryArray.from_arrays(
                np.repeat(np.arange(len(keep), dtype=np.int32), n_days), kept_ids
            ).cast(pa.string()),
            "ds": pa.array(np.tile(starts, len(keep)), pa.int64()).cast(_US),
            "y": pa.array(units[keep].ravel(), pa.float64()),
            "event_timestamp": pa.array(np.tile(known, len(keep)), pa.int64()).cast(_US),
        },
        schema=_OBSERVATIONS,
    )


def _micros(moments: list[datetime]) -> npt.NDArray[np.int64]:
    """Aware datetimes as int64 microseconds since the Unix epoch."""
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    return np.array([(m - epoch) // timedelta(microseconds=1) for m in moments], dtype=np.int64)


def build_events(calendar_csv: Path) -> pa.Table:
    """Per-day events and SNAP flags from ``calendar.csv``.

    Returns:
        ``ds`` (local midnight as UTC), ``date``, the event name and type columns (null when
        there is none) and the SNAP flags as small ints.
    """
    rows = _read_calendar(calendar_csv)
    days = [date.fromisoformat(r["date"]) for r in rows]
    columns: dict[str, Any] = {
        "ds": pa.array([local_midnight_utc(d, TZ) for d in days], _US),
        "date": pa.array(days, pa.date32()),
    }
    for name in _EVENT_COLUMNS:
        columns[name] = pa.array([r[name] or None for r in rows], pa.string())
    for name in _SNAP_COLUMNS:
        columns[name] = pa.array([int(r[name]) for r in rows], pa.int8())
    return pa.table(columns)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Load M5 unit sales into observation Parquet.")
    parser.add_argument("--out", type=Path, default=Path("showcase/out/m5.parquet"))
    parser.add_argument("--events-out", type=Path, default=None, help="default: m5_events.parquet")
    parser.add_argument("--store", default=DEFAULT_STORE, help="store_id to keep")
    parser.add_argument(
        "--top", type=_positive, default=DEFAULT_TOP, help="top N series by total units"
    )
    parser.add_argument("--full", action="store_true", help="all stores and items")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Download, subset and write the observation and event files; print their sizes."""
    args = _parser().parse_args(argv)
    source = fetch(args.cache_dir)
    table = build_observations(
        source.calendar,
        source.sales,
        store=None if args.full else args.store,
        top=None if args.full else args.top,
    )
    rows = write_observations(table, args.out)
    events_path = args.events_out or args.out.with_name("m5_events.parquet")
    events = build_events(source.calendar)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(events, events_path)
    ds = table["ds"]
    print(
        f"{args.out}: {rows} rows, {pc.count_distinct(table['series_id']).as_py()} series, "
        f"{pc.min(ds).as_py():%Y-%m-%d %H:%M} .. {pc.max(ds).as_py():%Y-%m-%d %H:%M} UTC "
        "(period starts)"
    )
    print(f"{events_path}: {events.num_rows} days")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
