from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pyarrow as pa

from peyto.features import FeatureSource, InMemoryFeatureSource
from peyto.features.port import OBSERVATION_SCHEMA, observation_table

T0 = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
LOAD1 = datetime(2026, 2, 1, tzinfo=UTC)
LOAD2 = datetime(2026, 3, 1, tzinfo=UTC)


def _tbl(rows: list[tuple[str, int, float]]) -> pa.Table:
    return observation_table(
        [r[0] for r in rows], [T0 + r[1] * DAY for r in rows], [r[2] for r in rows]
    )


def _src() -> InMemoryFeatureSource:
    src = InMemoryFeatureSource()
    src.add("d", _tbl([("b", 0, 1.0), ("a", 1, 2.0), ("a", 0, 3.0), ("a", 2, 4.0)]), LOAD1)
    return src


def test_satisfies_protocol() -> None:
    src: FeatureSource = InMemoryFeatureSource()
    assert src is not None


def test_correction_invisible_before_and_visible_after_loaded_at() -> None:
    src = _src()
    src.add("d", _tbl([("a", 0, 99.0)]), LOAD2)
    before = src.history("d", start=None, end=T0 + 5 * DAY, as_of=LOAD1)
    after = src.history("d", start=None, end=T0 + 5 * DAY, as_of=LOAD2)
    assert before.column("y").to_pylist() == [3.0, 2.0, 4.0, 1.0]
    assert after.column("y").to_pylist() == [99.0, 2.0, 4.0, 1.0]


def test_bounds_are_inclusive() -> None:
    got = _src().history("d", start=T0 + DAY, end=T0 + 2 * DAY, as_of=LOAD2)
    assert got.column("ds").to_pylist() == [T0 + DAY, T0 + 2 * DAY]


def test_series_filter() -> None:
    got = _src().history("d", start=None, end=T0 + 5 * DAY, as_of=LOAD2, series=["b"])
    assert got.column("series_id").to_pylist() == ["b"]


def test_output_sorted_with_exact_schema() -> None:
    got = _src().history("d", start=None, end=T0 + 5 * DAY, as_of=LOAD2)
    assert got.schema == OBSERVATION_SCHEMA
    assert got.column("series_id").to_pylist() == ["a", "a", "a", "b"]
    assert got.column("ds").to_pylist() == [T0, T0 + DAY, T0 + 2 * DAY, T0]


def test_series_respects_as_of() -> None:
    src = _src()
    src.add("d", _tbl([("c", 0, 1.0)]), LOAD2)
    assert src.series("d", as_of=LOAD1) == ("a", "b")
    assert src.series("d", as_of=LOAD2) == ("a", "b", "c")


def test_empty_result_has_schema() -> None:
    got = _src().history("other", start=None, end=T0, as_of=LOAD2)
    assert got.num_rows == 0
    assert got.schema == OBSERVATION_SCHEMA
