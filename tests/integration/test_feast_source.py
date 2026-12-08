"""FeastFeatureSource specifics: caller-supplied periods and entity-frame table hygiene."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from peyto.features.feast import FeastFeatureSource
from peyto.features.port import observation_table
from peyto.features.postgres import load_feast_observations

DATASET = "target_values"
T0 = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
KNOWN = datetime(2026, 2, 1, tzinfo=UTC)
LEAKED_SQL = (
    "SELECT count(*) FROM information_schema.tables"
    " WHERE table_schema = 'features' AND table_name LIKE 'feast\\_entity\\_df\\_%'"
)


@pytest.fixture
def source(
    feast_source_for: Callable[..., FeastFeatureSource],
    features_conns: dict[str, psycopg.Connection[Any]],
) -> FeastFeatureSource:
    features_conns["super"].execute("TRUNCATE features.target_values")
    rows = observation_table(["a"] * 3, [T0 + i * DAY for i in range(3)], [0.0, 1.0, 2.0])
    load_feast_observations(features_conns["loader"], rows, KNOWN)
    return feast_source_for("feature_reader")


def _leaked(conn: psycopg.Connection[Any]) -> int:
    row = conn.execute(LEAKED_SQL).fetchone()  # type: ignore[arg-type]
    assert row is not None
    return int(row[0])


def test_reads_leave_no_entity_frame_tables(
    source: FeastFeatureSource, features_conns: dict[str, psycopg.Connection[Any]]
) -> None:
    for _ in range(2):
        source.history(DATASET, start=None, end=T0 + 5 * DAY, as_of=KNOWN)
    assert _leaked(features_conns["super"]) == 0


def test_leak_check_sees_a_stray_table(features_conns: dict[str, psycopg.Connection[Any]]) -> None:
    conn = features_conns["super"]
    conn.execute("CREATE TABLE features.feast_entity_df_probe (x int)")
    try:
        assert _leaked(conn) == 1
    finally:
        conn.execute("DROP TABLE features.feast_entity_df_probe")


def test_explicit_periods_limit_the_entity_frame(source: FeastFeatureSource) -> None:
    got = source.history(
        DATASET,
        start=T0,
        end=T0 + DAY,
        as_of=KNOWN,
        periods=[T0, T0 + DAY, T0 + 2 * DAY, T0 + 9 * DAY],
    )
    assert got.column("ds").to_pylist() == [T0, T0 + DAY]


def test_periods_without_values_are_dropped(source: FeastFeatureSource) -> None:
    got = source.history(DATASET, start=None, end=T0 + 9 * DAY, as_of=KNOWN, periods=[T0 + 9 * DAY])
    assert got.num_rows == 0
