"""FeastFeatureSource specifics: caller-supplied periods and entity-frame table hygiene."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from feast import FeatureStore
from testcontainers.community.postgres import PostgresContainer

from peyto.features.feast import FeastFeatureSource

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
    feast_store: FeatureStore,
    postgres_container: PostgresContainer,
    features_db: str,
    features_conns: dict[str, psycopg.Connection[Any]],
) -> FeastFeatureSource:
    conns = features_conns
    conns["super"].execute("TRUNCATE features.target_values")
    for i in range(3):
        conns["loader"].execute(
            "INSERT INTO features.target_values (entity_id, target_ts, y, event_timestamp)"
            " VALUES ('a', %s, %s, %s)",
            ((T0 + i * DAY).isoformat(), float(i), KNOWN),
        )

    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=postgres_container.get_container_host_ip(),
            port=int(postgres_container.get_exposed_port(5432)),
            user="feature_reader",
            dbname=features_db,
            autocommit=True,
        )

    return FeastFeatureSource(feast_store, connect)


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
