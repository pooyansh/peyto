"""FeatureSource contract against in-memory, Postgres and Feast adapters, plus role grants."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pyarrow as pa
import pytest

from peyto.features import FeatureSource, InMemoryFeatureSource
from peyto.features.port import OBSERVATION_SCHEMA, observation_table
from peyto.features.postgres import PostgresFeatureSource, load_observations

T0 = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
LOAD1 = datetime(2026, 2, 1, tzinfo=UTC)
LOAD2 = datetime(2026, 3, 1, tzinfo=UTC)
# The Feast adapter reads the feature view of this name (see peyto.feast_repo).
DATASET = "target_values"

Loader = Callable[[str, pa.Table, datetime], None]


def _tbl(rows: list[tuple[str, int, float]]) -> pa.Table:
    return observation_table(
        [r[0] for r in rows], [T0 + r[1] * DAY for r in rows], [r[2] for r in rows]
    )


@pytest.fixture(params=["memory", "postgres", "feast"])
def source(
    request: pytest.FixtureRequest,
    features_conns: dict[str, psycopg.Connection[Any]],
) -> Iterator[tuple[FeatureSource, Loader]]:
    if request.param == "memory":
        mem = InMemoryFeatureSource()
        yield mem, mem.add
        return
    loader = features_conns["loader"]
    features_conns["super"].execute("TRUNCATE features.observations, features.target_values")
    if request.param == "feast":
        yield _feast_source(request, loader)
        return

    def load(dataset: str, table: pa.Table, loaded_at: datetime) -> None:
        load_observations(loader, dataset, table, loaded_at=loaded_at)

    yield PostgresFeatureSource(features_conns["reader"]), load


def _feast_source(
    request: pytest.FixtureRequest, loader: psycopg.Connection[Any]
) -> tuple[FeatureSource, Loader]:
    from peyto.features.feast import FeastFeatureSource

    store = request.getfixturevalue("feast_store")
    container = request.getfixturevalue("postgres_container")
    database = request.getfixturevalue("features_db")

    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=container.get_container_host_ip(),
            port=int(container.get_exposed_port(5432)),
            user="feature_reader",
            dbname=database,
            autocommit=True,
        )

    def load(dataset: str, table: pa.Table, loaded_at: datetime) -> None:
        rows = [
            (sid, ds.isoformat(), y, loaded_at)
            for sid, ds, y in zip(
                table.column("series_id").to_pylist(),
                table.column("ds").to_pylist(),
                table.column("y").to_pylist(),
                strict=True,
            )
        ]
        with loader.cursor() as cur:
            cur.executemany(
                "INSERT INTO features.target_values (entity_id, target_ts, y, event_timestamp)"
                " VALUES (%s, %s, %s, %s)",
                rows,
            )

    return FeastFeatureSource(store, connect), load


@pytest.fixture
def seeded(source: tuple[FeatureSource, Loader]) -> tuple[FeatureSource, Loader]:
    src, load = source
    load(DATASET, _tbl([("b", 0, 1.0), ("a", 1, 2.0), ("a", 0, 3.0), ("a", 2, 4.0)]), LOAD1)
    return src, load


def test_correction_invisible_before_and_visible_after_loaded_at(
    seeded: tuple[FeatureSource, Loader],
) -> None:
    src, load = seeded
    load(DATASET, _tbl([("a", 0, 99.0)]), LOAD2)
    before = src.history(DATASET, start=None, end=T0 + 5 * DAY, as_of=LOAD1)
    after = src.history(DATASET, start=None, end=T0 + 5 * DAY, as_of=LOAD2)
    assert before.column("y").to_pylist() == [3.0, 2.0, 4.0, 1.0]
    assert after.column("y").to_pylist() == [99.0, 2.0, 4.0, 1.0]


def test_bounds_are_inclusive(seeded: tuple[FeatureSource, Loader]) -> None:
    got = seeded[0].history(DATASET, start=T0 + DAY, end=T0 + 2 * DAY, as_of=LOAD2)
    assert got.column("ds").to_pylist() == [T0 + DAY, T0 + 2 * DAY]


def test_series_filter(seeded: tuple[FeatureSource, Loader]) -> None:
    got = seeded[0].history(DATASET, start=None, end=T0 + 5 * DAY, as_of=LOAD2, series=["b"])
    assert got.column("series_id").to_pylist() == ["b"]


def test_output_sorted_with_exact_schema(seeded: tuple[FeatureSource, Loader]) -> None:
    got = seeded[0].history(DATASET, start=None, end=T0 + 5 * DAY, as_of=LOAD2)
    assert got.schema == OBSERVATION_SCHEMA
    assert got.column("series_id").to_pylist() == ["a", "a", "a", "b"]
    assert got.column("ds").to_pylist() == [T0, T0 + DAY, T0 + 2 * DAY, T0]


def test_series_respects_as_of(seeded: tuple[FeatureSource, Loader]) -> None:
    src, load = seeded
    load(DATASET, _tbl([("c", 0, 1.0)]), LOAD2)
    assert src.series(DATASET, as_of=LOAD1) == ("a", "b")
    assert src.series(DATASET, as_of=LOAD2) == ("a", "b", "c")


def test_empty_result_has_schema(seeded: tuple[FeatureSource, Loader]) -> None:
    got = seeded[0].history("unknown_view", start=None, end=T0, as_of=LOAD2)
    assert got.num_rows == 0
    assert got.schema == OBSERVATION_SCHEMA


def test_load_observations_returns_row_count(
    features_conns: dict[str, psycopg.Connection[Any]],
) -> None:
    features_conns["super"].execute("TRUNCATE features.observations")
    n = load_observations(features_conns["loader"], DATASET, _tbl([("a", 0, 1.0), ("a", 1, 2.0)]))
    assert n == 2


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE features.observations SET y = 0",
        "DELETE FROM features.observations",
    ],
)
def test_feature_loader_cannot_update_or_delete(
    features_conns: dict[str, psycopg.Connection[Any]], sql: str
) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        features_conns["loader"].execute(sql)


def test_feature_reader_cannot_insert(
    features_conns: dict[str, psycopg.Connection[Any]],
) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        features_conns["reader"].execute(
            "INSERT INTO features.observations (dataset, series_id, ds, y) "
            "VALUES ('d', 'a', now(), 1)"
        )
