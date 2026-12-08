"""target_recent: the SQL builder, its Feast view, and materialization of it."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from feast import FeatureStore

from peyto.features.feast import FeastFeatureSource
from peyto.features.keys import target_key
from peyto.features.port import observation_table
from peyto.features.postgres import load_feast_observations

Db = dict[str, psycopg.Connection[Any]]
DATASET = "target_values"
T0 = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
LOADED = datetime(2026, 1, 20, tzinfo=UTC)
AS_OF = datetime(2026, 2, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _clean(features_conns: Db, feast_store: FeatureStore) -> None:
    features_conns["super"].execute(
        "TRUNCATE features.target_values, features.target_recent, online.peyto_target_recent"
    )


@pytest.fixture
def source(feast_source_for: Callable[..., FeastFeatureSource]) -> FeastFeatureSource:
    return feast_source_for("feast_worker")


def _load(conn: psycopg.Connection[Any], sid: str, ys: list[float], known: datetime) -> None:
    ds = [T0 + i * DAY for i in range(len(ys))]
    load_feast_observations(conn, observation_table([sid] * len(ys), ds, ys), known)


def _rows(conn: psycopg.Connection[Any]) -> dict[tuple[str, datetime], tuple[list[float], str]]:
    rows = conn.execute(
        "SELECT entity_id, event_timestamp, y_window, window_end FROM features.target_recent"
    ).fetchall()
    return {(r[0], r[1]): (r[2], r[3]) for r in rows}


def test_rebuild_keeps_the_last_values_in_order_and_the_newest_period_key(
    features_conns: Db, source: FeastFeatureSource
) -> None:
    _load(features_conns["loader"], "a", [1.0, 2.0, 3.0, 4.0, 5.0], LOADED)
    _load(features_conns["loader"], "b", [10.0, 20.0], LOADED)

    counts = source.rebuild_recent({DATASET: 3}, AS_OF)

    assert counts == {DATASET: 2}
    rows = _rows(features_conns["super"])
    assert rows[("a", AS_OF)] == ([3.0, 4.0, 5.0], target_key(T0 + 4 * DAY))
    ds_window = (
        features_conns["super"]
        .execute("SELECT ds_window FROM features.target_recent WHERE entity_id = 'a'")
        .fetchone()
    )
    assert ds_window == ([target_key(T0 + i * DAY) for i in (2, 3, 4)],)
    assert rows[("b", AS_OF)] == ([10.0, 20.0], target_key(T0 + DAY))


def test_a_correction_loaded_later_shows_in_the_next_rebuild_only(
    features_conns: Db, source: FeastFeatureSource
) -> None:
    _load(features_conns["loader"], "a", [1.0, 2.0, 3.0], LOADED)
    first = AS_OF
    source.rebuild_recent({DATASET: 3}, first)
    second = AS_OF + DAY
    load_feast_observations(
        features_conns["loader"],
        observation_table(["a"], [T0 + 2 * DAY], [99.0]),
        first + timedelta(hours=1),
    )
    source.rebuild_recent({DATASET: 3}, second)

    rows = _rows(features_conns["super"])
    assert rows[("a", first)][0] == [1.0, 2.0, 3.0]
    assert rows[("a", second)][0] == [1.0, 2.0, 99.0]


def test_a_rebuild_at_the_same_as_of_is_idempotent(
    features_conns: Db, source: FeastFeatureSource
) -> None:
    _load(features_conns["loader"], "a", [1.0, 2.0], LOADED)
    source.rebuild_recent({DATASET: 2}, AS_OF)
    assert source.rebuild_recent({DATASET: 2}, AS_OF) == {DATASET: 0}
    assert len(_rows(features_conns["super"])) == 1


def test_nan_inside_a_window_survives_the_rebuild(
    features_conns: Db, source: FeastFeatureSource
) -> None:
    _load(features_conns["loader"], "a", [1.0, math.nan, 3.0], LOADED)
    source.rebuild_recent({DATASET: 3}, AS_OF)
    window = _rows(features_conns["super"])[("a", AS_OF)][0]
    assert window[0] == 1.0 and math.isnan(window[1]) and window[2] == 3.0


def test_unknown_datasets_and_a_missing_view_are_skipped(source: FeastFeatureSource) -> None:
    assert source.rebuild_recent({"target_daily": 5}, AS_OF) == {}


def test_a_bad_window_length_is_rejected(features_conns: Db) -> None:
    with pytest.raises(psycopg.errors.RaiseException, match="window_len"):
        features_conns["super"].execute(
            "SELECT features.rebuild_target_recent('target_values', 0, now())"
        )


def test_the_workers_role_may_append_but_not_change_target_recent(features_conns: Db) -> None:
    def can(role: str, privilege: str) -> bool:
        row = (
            features_conns["super"]
            .execute(
                "SELECT has_table_privilege(%s, 'features.target_recent', %s)", (role, privilege)
            )
            .fetchone()
        )
        assert row is not None
        return bool(row[0])

    assert can("feast_worker", "SELECT") and can("feast_worker", "INSERT")
    assert not can("feast_worker", "UPDATE") and not can("feast_worker", "DELETE")
    assert can("feature_reader", "SELECT") and not can("feature_reader", "INSERT")


def _online(store: FeatureStore, entity: str) -> dict[str, list[Any]]:
    return dict(
        store.get_online_features(
            features=store.get_feature_service("target_recent_online_v1"),
            entity_rows=[{"entity_id": entity}],
        ).to_dict()
    )


def test_materialize_puts_the_newest_window_online(
    features_conns: Db, source: FeastFeatureSource, feast_store: FeatureStore
) -> None:
    now = datetime.now(UTC)
    _load(features_conns["loader"], "a", [1.0, math.nan, 3.0, 4.0], now - timedelta(minutes=30))

    manifest = source.materialize(now, windows={DATASET: 3})

    assert manifest["target_recent_rows"] == {DATASET: 1}
    got = _online(feast_store, "a")
    assert got["y_window"][0][0] != got["y_window"][0][0]  # NaN first
    assert list(got["y_window"][0][1:]) == [3.0, 4.0]
    assert got["window_end"] == [target_key(T0 + 3 * DAY)]

    load_feast_observations(
        features_conns["loader"],
        observation_table(["a"], [T0 + 4 * DAY], [5.0]),
        now + timedelta(minutes=5),
    )
    source.materialize(now + timedelta(minutes=10), windows={DATASET: 3})
    got = _online(feast_store, "a")
    assert list(got["y_window"][0]) == [3.0, 4.0, 5.0]
    assert got["window_end"] == [target_key(T0 + 4 * DAY)]
