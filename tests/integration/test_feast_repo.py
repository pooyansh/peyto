"""Feast repo on the feature-store database: registry, point-in-time reads, materialize."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import psycopg
import pytest
from feast import FeatureStore
from testcontainers.community.postgres import PostgresContainer

from feature_repo.config import DsnParts, repo_config
from peyto.features.feast_repo import apply_repo

ENTITY = "e1"
PERIOD = "2026-01-01T00:00:00+00:00"
T1 = datetime(2026, 2, 1, tzinfo=UTC)
T2 = datetime(2026, 3, 1, tzinfo=UTC)
EPS = timedelta(seconds=1)


def feast_dsn(container: PostgresContainer, database: str) -> DsnParts:
    """DSN parts for the `feast` role (trust auth, so no password)."""
    return DsnParts(
        host=container.get_container_host_ip(),
        port=int(container.get_exposed_port(5432)),
        database=database,
        user="feast",
    )


@pytest.fixture(scope="module")
def store(postgres_container: PostgresContainer, features_db: str) -> FeatureStore:
    # Applied once per module: FeatureStore.teardown() leaves feature_view_version_history
    # behind, so a later re-apply of the same view would hit a unique-key violation.
    fs = FeatureStore(config=repo_config(feast_dsn(postgres_container, features_db)))
    apply_repo(fs)
    return fs


@pytest.fixture(autouse=True)
def _clean_data(features_conns: dict[str, psycopg.Connection[Any]]) -> None:
    features_conns["super"].execute("TRUNCATE features.target_values")
    features_conns["super"].execute("TRUNCATE online.peyto_target_values")


def _insert(conn: psycopg.Connection[Any], y: float, known: datetime) -> None:
    conn.execute(
        "INSERT INTO features.target_values (entity_id, target_ts, y, event_timestamp)"
        " VALUES (%s, %s, %s, %s)",
        (ENTITY, PERIOD, y, known),
    )


def _read(store: FeatureStore, as_of: datetime) -> float:
    entity_df = pd.DataFrame(
        {"entity_id": [ENTITY], "target_ts": [PERIOD], "event_timestamp": [as_of]}
    )
    frame = store.get_historical_features(
        entity_df=entity_df, features=store.get_feature_service("target_values_v1")
    ).to_df()
    return float(frame["y"].iloc[0])


def test_apply_repo_registers_target_values_view(store: FeatureStore) -> None:
    assert "target_values" in {v.name for v in store.list_feature_views()}
    assert "target_values_v1" in {s.name for s in store.list_feature_services()}


def test_historical_features_pick_value_known_at_as_of(
    store: FeatureStore, features_conns: dict[str, psycopg.Connection[Any]]
) -> None:
    _insert(features_conns["loader"], 1.0, T1)
    _insert(features_conns["loader"], 2.0, T2)
    assert _read(store, T1 + EPS) == 1.0
    assert _read(store, T2 + EPS) == 2.0


def test_materialize_incremental_serves_latest_value_online(
    store: FeatureStore, features_conns: dict[str, psycopg.Connection[Any]]
) -> None:
    _insert(features_conns["loader"], 1.0, T1)
    _insert(features_conns["loader"], 2.0, T2)
    store.materialize_incremental(end_date=T2 + EPS)
    online = store.get_online_features(
        features=store.get_feature_service("target_values_v1"),
        entity_rows=[{"entity_id": ENTITY, "target_ts": PERIOD}],
    ).to_dict()
    assert online["y"] == [2.0]
