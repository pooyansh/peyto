"""Feast repo on the feature-store database: registry, point-in-time reads, materialize."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import psycopg
import pytest
from feast import FeatureStore

from peyto.features.keys import target_key
from peyto.features.port import observation_table
from peyto.features.postgres import load_feast_observations

ENTITY = "e1"
FIRST_PERIOD = datetime(2026, 1, 1, tzinfo=UTC)
PERIOD = target_key(FIRST_PERIOD)
T1 = datetime(2026, 2, 1, tzinfo=UTC)
T2 = datetime(2026, 3, 1, tzinfo=UTC)
EPS = timedelta(seconds=1)


@pytest.fixture
def store(feast_store: FeatureStore) -> FeatureStore:
    return feast_store


@pytest.fixture(autouse=True)
def _clean_data(features_conns: dict[str, psycopg.Connection[Any]]) -> None:
    features_conns["super"].execute("TRUNCATE features.target_values")
    features_conns["super"].execute("TRUNCATE online.peyto_target_values")


def _insert(conn: psycopg.Connection[Any], y: float, known: datetime) -> None:
    load_feast_observations(conn, observation_table([ENTITY], [FIRST_PERIOD], [y]), known)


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
    # Explicit window: the session-wide store remembers incremental intervals across tests.
    store.materialize(start_date=T1 - EPS, end_date=T2 + EPS)
    online = store.get_online_features(
        features=store.get_feature_service("target_values_v1"),
        entity_rows=[{"entity_id": ENTITY, "target_ts": PERIOD}],
    ).to_dict()
    assert online["y"] == [2.0]


def test_reapply_without_teardown_keeps_one_copy_of_each_object(store: FeatureStore) -> None:
    # What the feast-apply service does on every `compose up`.
    from peyto.feast_repo import apply_repo

    apply_repo(store)
    apply_repo(store)
    assert sorted(v.name for v in store.list_feature_views()) == ["target_recent", "target_values"]
    assert sorted(s.name for s in store.list_feature_services()) == [
        "target_recent_online_v1",
        "target_values_v1",
    ]
    assert sorted(e.name for e in store.list_entities()) == ["entity_id", "target_ts"]


def test_feast_apply_cli_is_idempotent_and_reports_missing_settings(
    feast_dsn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.feast_repo.cli import main

    monkeypatch.setenv("FEAST_PG_HOST", feast_dsn.host)
    monkeypatch.setenv("FEAST_PG_PORT", str(feast_dsn.port))
    monkeypatch.setenv("FEAST_PG_DB", feast_dsn.database)
    monkeypatch.setenv("FEAST_PG_USER", feast_dsn.user)
    assert main() == 0
    assert main() == 0
    monkeypatch.delenv("FEAST_PG_HOST")
    assert main() == 2


@pytest.mark.parametrize(
    ("table", "privilege", "allowed"),
    [
        ("public.feature_views", "SELECT", True),
        ("public.feature_views", "UPDATE", True),
        ("public.feature_views", "DELETE", False),
        ("public.feature_views", "INSERT", False),
        ("public.feast_metadata", "UPDATE", True),
        ("public.entities", "SELECT", True),
        ("public.entities", "UPDATE", False),
        ("public.feature_services", "DELETE", False),
        ("online.peyto_target_values", "INSERT", True),
        ("online.peyto_target_values", "UPDATE", True),
        ("online.peyto_target_values", "DELETE", False),
        ("features.target_values", "SELECT", True),
        ("features.target_values", "INSERT", False),
        ("online.peyto_target_recent", "INSERT", True),
        ("online.peyto_target_recent", "DELETE", False),
    ],
)
def test_feast_worker_has_only_the_privileges_materialize_needs(
    store: FeatureStore,
    features_conns: dict[str, psycopg.Connection[Any]],
    table: str,
    privilege: str,
    allowed: bool,
) -> None:
    row = (
        features_conns["super"]
        .execute("SELECT has_table_privilege('feast_worker', %s, %s)", (table, privilege))
        .fetchone()
    )
    assert row is not None
    assert row[0] is allowed
