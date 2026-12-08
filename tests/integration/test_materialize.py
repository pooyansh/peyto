"""materialize job against Feast: online store gets the latest value; reruns are idempotent."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
import pytest
from api_job_support import job_row, run_manifest, worker_ctx
from feast import FeatureStore
from testcontainers.community.postgres import PostgresContainer

from peyto.features.factory import build_feature_source
from peyto.features.feast import FeastFeatureSource
from peyto.worker.loop import run_once

Db = dict[str, psycopg.Connection[Any]]
ENTITY = "e1"
PERIOD = "2026-01-01T00:00:00+00:00"


@pytest.fixture
def feast_source(
    feast_source_for: Callable[..., FeastFeatureSource], features_conns: Db
) -> FeastFeatureSource:
    features_conns["super"].execute("TRUNCATE features.target_values, online.peyto_target_values")
    return feast_source_for("feature_reader")


def _put(conn: psycopg.Connection[Any], y: float) -> None:
    """Insert a value known now (database clock, the clock claims use for as_of).

    The session-wide Feast registry remembers the last materialized end, so fixed past
    timestamps would fall before the window of every test but the first.
    """
    conn.execute(
        "INSERT INTO features.target_values (entity_id, target_ts, y, event_timestamp)"
        " VALUES (%s, %s, %s, now())",
        (ENTITY, PERIOD, y),
    )


def _online(store: FeatureStore) -> list[Any]:
    got = store.get_online_features(
        features=store.get_feature_service("target_values_v1"),
        entity_rows=[{"entity_id": ENTITY, "target_ts": PERIOD}],
    ).to_dict()
    return list(got["y"])


def _materialize(
    db: Db,
    insert_job: Callable[..., UUID],
    container: PostgresContainer,
    tmp_path: Path,
    source: FeastFeatureSource,
) -> UUID:
    job_id = insert_job(db["api"], kind="materialize", queue="experiment", spec_name=None)
    ctx = worker_ctx(container, "exp_role", tmp_path, features=source)
    assert run_once(ctx, "experiment") is True
    row = job_row(db["super"], job_id)
    assert row["state"] == "SUCCEEDED", row["error"]
    return job_id


def test_materialize_serves_latest_value_and_a_rerun_is_idempotent(
    db: Db,
    features_conns: Db,
    insert_job: Callable[..., UUID],
    postgres_container: PostgresContainer,
    tmp_path: Path,
    feast_source: FeastFeatureSource,
    feast_store: FeatureStore,
) -> None:
    _put(features_conns["loader"], 1.0)
    _put(features_conns["loader"], 2.0)
    first = _materialize(db, insert_job, postgres_container, tmp_path, feast_source)
    assert _online(feast_store) == [2.0]
    assert run_manifest(db["super"], first)["materialized_to"].endswith("+00:00")

    # Wipe the online table: a second run re-reads the overlap window and upserts the same latest
    # value, so the online store is whole again (idempotent, not a no-op).
    features_conns["super"].execute("TRUNCATE online.peyto_target_values")
    _materialize(db, insert_job, postgres_container, tmp_path, feast_source)
    assert _online(feast_store) == [2.0]


def test_materialize_picks_up_data_that_arrived_since_the_last_run(
    db: Db,
    features_conns: Db,
    insert_job: Callable[..., UUID],
    postgres_container: PostgresContainer,
    tmp_path: Path,
    feast_source: FeastFeatureSource,
    feast_store: FeatureStore,
) -> None:
    _put(features_conns["loader"], 1.0)
    _materialize(db, insert_job, postgres_container, tmp_path, feast_source)
    assert _online(feast_store) == [1.0]
    _put(features_conns["loader"], 5.0)
    _materialize(db, insert_job, postgres_container, tmp_path, feast_source)
    assert _online(feast_store) == [5.0]


def test_factory_builds_a_feast_source_from_env(feast_dsn: Any, feast_store: FeatureStore) -> None:
    env = {
        "PEYTO_FEATURE_SOURCE": "feast",
        "FEAST_PG_HOST": feast_dsn.host,
        "FEAST_PG_PORT": str(feast_dsn.port),
        "FEAST_PG_DB": feast_dsn.database,
        "FEAST_PG_USER": feast_dsn.user,
    }
    assert isinstance(build_feature_source(env), FeastFeatureSource)


def _online_for(store: FeatureStore, entity: str) -> list[Any]:
    got = store.get_online_features(
        features=store.get_feature_service("target_values_v1"),
        entity_rows=[{"entity_id": entity, "target_ts": PERIOD}],
    ).to_dict()
    return list(got["y"])


def _put_at(conn: psycopg.Connection[Any], entity: str, y: float, known: datetime) -> None:
    conn.execute(
        "INSERT INTO features.target_values (entity_id, target_ts, y, event_timestamp)"
        " VALUES (%s, %s, %s, %s)",
        (entity, PERIOD, y, known),
    )


def test_a_row_committed_late_below_the_last_end_is_still_materialized(
    features_conns: Db, feast_source: FeastFeatureSource, feast_store: FeatureStore
) -> None:
    # Every end stays in the past: the session's registry keeps the largest one it has seen.
    now = datetime.now(UTC) - timedelta(minutes=1)
    _put_at(features_conns["loader"], "first", 1.0, now - timedelta(minutes=30))
    feast_source.materialize(now - timedelta(minutes=20))
    assert _online_for(feast_store, "first") == [1.0]

    _put_at(features_conns["loader"], "late", 2.0, now - timedelta(minutes=25))
    feast_source.materialize(now - timedelta(minutes=10))
    assert _online_for(feast_store, "late") == [2.0]


def test_materialize_runs_as_the_narrowed_feast_worker_role(
    feast_dsn: Any,
    features_conns: Db,
    feast_source_for: Callable[..., FeastFeatureSource],
    feast_store: FeatureStore,
) -> None:
    """The registry and offline connections both log in as feast_worker, as in the workers."""
    from dataclasses import replace

    from peyto.feast_repo.config import repo_config

    features_conns["super"].execute("TRUNCATE features.target_values, online.peyto_target_values")
    now = datetime.now(UTC) - timedelta(minutes=1)
    _put_at(features_conns["loader"], "as_worker", 3.0, now - timedelta(minutes=30))
    worker_store = FeatureStore(config=repo_config(replace(feast_dsn, user="feast_worker")))
    source = feast_source_for("feast_worker", store=worker_store)

    source.materialize(now - timedelta(minutes=20))

    assert _online_for(feast_store, "as_worker") == [3.0]
