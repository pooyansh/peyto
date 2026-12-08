"""What serve may do in Postgres: serve_role (platform DB) and feast_serve (feature-store DB)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from api_job_support import spec_content
from feast import FeatureStore
from testcontainers.community.postgres import PostgresContainer

from peyto.features.feast import FeastFeatureSource
from peyto.features.online import FeastOnlineSource
from peyto.features.port import observation_table
from peyto.features.postgres import load_feast_observations
from peyto.specs.model import ForecastSpec

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
ORIGIN = datetime(2026, 12, 1, tzinfo=UTC)


@pytest.fixture
def serve(
    postgres_container: PostgresContainer, migrated_db: None
) -> Iterator[psycopg.Connection[Any]]:
    conn = psycopg.connect(
        host=postgres_container.get_container_host_ip(),
        port=int(postgres_container.get_exposed_port(5432)),
        user="serve_role",
        dbname="forecast_app",
        autocommit=True,
    )
    try:
        yield conn
    finally:
        conn.close()


@pytest.mark.parametrize(
    "table", ["core.api_keys", "core.specs", "core.spec_versions", "core.calendars"]
)
def test_serve_role_reads_what_it_needs_to_authenticate_and_load_specs(
    serve: psycopg.Connection[Any], table: str
) -> None:
    serve.execute(f"SELECT * FROM {table}").fetchall()


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO core.specs (name) VALUES ('x')",
        "UPDATE core.specs SET name = name",
        "DELETE FROM core.calendars",
        "UPDATE core.api_keys SET revoked_at = now()",
        "SELECT * FROM forecast.online_requests",
        "UPDATE forecast.online_requests SET spec = spec",
        "DELETE FROM forecast.online_requests",
        "INSERT INTO forecast.published (spec, origin) VALUES ('s', now())",
        "SELECT * FROM core.jobs",
    ],
)
def test_serve_role_cannot_write_anything_but_the_request_log(
    serve: psycopg.Connection[Any], statement: str
) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        serve.execute(statement)


def test_serve_role_can_append_to_the_request_log(serve: psycopg.Connection[Any]) -> None:
    serve.execute(
        "INSERT INTO forecast.online_requests (spec, origin, model_version, series_ids)"
        " VALUES ('s1', %s, 1, %s)",
        (ORIGIN, ["a"]),
    )


@pytest.mark.parametrize(
    ("table", "privilege", "allowed"),
    [
        ("public.feature_views", "SELECT", True),
        ("public.feature_views", "UPDATE", False),
        ("public.feast_metadata", "UPDATE", False),
        ("public.entities", "SELECT", True),
        ("online.peyto_target_recent", "SELECT", True),
        ("online.peyto_target_recent", "INSERT", False),
        ("online.peyto_target_recent", "UPDATE", False),
        ("online.peyto_target_recent", "DELETE", False),
        ("features.target_values", "SELECT", False),
        ("features.target_recent", "SELECT", False),
    ],
)
def test_feast_serve_has_read_only_access_to_registry_and_online_store(
    feast_store: FeatureStore,
    features_conns: Db,
    table: str,
    privilege: str,
    allowed: bool,
) -> None:
    row = (
        features_conns["super"]
        .execute("SELECT has_table_privilege('feast_serve', %s, %s)", (table, privilege))
        .fetchone()
    )
    assert row is not None and row[0] is allowed


def test_feast_serve_reads_online_history_through_a_real_store(
    feast_store: FeatureStore,
    feast_dsn: Any,
    features_conns: Db,
    feast_source_for: Any,
) -> None:
    from peyto.feast_repo.config import repo_config

    features_conns["super"].execute(
        "TRUNCATE features.target_values, features.target_recent, online.peyto_target_recent"
    )
    starts = [datetime(2026, 3, 2, tzinfo=UTC) + timedelta(minutes=10 * i) for i in range(8)]
    load_feast_observations(
        features_conns["loader"],
        observation_table(["a"] * 8, starts, [float(i) for i in range(8)]),
        datetime.now(UTC) - timedelta(minutes=30),
    )
    source: FeastFeatureSource = feast_source_for("feast_worker")
    source.materialize(datetime.now(UTC), windows={"target_values": 4})

    serving = FeatureStore(config=repo_config(replace(feast_dsn, user="feast_serve")))
    online = FeastOnlineSource(serving)
    online.ping()
    got = online.latest_history(_spec(4), _grid(), ("a",), starts[-1])
    assert got["y"].to_pylist() == [4.0, 5.0, 6.0, 7.0]


def _spec(window: int) -> ForecastSpec:
    content = spec_content("serve_roles")
    content["data"]["target"]["feature_view"] = "target_values"
    content["data"]["features"]["history_window"] = window
    return ForecastSpec.model_validate(content)


def _grid() -> Any:
    from peyto.timegrid import build_grid

    return build_grid({"kind": "fixed", "every": "10m"}, "UTC")
