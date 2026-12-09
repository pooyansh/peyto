"""``peyto-load`` against the feature database as ``feature_loader``."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from testcontainers.community.postgres import PostgresContainer

from peyto.features.load import main

T0 = datetime(2026, 1, 1, tzinfo=UTC)
KNOWN = datetime(2026, 1, 5, tzinfo=UTC)


@pytest.fixture
def loader_dsn(
    postgres_container: PostgresContainer,
    features_db: str,
    features_conns: dict[str, psycopg.Connection[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    features_conns["super"].execute("TRUNCATE features.observations, features.target_values")
    host = postgres_container.get_container_host_ip()
    port = postgres_container.get_exposed_port(5432)
    dsn = f"postgresql://feature_loader@{host}:{port}/{features_db}"
    monkeypatch.setenv("PEYTO_FEATURES_LOADER_DSN", dsn)
    return dsn


def _file(tmp_path: Path) -> Path:
    path = tmp_path / "obs.parquet"
    table = pa.table(
        {
            "series_id": ["a", "a"],
            "ds": [T0, T0 + timedelta(days=1)],
            "y": [1.0, 2.0],
            "event_timestamp": [KNOWN, None],
        }
    )
    pq.write_table(table, path)
    return path


def test_load_inserts_observations_with_their_knowledge_times(
    loader_dsn: str, features_conns: dict[str, psycopg.Connection[Any]], tmp_path: Path
) -> None:
    argv = ["--dataset", "d1", "--file", str(_file(tmp_path)), "--loaded-at", "2026-02-01"]
    assert main(argv) == 0
    rows = (
        features_conns["super"]
        .execute(
            "SELECT dataset, series_id, ds, y, loaded_at FROM features.observations ORDER BY ds"
        )
        .fetchall()
    )
    assert rows == [
        ("d1", "a", T0, 1.0, KNOWN),
        ("d1", "a", T0 + timedelta(days=1), 2.0, datetime(2026, 2, 1, tzinfo=UTC)),
    ]


def test_load_into_the_feast_target_writes_target_values(
    loader_dsn: str, features_conns: dict[str, psycopg.Connection[Any]], tmp_path: Path
) -> None:
    argv = ["--dataset", "d1", "--file", str(_file(tmp_path)), "--loaded-at", "2026-02-01"]
    assert main([*argv, "--target", "feast"]) == 0
    (count,) = features_conns["super"].execute(
        "SELECT count(*) FROM features.target_values"
    ).fetchone() or (0,)
    assert count == 2
    (other,) = features_conns["super"].execute(
        "SELECT count(*) FROM features.observations"
    ).fetchone() or (0,)
    assert other == 0
