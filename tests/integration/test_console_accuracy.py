"""The console accuracy page and its queries (console_role reads monitoring.accuracy_summary)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from console_seed import Db
from fastapi.testclient import TestClient
from testcontainers.community.postgres import PostgresContainer

from peyto.console import queries
from peyto.console.app import create_app
from peyto.console.auth import AuthMode

pytestmark = pytest.mark.integration

ORIGIN_1 = datetime(2026, 12, 1, tzinfo=UTC)
ORIGIN_2 = ORIGIN_1 + timedelta(hours=1)
SCORED = ORIGIN_2 + timedelta(days=1)


def _cell(db: Db, origin: datetime, series: str, h: int, y: float, yhat: float) -> None:
    db["super"].execute(
        "INSERT INTO monitoring.accuracy"
        " (spec, origin, model_version, series_id, ds, h, y, yhat, abs_err, as_of, job_id)"
        " VALUES ('acc1', %s, 3, %s, %s, %s, %s, %s, %s, %s, %s)",
        (
            origin, series, origin + timedelta(minutes=10 * h), h, y, yhat, abs(yhat - y),
            SCORED, uuid4(),
        ),
    )  # fmt: skip


@pytest.fixture
def scored(db: Db) -> Db:
    db["super"].execute("TRUNCATE monitoring.accuracy")
    _cell(db, ORIGIN_1, "a", 1, 10.0, 12.0)
    _cell(db, ORIGIN_1, "a", 2, 10.0, 9.0)
    _cell(db, ORIGIN_2, "a", 1, 10.0, 10.5)
    return db


@pytest.fixture
def client(postgres_container: PostgresContainer, scored: Db) -> TestClient:
    host = postgres_container.get_container_host_ip()
    port = postgres_container.get_exposed_port(5432)
    return TestClient(
        create_app(f"postgresql://console_role@{host}:{port}/forecast_app", auth_mode=AuthMode.NONE)
    )


def test_queries_read_the_summary_as_console_role(scored: Db) -> None:
    conn: psycopg.Connection[Any] = scored["console"]
    assert queries.accuracy_specs(conn) == ("acc1",)
    by_h = queries.accuracy(conn, "acc1", "h")
    assert [(r.model_version, r.h, r.n) for r in by_h] == [(3, 1, 2), (3, 2, 1)]
    assert by_h[0].mae == pytest.approx(1.25) and by_h[0].bias == pytest.approx(1.25)
    by_origin = queries.accuracy(conn, "acc1", "origin")
    assert [r.origin for r in by_origin] == [ORIGIN_2, ORIGIN_1]  # newest first
    assert len(queries.accuracy(conn, "acc1", "origin", limit=1)) == 1
    assert queries.accuracy(conn, "nothing", "h") == ()


def test_page_lists_specs_and_the_selected_specs_tables(client: TestClient) -> None:
    index = client.get("/accuracy")
    assert index.status_code == 200
    assert 'href="/accuracy?spec=acc1"' in index.text
    assert "By horizon" not in index.text

    page = client.get("/accuracy", params={"spec": "acc1"})
    assert page.status_code == 200
    assert "By horizon" in page.text and "By origin" in page.text
    assert "v3" in page.text and "+1.250" in page.text and "2026-12-01 00:00:00Z" in page.text


def test_page_is_in_the_navigation_and_survives_no_data(client: TestClient, db: Db) -> None:
    db["super"].execute("TRUNCATE monitoring.accuracy")
    page = client.get("/accuracy", params={"spec": "acc1"})
    assert page.status_code == 200
    assert "No scored forecasts yet." in page.text and "Nothing scored" in page.text
    assert 'href="/accuracy"' in page.text


def test_page_without_a_database_shows_a_banner() -> None:
    page = TestClient(
        create_app("postgresql://console_role@127.0.0.1:1/forecast_app", auth_mode=AuthMode.NONE)
    ).get("/accuracy")
    assert page.status_code == 200 and "database unreachable" in page.text
