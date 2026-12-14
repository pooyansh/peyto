"""Console pages against a seeded database, plus degraded modes (no DSN, unreachable DB)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import timedelta
from urllib.parse import quote

import pytest
from console_seed import ORIGIN, XSS_ERROR, Db, Seeded, seed
from fastapi.testclient import TestClient
from testcontainers.community.postgres import PostgresContainer

from peyto.console.app import create_app
from peyto.console.auth import AuthMode

pytestmark = pytest.mark.integration

REFRESH_META = 'http-equiv="refresh"'


@pytest.fixture
def seeded(db: Db) -> Iterator[Seeded]:
    yield seed(db)


@pytest.fixture
def client(postgres_container: PostgresContainer, seeded: Seeded) -> TestClient:
    host = postgres_container.get_container_host_ip()
    port = postgres_container.get_exposed_port(5432)
    return TestClient(
        create_app(f"postgresql://console_role@{host}:{port}/forecast_app", auth_mode=AuthMode.NONE)
    )


def test_overview_shows_queue_leases_and_chains(client: TestClient, seeded: Seeded) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "Live leases" in r.text and "mon-1" in r.text
    assert 'class="chip RUNNING"' in r.text
    assert str(seeded.chain1)[:8] in r.text
    assert "inference" in r.text and "monitoring" in r.text


def test_chains_list_and_spec_filter(client: TestClient, seeded: Seeded) -> None:
    r = client.get("/chains")
    assert r.status_code == 200
    assert str(seeded.chain2)[:8] in r.text and 'class="chip FAILED"' in r.text
    only = client.get("/chains", params={"spec": "cs1"})
    assert str(seeded.chain1)[:8] in only.text
    assert str(seeded.chain2)[:8] not in only.text


def test_chain_detail_shows_steps_and_attempts(client: TestClient, seeded: Seeded) -> None:
    r = client.get(f"/chains/{seeded.chain1}")
    assert r.status_code == 200
    assert str(seeded.chain1) in r.text
    assert "predict" in r.text and "evaluate" in r.text
    assert "inf-1" in r.text and "mon-1" in r.text
    assert 'class="chip SUCCEEDED"' in r.text


def test_chain_detail_unknown_and_malformed_ids_are_404(client: TestClient) -> None:
    assert client.get("/chains/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.get("/chains/not-a-uuid").status_code == 404


def test_runs_page_and_job_filter(client: TestClient, seeded: Seeded) -> None:
    r = client.get("/runs")
    assert r.status_code == 200
    assert "deferred" in r.text and "SUCCEEDED" in r.text
    one = client.get("/runs", params={"job": str(seeded.failed_job)})
    assert "inf-2" in one.text and "inf-1" not in one.text
    assert client.get("/runs", params={"job": "zzz"}).status_code == 404


def test_publishing_ledger_and_forecast_preview(client: TestClient, seeded: Seeded) -> None:
    r = client.get("/publishing")
    assert r.status_code == 200
    assert "cs1" in r.text and "2026-12-01 00:00:00Z" in r.text
    link = f"/publishing/cs1/{quote(ORIGIN.isoformat(), safe='')}"
    assert link in r.text
    page = client.get(link)
    assert page.status_code == 200
    assert "cs1" in page.text and "s0" in page.text and "yhat" in page.text
    assert client.get("/publishing/cs1/garbage").status_code == 404


def test_models_page_shows_champion_and_history(client: TestClient) -> None:
    r = client.get("/models")
    assert r.status_code == 200
    assert "m1" in r.text and "v2" in r.text and "v1" in r.text
    assert "source of truth" in r.text
    assert "alice" in r.text and "PENDING" in r.text


def test_refresh_meta_present_by_default_and_removed_by_toggle(client: TestClient) -> None:
    assert f'{REFRESH_META} content="5"' in client.get("/").text
    off = client.get("/", params={"refresh": "0"})
    assert REFRESH_META not in off.text and "resume" in off.text
    assert REFRESH_META not in client.get("/time").text


def test_job_error_is_html_escaped(client: TestClient, seeded: Seeded) -> None:
    r = client.get(f"/chains/{seeded.chain2}")
    assert XSS_ERROR not in r.text
    assert "&lt;script&gt;alert(" in r.text


def test_healthz_reports_database_state(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok", "database": "up"}


def test_unreachable_database_renders_banner_not_traceback() -> None:
    app = create_app("postgresql://console_role@127.0.0.1:1/forecast_app", auth_mode=AuthMode.NONE)
    c = TestClient(app, raise_server_exceptions=True)
    for path in ("/", "/chains", "/runs", "/publishing", "/models"):
        r = c.get(path)
        assert r.status_code == 200, path
        assert "database unreachable" in r.text and "Traceback" not in r.text
    assert c.get("/healthz").status_code == 503


def test_no_dsn_shows_banner_and_time_page_works(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PEYTO_CONSOLE_DSN", raising=False)
    c = TestClient(create_app(None, auth_mode=AuthMode.NONE))
    r = c.get("/")
    assert r.status_code == 200 and "no database configured" in r.text
    assert c.get("/healthz").json() == {"status": "ok", "database": "unconfigured"}
    t = c.get(
        "/time",
        params={
            "kind": "fixed",
            "every": "10m",
            "tz": "UTC",
            "lag": "2m",
            "at": "2026-12-01T10:23",
        },
    )
    assert t.status_code == 200
    assert "2026-12-01 10:10:00 UTC" in t.text  # origin
    assert "2026-12-01 10:32:00 UTC" in t.text  # first run time


def test_time_page_reports_bad_input_inline() -> None:
    c = TestClient(create_app(None, auth_mode=AuthMode.NONE))
    r = c.get("/time", params={"tz": "Mars/Base"})
    assert r.status_code == 200 and "unknown time zone" in r.text
    r = c.get(
        "/time",
        params={
            "kind": "calendar",
            "first": "2026-12-21",
            "last": "2026-12-31",
            "holidays": "2026-12-25",
            "tz": "America/Toronto",
            "lag": "1h",
            "at": "2026-12-24T12:00",
            "window": "7d",
        },
    )
    assert r.status_code == 200 and "Targets" in r.text


def test_old_publication_beyond_the_list_cap_still_opens(
    client: TestClient, db: Db, seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("peyto.console.queries.MAX_LIMIT", 2)
    for i in range(3):
        db["super"].execute(
            "INSERT INTO forecast.published VALUES ('cs1', %s, gen_random_uuid(), 1, 1, 1,"
            " now() + make_interval(hours => %s))",
            (ORIGIN + timedelta(days=i + 1), i + 1),
        )
    oldest = ORIGIN + timedelta(days=1)
    r = client.get(f"/publishing/cs1/{quote(oldest.isoformat(), safe='')}")
    assert r.status_code == 200 and "No ledger row" not in r.text


def test_chain_with_repeated_job_ids_lists_each_attempt_once(
    client: TestClient, db: Db, seeded: Seeded
) -> None:
    db["super"].execute(
        "UPDATE core.chains SET job_ids = job_ids || job_ids[1] WHERE id = %s", (seeded.chain1,)
    )
    r = client.get(f"/chains/{seeded.chain1}")
    attempts = r.text.split("<h2>Attempts</h2>")[1]
    assert attempts.count("inf-1") == 1


def test_overview_wording_depends_on_dsn_configuration(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PEYTO_CONSOLE_DSN", raising=False)
    assert (
        "Configure a database"
        in TestClient(create_app(None, auth_mode=AuthMode.NONE)).get("/").text
    )
    down = TestClient(
        create_app("postgresql://console_role@127.0.0.1:1/forecast_app", auth_mode=AuthMode.NONE)
    ).get("/")
    assert "Queue data unavailable" in down.text and "Configure a database" not in down.text
