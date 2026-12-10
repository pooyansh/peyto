"""peyto-migrate --managed: every migration and the bootstrap key as an RDS-like admin.

The admin has LOGIN, CREATEROLE and CREATEDB but is not a superuser, like rds_superuser
members on RDS, azure_pg_admin and cloudsqlsuperuser. It runs in its own container: roles are
cluster-wide, and the shared session container already has them, created by a superuser.
"""

from __future__ import annotations

from collections.abc import Iterator

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from testcontainers.community.postgres import PostgresContainer

from peyto import migrate
from peyto.api import app as api_app
from peyto.secrets_cli.catalog import APP_ROLES, FEATURE_ROLES

pytestmark = pytest.mark.integration
ADMIN = "peyto_admin"
ADMIN_PW = "fake-admin-password"  # test-only
ROLE_PW = "fake-role-password"  # test-only
BOOTSTRAP_KEY = "pk_" + "0" * 64  # test-only


@pytest.fixture(scope="module")
def managed() -> Iterator[dict[str, str]]:
    with PostgresContainer("postgres:16") as pg:
        host, port = pg.get_container_host_ip(), pg.get_exposed_port(5432)

        def dsn(user: str, password: str, dbname: str) -> str:
            return make_conninfo(host=host, port=port, user=user, password=password, dbname=dbname)

        with psycopg.connect(dsn(pg.username, pg.password, pg.dbname), autocommit=True) as su:
            su.execute(f"CREATE ROLE {ADMIN} LOGIN CREATEROLE CREATEDB PASSWORD '{ADMIN_PW}'")
            su.execute(f"CREATE DATABASE forecast_app OWNER {ADMIN}")
            su.execute(f"CREATE DATABASE peyto_features OWNER {ADMIN}")
        yield {
            "app": dsn(ADMIN, ADMIN_PW, "forecast_app"),
            "features": dsn(ADMIN, ADMIN_PW, "peyto_features"),
            "api_login": dsn("api_role", ROLE_PW, "forecast_app"),
            "mlflow_login": dsn("mlflow_role", ROLE_PW, "mlflow"),
        }


@pytest.fixture(autouse=True)
def role_passwords(monkeypatch: pytest.MonkeyPatch) -> None:
    for role in (*APP_ROLES, *FEATURE_ROLES):
        monkeypatch.setenv(f"PEYTO_ROLE_PASSWORD_{role.upper()}", ROLE_PW)


def _run(dsn: str, directory: str, roles: tuple[str, ...]) -> int:
    return migrate.main(["--dsn", dsn, "--dir", directory, "--managed", "--set-passwords", *roles])


def test_every_migration_runs_as_a_non_superuser_admin(managed: dict[str, str]) -> None:
    assert _run(managed["app"], "migrations", APP_ROLES) == 0
    assert _run(managed["features"], "features", FEATURE_ROLES) == 0
    with psycopg.connect(managed["api_login"]) as conn:
        assert conn.execute("SELECT current_user").fetchone() == ("api_role",)
    with psycopg.connect(managed["mlflow_login"]) as conn:  # mlflow database made by --managed
        owner = conn.execute(
            "SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname = 'mlflow'"
        ).fetchone()
        assert owner == ("mlflow_role",)


def test_a_second_managed_run_is_a_no_op(managed: dict[str, str]) -> None:
    assert _run(managed["app"], "migrations", APP_ROLES) == 0
    assert _run(managed["features"], "features", FEATURE_ROLES) == 0


def test_the_admin_can_register_the_bootstrap_key(
    managed: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run(managed["app"], "migrations", APP_ROLES) == 0
    monkeypatch.setenv("PEYTO_BOOTSTRAP_KEY", BOOTSTRAP_KEY)
    api_app.main(["bootstrap-key", "--dsn", managed["app"]])  # exits 2 on failure
    with psycopg.connect(managed["app"]) as conn:
        row = conn.execute("SELECT count(*) FROM core.api_keys WHERE principal = 'admin'")
        assert row.fetchone() == (1,)
