"""peyto-migrate against a throwaway Postgres (fresh database per test)."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from testcontainers.community.postgres import PostgresContainer

from peyto.migrate import EXIT_CHECKSUM, main, resolve_dir

pytestmark = pytest.mark.integration

REPO_DB = Path(__file__).resolve().parents[2] / "db"


@pytest.fixture
def fresh_dsn(postgres_container: PostgresContainer) -> Iterator[str]:
    name = f"mig_{uuid.uuid4().hex[:10]}"
    host = postgres_container.get_container_host_ip()
    port = int(postgres_container.get_exposed_port(5432))
    base = f"host={host} port={port} user=postgres"
    with psycopg.connect(f"{base} dbname=postgres", autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    try:
        yield f"{base} dbname={name}"
    finally:
        with psycopg.connect(f"{base} dbname=postgres", autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def _applied(dsn: str) -> list[str]:
    with psycopg.connect(dsn) as conn:
        rows = conn.execute("SELECT name FROM public.peyto_schema_migrations ORDER BY name")
        return [r[0] for r in rows.fetchall()]


def test_apply_twice_is_idempotent(fresh_dsn: str) -> None:
    args = ["--dsn", fresh_dsn, "--dir", str(REPO_DB / "migrations")]
    assert main(args) == 0
    first = _applied(fresh_dsn)
    assert main(args) == 0
    assert _applied(fresh_dsn) == first
    assert first == sorted(p.name for p in (REPO_DB / "migrations").glob("*.sql"))
    with psycopg.connect(fresh_dsn) as conn:
        assert conn.execute("SELECT to_regclass('core.jobs')").fetchone() == ("core.jobs",)


def test_changed_applied_file_exits_3_and_applies_nothing_more(
    fresh_dsn: str, tmp_path: Path
) -> None:
    (tmp_path / "001_a.sql").write_text("CREATE TABLE public.a (x int);")
    args = ["--dsn", fresh_dsn, "--dir", str(tmp_path)]
    assert main(args) == 0
    (tmp_path / "001_a.sql").write_text("CREATE TABLE public.a (x int, y int);")
    (tmp_path / "002_b.sql").write_text("CREATE TABLE public.b (x int);")
    assert main(args) == EXIT_CHECKSUM
    assert _applied(fresh_dsn) == ["001_a.sql"]


def test_failing_file_rolls_back_and_exits_nonzero(fresh_dsn: str, tmp_path: Path) -> None:
    (tmp_path / "001_bad.sql").write_text("CREATE TABLE public.t (x int); SELECT 1/0;")
    assert main(["--dsn", fresh_dsn, "--dir", str(tmp_path)]) != 0
    with psycopg.connect(fresh_dsn) as conn:
        assert conn.execute("SELECT to_regclass('public.t')").fetchone() == (None,)
    assert _applied(fresh_dsn) == []


def test_features_dir_applies_to_a_second_database(fresh_dsn: str) -> None:
    assert main(["--dsn", fresh_dsn, "--dir", "features"]) == 0
    with psycopg.connect(fresh_dsn) as conn:
        assert conn.execute("SELECT to_regclass('features.observations')").fetchone() == (
            "features.observations",
        )
    assert _applied(fresh_dsn) == [
        "001_observations.sql",
        "010_feast_tables.sql",
        "011_feast_worker.sql",
        "012_feast_worker_narrow.sql",
        "013_target_recent.sql",
        "014_target_recent_ds_window.sql",
        "015_feast_serve.sql",
    ]


def test_resolve_dir_aliases_and_repo_style_paths() -> None:
    assert resolve_dir("migrations") == REPO_DB / "migrations"
    assert resolve_dir("db/features").resolve() == REPO_DB / "features"
    with pytest.raises(FileNotFoundError):
        resolve_dir("nope")
