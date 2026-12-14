"""Spec storage against real Postgres: versions, idempotency, partitions, roles, API keys."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import uuid4

import psycopg
import pytest

from peyto.plugins.discovery import discover_plugins
from peyto.specs.calendars import PostgresCalendarSource
from peyto.specs.model import ForecastSpec
from peyto.specs.store import RegisterResult, SpecInvalid, SpecNotFound, SpecStore
from peyto.timegrid import GridError

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]

AT = datetime(2026, 12, 8, 12, tzinfo=UTC)
PLUGINS = discover_plugins()


def _base(name: str, grid: dict[str, Any]) -> dict[str, Any]:
    return {
        "metadata": {"name": name, "owner": "ds-team"},
        "data": {
            "series_keys": ["entity_id"],
            "target": {"feature_view": "target_daily", "column": "y"},
            "features": {
                "feast_project": "forecasting",
                "feature_service": "forecast_daily_v1",
                "history": {"feature_view": "target_recent", "column": "y_window"},
                "static": [],
                "lags": {"source": "plugin"},
                "history_window": 400,
            },
        },
        "time": {
            "timezone": "America/Toronto",
            "grid": grid,
            "data_lag": "6h",
            "runs": [{"name": "daily", "on": "period", "steps": ["predict"]}],
        },
        "model": {
            "plugin": "seasonal_naive",
            "plugin_version": ">=0.1,<1",
            "params": {"season_length": 5},
            "quantiles": [0.1, 0.5, 0.9],
            "seed": 42,
        },
        "horizon": {"steps": 10, "gap": 0},
        "backtest": {
            "strategy": "expanding",
            "n_origins": 6,
            "step": 5,
            "metrics": ["wape"],
            "breakdowns": ["h"],
        },
        "promotion": {"gate": {"metric": "skill_vs_snaive", "min": 0.05, "approval": "required"}},
        "monitoring": {"actuals": {"feature_service": "labels_daily_v1"}},
    }


@pytest.fixture
def name() -> str:
    return f"s_{uuid4().hex[:10]}"


@pytest.fixture
def clean(db: Db) -> Iterator[Db]:
    sup = db["super"]
    sup.execute("TRUNCATE core.spec_versions, core.specs, core.calendars, core.api_keys CASCADE")
    start = date(2026, 11, 1)
    days = [start + timedelta(days=i) for i in range(120)]
    sup.cursor().executemany(
        "INSERT INTO core.calendars (name, day) VALUES ('tsx', %s)",
        [(d,) for d in days if d.weekday() < 5],
    )
    yield db


def _spec(name: str, grid: dict[str, Any] | None = None) -> ForecastSpec:
    return ForecastSpec.model_validate(_base(name, grid or {"kind": "calendar", "calendar": "tsx"}))


def _register(db: Db, spec: ForecastSpec) -> Any:
    return _register_result(db, spec).version


def _register_result(db: Db, spec: ForecastSpec) -> RegisterResult:
    return SpecStore().register(
        db["api"],
        spec,
        submitted_by="alice",
        plugins=PLUGINS,
        calendars=PostgresCalendarSource(db["api"]),
        at=AT,
    )


def _partitions(db: Db, name: str) -> int:
    row = (
        db["super"]
        .execute(
            "SELECT count(*) FROM pg_inherits i JOIN pg_class p ON p.oid = i.inhparent"
            " WHERE p.relname = %s",
            (f"forecasts_{name}",),
        )
        .fetchone()
    )
    assert row is not None
    return int(row[0])


def _count(db: Db, query: str, *params: Any) -> int:
    row = db["super"].execute(query, params).fetchone()
    assert row is not None
    return int(row[0])


def test_register_first_version_creates_partitions(clean: Db, name: str) -> None:
    v = _register(clean, _spec(name))
    assert (v.name, v.version, v.submitted_by) == (name, 1, "alice")
    assert v.content["metadata"]["name"] == name
    assert _count(clean, "SELECT count(*) FROM forecast.spec_storage WHERE spec = %s", name) == 1
    assert _partitions(clean, name) >= 3  # monthly partitions over the 3-month window


def test_sub_daily_spec_gets_daily_partitions(clean: Db, name: str) -> None:
    _register(clean, _spec(name, {"kind": "fixed", "every": "10m"}))
    row = (
        clean["super"]
        .execute("SELECT granularity FROM forecast.spec_storage WHERE spec = %s", (name,))
        .fetchone()
    )
    assert row == ("day",)
    assert _partitions(clean, name) >= 7


def test_identical_reregister_returns_same_version_without_new_row(clean: Db, name: str) -> None:
    first = _register(clean, _spec(name))
    again = _register(clean, _spec(name))
    assert again == first
    assert _count(clean, "SELECT count(*) FROM core.spec_versions WHERE spec_name = %s", name) == 1


def test_edit_creates_v2_and_leaves_v1_unchanged(clean: Db, name: str) -> None:
    v1 = _register(clean, _spec(name))
    edited = _base(name, {"kind": "calendar", "calendar": "tsx"})
    edited["horizon"]["steps"] = 12
    v2 = _register(clean, ForecastSpec.model_validate(edited))
    assert v2.version == 2
    store = SpecStore()
    assert store.get(clean["api"], name, 1) == v1
    assert store.get(clean["api"], name) == v2
    assert [v.version for v in store.versions(clean["api"], name)] == [1, 2]
    assert [v.version for v in store.list(clean["api"]) if v.name == name] == [2]
    # reverting to v1 content is idempotent: returns v1, no v3
    assert _register(clean, _spec(name)) == v1


def test_invalid_spec_raises_and_writes_nothing(clean: Db, name: str) -> None:
    bad = copy.deepcopy(_base(name, {"kind": "calendar", "calendar": "nope"}))
    with pytest.raises(SpecInvalid) as exc:
        _register(clean, ForecastSpec.model_validate(bad))
    assert exc.value.report.issues
    assert _count(clean, "SELECT count(*) FROM core.specs WHERE name = %s", name) == 0
    assert _count(clean, "SELECT count(*) FROM forecast.spec_storage WHERE spec = %s", name) == 0
    assert _partitions(clean, name) == 0


def test_get_unknown_raises_spec_not_found(clean: Db, name: str) -> None:
    store = SpecStore()
    with pytest.raises(SpecNotFound):
        store.get(clean["api"], name)
    _register(clean, _spec(name))
    with pytest.raises(SpecNotFound):
        store.get(clean["api"], name, 9)
    with pytest.raises(SpecNotFound):
        store.versions(clean["api"], "missing")


def test_calendar_source_reads_days_and_rejects_unknown(clean: Db) -> None:
    source = PostgresCalendarSource(clean["api"])
    days = source.days("tsx")
    assert days[0] == date(2026, 11, 2) and list(days) == sorted(days)
    clean["super"].execute("DELETE FROM core.calendars")
    assert source.days("tsx") == days  # cached per instance
    with pytest.raises(GridError):
        PostgresCalendarSource(clean["api"]).days("tsx")


def test_consumer_roles_select_but_cannot_write(clean: Db, name: str) -> None:
    _register(clean, _spec(name))
    for role in ("exp", "inf", "monitor", "console"):
        assert _count(clean, "SELECT 1") == 1
        for table in ("core.specs", "core.spec_versions", "core.calendars"):
            clean[role].execute(f"SELECT count(*) FROM {table}").fetchone()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            clean[role].execute("INSERT INTO core.specs (name, latest_version) VALUES ('x', 1)")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            clean[role].execute("SELECT count(*) FROM core.api_keys")


def test_create_api_key_stores_only_the_hash(clean: Db) -> None:
    api = clean["api"]
    row = api.execute(
        "SELECT core.create_api_key('bob', ARRAY['viewer','modeler'], NULL)"
    ).fetchone()
    assert row is not None
    key: str = row[0]
    digest = hashlib.sha256(key.encode()).digest()
    stored = api.execute(
        "SELECT principal, roles, revoked_at FROM core.api_keys WHERE key_sha256 = %s", (digest,)
    ).fetchone()
    assert stored == ("bob", ["viewer", "modeler"], None)
    dump = clean["super"].execute("SELECT api_keys::text FROM core.api_keys").fetchall()
    assert key not in str(dump)
    other = api.execute("SELECT core.create_api_key('bob', ARRAY['viewer'], NULL)").fetchone()
    assert other is not None and other[0] != key


def test_create_api_key_rejects_unknown_role(clean: Db) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        clean["api"].execute("SELECT core.create_api_key('bob', ARRAY['root'], NULL)")


def test_revoke_api_key_at_sets_revoked_at(clean: Db) -> None:
    api = clean["api"]
    row = api.execute("SELECT core.create_api_key('carol', ARRAY['admin'], NULL)").fetchone()
    assert row is not None
    other = api.execute("SELECT core.create_api_key('dave', ARRAY['admin'], NULL)").fetchone()
    assert other is not None  # another admin key, so the last-admin guard allows the revoke
    digest = hashlib.sha256(row[0].encode()).digest()
    api.execute("SELECT core.revoke_api_key_at(%s, NULL, NULL, 'test')", (digest.hex(),)).fetchone()
    revoked = api.execute(
        "SELECT revoked_at FROM core.api_keys WHERE key_sha256 = %s", (digest,)
    ).fetchone()
    assert revoked is not None and revoked[0] is not None


def test_api_role_cannot_run_the_unguarded_revoke_or_the_old_create(clean: Db) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        clean["api"].execute("SELECT core.revoke_api_key('\\x00')")
    with pytest.raises(psycopg.errors.UndefinedFunction):
        clean["api"].execute("SELECT core.create_api_key('x', ARRAY['viewer'])")


def test_create_api_key_rejects_an_empty_role_list(clean: Db) -> None:
    with pytest.raises(psycopg.errors.RaiseException, match="roles required"):
        clean["api"].execute("SELECT core.create_api_key('x', ARRAY[]::text[], NULL)")


def test_api_role_cannot_write_api_keys_directly(clean: Db) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        clean["api"].execute(
            "INSERT INTO core.api_keys (key_sha256, principal, roles) VALUES ('\\x00', 'x', '{}')"
        )


@pytest.mark.parametrize("role", ["exp", "inf", "monitor", "console"])
def test_only_api_role_executes_key_functions(clean: Db, role: str) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        clean[role].execute("SELECT core.create_api_key('x', ARRAY['viewer'], NULL)")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        clean[role].execute("SELECT core.revoke_api_key('\\x00')")
