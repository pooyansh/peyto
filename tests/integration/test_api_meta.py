"""Meta routes, health/readiness and startup reconcile."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from contract import make_manifest, save_model
from fastapi.testclient import TestClient

from peyto.api.app import create_app, main
from peyto.api.settings import ApiSettings
from peyto.registry import FilesystemRegistry

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]


def test_plugins_list_has_capabilities_and_params_schema(api_client: ApiClientFactory) -> None:
    items = {p["name"]: p for p in api_client().get("/v1/plugins").json()}
    assert {"seasonal_naive", "ar_recursive"} <= set(items)
    sn = items["seasonal_naive"]
    assert sn["version"]
    assert isinstance(sn["capabilities"]["requires_fit"], bool)
    assert sn["capabilities"]["output"] in {"point", "quantile", "samples"}
    assert sn["params_schema"]["type"] == "object"


def test_plugin_detail_and_unknown_404(api_client: ApiClientFactory) -> None:
    client = api_client()
    assert client.get("/v1/plugins/ar_recursive").json()["name"] == "ar_recursive"
    assert client.get("/v1/plugins/nope").status_code == 404


def test_grids_include_fixed_and_calendar(api_client: ApiClientFactory) -> None:
    kinds = {g["kind"] for g in api_client().get("/v1/grids").json()}
    assert {"fixed", "calendar"} <= kinds


def test_healthz_needs_no_db_or_key() -> None:
    settings = ApiSettings(dsn="postgresql://api_role@127.0.0.1:1/x", registry_root="/nonexistent")
    with TestClient(create_app(settings, FilesystemRegistry("/tmp/unused-peyto"))) as client:
        for path in ("/healthz", "/v1/healthz"):
            assert client.get(path).json() == {"status": "ok"}


def test_readyz_ok_with_db(api_client: ApiClientFactory) -> None:
    r = api_client(roles=None).get("/readyz")
    assert r.status_code == 200, r.json()


def test_readyz_503_with_bad_dsn(tmp_path: Path) -> None:
    settings = ApiSettings(
        dsn="postgresql://api_role@127.0.0.1:1/x", registry_root=str(tmp_path / "reg")
    )
    with TestClient(create_app(settings)) as client:  # startup must survive the dead DB
        r = client.get("/readyz")
    assert r.status_code == 503
    assert "postgres unreachable" in r.json()["reasons"]
    assert "127.0.0.1" not in r.text and "api_role" not in r.text


def test_startup_reconcile_closes_pending_promotion(
    db: Db, api_settings: ApiSettings, tmp_path: Path
) -> None:
    reg = FilesystemRegistry(tmp_path / "reg2")
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    _, artifact = save_model(model_dir)
    version = reg.register("rm", str(model_dir), artifact, make_manifest("run-0"), {"m": 1.0})
    reg.set_alias("rm", "champion", version)
    db["super"].execute("TRUNCATE core.promotions")
    db["super"].execute(
        "INSERT INTO core.promotions (model_name, to_version, kind, actor) "
        "VALUES ('rm', %s, 'promote', 'x')",
        (version,),
    )
    with TestClient(create_app(api_settings, reg)):
        pass
    row = db["super"].execute("SELECT state FROM core.promotions WHERE model_name='rm'").fetchone()
    assert row is not None and row[0] == "DONE"


class _ExplodingRegistry(FilesystemRegistry):
    def resolve(self, name: str, alias: str) -> int | None:
        raise RuntimeError("registry blew up")


def test_startup_survives_a_registry_error_during_reconcile(
    db: Db, api_settings: ApiSettings, tmp_path: Path
) -> None:
    db["super"].execute("TRUNCATE core.promotions")
    db["super"].execute(
        "INSERT INTO core.promotions (model_name, to_version, kind, actor) "
        "VALUES ('rm', 1, 'promote', 'x')"
    )
    with TestClient(create_app(api_settings, _ExplodingRegistry(tmp_path / "reg3"))) as client:
        assert client.get("/healthz").status_code == 200
        ready = client.get("/readyz")
        assert ready.status_code == 503
        assert "registry unreachable" in ready.json()["reasons"]
        assert "blew up" not in ready.text and "RuntimeError" not in ready.text
    row = db["super"].execute("SELECT state FROM core.promotions WHERE model_name='rm'").fetchone()
    assert row is not None and row[0] == "PENDING"


def test_main_exits_2_with_a_clean_message_when_registry_settings_are_incomplete(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PEYTO_API_DSN", "postgresql://api_role@127.0.0.1:1/x")
    monkeypatch.delenv("PEYTO_REGISTRY_ROOT", raising=False)
    monkeypatch.delenv("PEYTO_REGISTRY", raising=False)
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("must not start serving"))
    with pytest.raises(SystemExit) as info:
        main([])
    assert info.value.code == 2
    assert "PEYTO_REGISTRY_ROOT" in capsys.readouterr().err


def test_plugins_list_includes_active_model_images(api_client: ApiClientFactory, db: Db) -> None:
    ref = f"registry.example.com/peyto/models@sha256:{'e' * 64}"
    db["super"].execute("DELETE FROM core.model_images")
    caps = (
        '{"requires_fit": true, "global_model": true, "past_covariates": false,'
        ' "future_covariates": false, "static_covariates": false, "output": "point"}'
    )
    db["super"].execute(
        "INSERT INTO core.model_images (ref, repository, lock_hash, plugin, plugin_version,"
        " capabilities, params_schema, contract, python, peyto_version, conformance,"
        " requirements, created_by) VALUES (%s, 'peyto/models', 'l', 'img_plugin', '2.0.0',"
        " %s, '{}', '1.0', '3.12', '0.1', 'passed', '{}', 'tester')",
        (ref, caps),
    )
    try:
        client = api_client()
        items = {p["name"]: p for p in client.get("/v1/plugins").json()}
        assert items["img_plugin"]["image"] == ref
        assert items["img_plugin"]["conformance"] == "passed"
        assert items["seasonal_naive"]["image"] is None
        assert client.get("/v1/plugins/img_plugin").json()["version"] == "2.0.0"
    finally:
        db["super"].execute("DELETE FROM core.model_images")


def _registered(tmp_path: Path, name: str) -> FilesystemRegistry:
    reg = FilesystemRegistry(tmp_path / "regbf")
    model_dir = tmp_path / "mbf"
    model_dir.mkdir()
    _, artifact = save_model(model_dir)
    version = reg.register(name, str(model_dir), artifact, make_manifest("run-0"), {"m": 1.0})
    reg.set_alias(name, "champion", version)
    return reg


def _seed_spec(db: Db, name: str) -> None:
    db["super"].execute("TRUNCATE core.promotions")
    db["super"].execute(
        "INSERT INTO core.specs (name, latest_version) VALUES (%s, 1) ON CONFLICT DO NOTHING",
        (name,),
    )


def test_reconcile_never_backfills_a_champion_from_the_registry_alias(
    db: Db, api_settings: ApiSettings, tmp_path: Path
) -> None:
    from peyto.api.app import _reconcile

    reg = _registered(tmp_path, "bfspec")
    _seed_spec(db, "bfspec")
    with TestClient(create_app(api_settings, reg)):  # startup reconcile
        pass
    _reconcile(api_settings, reg)  # what the periodic loop runs
    count = db["super"].execute("SELECT count(*) FROM core.promotions").fetchone()
    assert count == (0,)  # an alias anyone could move is not a champion


def test_backfill_command_records_the_alias_once_and_says_so(
    db: Db,
    api_settings: ApiSettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reg = _registered(tmp_path, "bfspec")
    _seed_spec(db, "bfspec")
    monkeypatch.setattr("peyto.api.app.build_registry", lambda _settings: reg)
    monkeypatch.setattr("peyto.api.app.ApiSettings.from_env", classmethod(lambda c: api_settings))
    for _ in range(2):
        main(["backfill-champions", "--dsn", api_settings.dsn])
    out = capsys.readouterr().out
    assert out.count("recorded bfspec champion v1") == 1
    assert "0 champion(s) recorded" in out
    rows = db["super"].execute("SELECT actor, state, to_version FROM core.promotions").fetchall()
    assert rows == [("backfill", "DONE", 1)]
