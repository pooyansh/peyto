"""Model, gate, promotion and rollback routes against real Postgres and a filesystem registry."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from contract import make_manifest, save_model
from psycopg.types.json import Jsonb

from peyto.api.settings import ApiSettings
from peyto.plugins.discovery import discover_plugins
from peyto.promotion.evidence import assemble_evidence
from peyto.registry import FilesystemRegistry, ReadOnlyRegistry
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
GOOD = {"skill_vs_snaive": 0.2, "wape": 0.10, "coverage80": 0.8}
WEAK = {"skill_vs_snaive": 0.01, "wape": 0.10, "coverage80": 0.8}


def _spec_dict(name: str, gate: dict[str, Any]) -> dict[str, Any]:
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
            "grid": {"kind": "fixed", "every": "10m"},
            "data_lag": "6h",
            "runs": [{"name": "daily", "on": "period", "steps": ["predict"]}],
        },
        "model": {
            "plugin": "seasonal_naive",
            "plugin_version": ">=0.1,<1",
            "params": {"season_length": 5},
            "quantiles": [0.1, 0.5, 0.9],
        },
        "horizon": {"steps": 10, "gap": 0},
        "backtest": {"strategy": "expanding", "n_origins": 6, "step": 5, "metrics": ["wape"]},
        "promotion": {"gate": gate},
        "monitoring": {"actuals": {"feature_service": "labels_daily_v1"}},
    }


CONFIG_HASH = "cfg-hash"


class Env:
    """A registered spec plus helpers to register versions into the shared registry."""

    def __init__(
        self,
        name: str,
        registry: FilesystemRegistry,
        tmp: Path,
        db: Db,
        insert_job: Callable[..., UUID],
    ) -> None:
        self.name = name
        self.registry = registry
        self._tmp = tmp
        self._db = db
        self._insert_job = insert_job

    def backtest(
        self,
        metrics: dict[str, float],
        *,
        state: str = "SUCCEEDED",
        spec_version: int = 1,
        config_hash: str = CONFIG_HASH,
        champion: tuple[int, dict[str, float]] | None = None,
    ) -> UUID:
        """Record a backtest job and its forecast.backtests row; return the job id."""
        job_id = self._insert_job(
            self._db["super"], kind="backtest", queue="experiment", spec_name=self.name, state=state
        )
        self._db["super"].execute(
            "INSERT INTO forecast.backtests (job_id, attempt, spec, spec_version, config_hash,"
            " plugin, plugin_version, origins, metrics, champion_version, champion_metrics)"
            " VALUES (%s, 1, %s, %s, %s, 'seasonal_naive', '0.1.0', %s, %s, %s, %s)",
            (
                job_id,
                self.name,
                spec_version,
                config_hash,
                [],
                Jsonb(metrics),
                champion[0] if champion else None,
                Jsonb(champion[1]) if champion else None,
            ),
        )
        return job_id

    def version(
        self,
        metrics: dict[str, float],
        author: str = "alice",
        *,
        backtest_run_id: UUID | str | None = None,
        **tags: str,
    ) -> int:
        """Register a version; unless ``backtest_run_id`` is given, link a fresh good backtest."""
        run_id = self.backtest(metrics) if backtest_run_id is None else backtest_run_id
        model_dir = self._tmp / f"m{uuid4().hex[:6]}"
        model_dir.mkdir()
        _, artifact = save_model(model_dir)
        manifest = dataclasses.replace(
            make_manifest(f"run-{uuid4().hex[:6]}"),
            spec_name=self.name,
            backtest_run_id=str(run_id),
        )
        number = self.registry.register(self.name, str(model_dir), artifact, manifest, metrics)
        recorded = {
            "conformance": "passed",
            "submitted_by": author,
            "spec_version": "1",
            "config_hash": CONFIG_HASH,
            **tags,
        }
        for key, value in recorded.items():
            self.registry.set_tag(self.name, number, key, value)
        return number


@pytest.fixture
def make_env(
    db: Db, api_settings: ApiSettings, tmp_path: Path, insert_job: Callable[..., UUID]
) -> Callable[..., Env]:
    db["super"].execute("TRUNCATE core.promotions")

    def factory(gate: dict[str, Any] | None = None) -> Env:
        name = f"mdl_{uuid4().hex[:10]}"
        gate_cfg = gate or {"min": 0.05, "approval": "required"}
        spec = ForecastSpec.model_validate(_spec_dict(name, gate_cfg))
        stored = SpecStore().register(
            db["api"], spec, submitted_by="alice", plugins=discover_plugins()
        )
        assert stored.version.version == 1
        registry = FilesystemRegistry(api_settings.registry_root or "")
        return Env(name, registry, tmp_path, db, insert_job)

    return factory


def _promote(client: Any, env: Env, version: int, reason: str = "go") -> Any:
    return client.put(
        f"/v1/models/{env.name}/aliases/champion", json={"version": version, "reason": reason}
    )


def test_versions_listing_and_detail(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    v1, v2 = env.version(GOOD), env.version(GOOD)
    client = api_client()
    items = client.get(f"/v1/models/{env.name}/versions").json()
    assert [i["number"] for i in items] == [v1, v2]
    assert items[1]["aliases"] == ["challenger"]
    assert items[0]["tags"]["spec_name"] == env.name
    assert items[0]["created_at"]
    assert client.get(f"/v1/models/{env.name}/versions/{v1}").json()["number"] == v1
    assert client.get(f"/v1/models/{env.name}/versions/99").status_code == 404
    assert client.get("/v1/models/nope/versions").status_code == 404


def test_runnable_empty_for_installed_plugin_and_horizon_check(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    v = env.version(GOOD)
    body = api_client().get(f"/v1/models/{env.name}/versions/{v}/runnable?horizon=3").json()
    assert body == {"runnable": True, "problems": []}


def test_runnable_reports_missing_plugin(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    v = env.version(GOOD)
    env.registry.set_tag(env.name, v, "plugin_version", "99.0.0")
    body = api_client().get(f"/v1/models/{env.name}/versions/{v}/runnable").json()
    assert body["runnable"] is False
    assert "not installed" in body["problems"][0]


def test_gate_dry_run_is_pending_approval_when_all_else_passes(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    v = env.version(GOOD)
    gate = api_client().get(f"/v1/models/{env.name}/versions/{v}/gate").json()
    status = {c["name"]: c["status"] for c in gate["checks"]}
    assert status["approved"] == "pending"
    assert gate["ready_for_approval"] is True
    assert gate["passed"] is False
    assert gate["approver"] is None
    assert all(s != "failed" for s in status.values())


def test_gate_dry_run_fails_with_reasons_for_weak_or_unrecorded_evidence(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    weak = env.version(WEAK)
    bare = env.version({}, conformance="")
    client = api_client()
    g1 = client.get(f"/v1/models/{env.name}/versions/{weak}/gate").json()
    assert any("below the minimum" in r for r in g1["reasons"])
    g2 = client.get(f"/v1/models/{env.name}/versions/{bare}/gate").json()
    assert g2["ready_for_approval"] is False
    assert g2["reasons"]


def test_gate_evidence_sees_metrics_through_a_read_only_registry(
    make_env: Callable[..., Env], db: Db
) -> None:
    env = make_env()
    v = env.version(GOOD)
    _, evidence = assemble_evidence(db["api"], ReadOnlyRegistry(env.registry), env.name, v)
    assert evidence.backtest is not None
    assert evidence.backtest.wape == GOOD["wape"]


def _backtest_exists_reason(client: Any, env: Env, version: int) -> tuple[str, str]:
    r = client.get(f"/v1/models/{env.name}/versions/{version}/gate")
    assert r.status_code == 200
    check = {c["name"]: c for c in r.json()["checks"]}["backtest_exists"]
    assert r.json()["ready_for_approval"] is (check["status"] == "passed")
    return check["status"], check["reason"]


def test_version_without_backtest_run_id_has_no_backtest_evidence(
    make_env: Callable[..., Env], api_client: ApiClientFactory, db: Db
) -> None:
    env = make_env()
    v = env.version(GOOD, backtest_run_id="")
    status, reason = _backtest_exists_reason(api_client(), env, v)
    assert (status, reason) == ("failed", "no backtest linked to this version")
    _, evidence = assemble_evidence(db["api"], env.registry, env.name, v)
    assert evidence.backtest is None


def test_malformed_or_unknown_backtest_run_id_is_no_evidence_without_500(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    client = api_client()
    for run_id in ("latest", str(uuid4())):
        v = env.version(GOOD, backtest_run_id=run_id)
        assert _backtest_exists_reason(client, env, v)[0] == "failed"


def test_backtest_job_state_comes_from_the_job_not_a_tag(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    v = env.version(GOOD, backtest_run_id=env.backtest(GOOD, state="RUNNING"))
    status, reason = _backtest_exists_reason(api_client(), env, v)
    assert status == "failed"
    assert "RUNNING" in reason


@pytest.mark.parametrize("override", [{"spec_version": 2}, {"config_hash": "other"}])
def test_backtest_of_another_spec_version_or_config_fails_backtest_exists(
    make_env: Callable[..., Env], api_client: ApiClientFactory, override: dict[str, Any]
) -> None:
    env = make_env()
    v = env.version(GOOD, backtest_run_id=env.backtest(GOOD, **override))
    status, reason = _backtest_exists_reason(api_client(), env, v)
    assert (status, reason) == ("failed", "backtest spec version or config does not match")


def test_champion_scored_on_the_same_origins_beats_its_registry_metrics(
    make_env: Callable[..., Env], db: Db
) -> None:
    env = make_env()
    champion = env.version({**GOOD, "wape": 0.01}, author="bob")  # flattering own metrics
    env.registry.set_alias(env.name, "champion", champion)
    run = env.backtest(GOOD, champion=(champion, {"wape": 0.30}))
    candidate = env.version(GOOD, backtest_run_id=run)
    _, evidence = assemble_evidence(db["api"], env.registry, env.name, candidate)
    assert evidence.champion is not None
    assert evidence.champion.wape == 0.30


def test_champion_falls_back_to_registry_metrics_when_backtest_scored_another_champion(
    make_env: Callable[..., Env], db: Db
) -> None:
    env = make_env()
    old = env.version(GOOD)
    champion = env.version({**GOOD, "wape": 0.07})
    env.registry.set_alias(env.name, "champion", champion)
    run = env.backtest(GOOD, champion=(old, {"wape": 0.30}))
    candidate = env.version(GOOD, backtest_run_id=run)
    _, evidence = assemble_evidence(db["api"], env.registry, env.name, candidate)
    assert evidence.champion is not None
    assert evidence.champion.wape == 0.07


def test_promote_happy_path_moves_aliases_and_audits(
    make_env: Callable[..., Env], api_client: ApiClientFactory, db: Db
) -> None:
    env = make_env()
    v1, v2 = env.version(GOOD), env.version(GOOD)
    client = api_client(roles=("approver",), principal="bob")
    first = _promote(client, env, v1)
    assert first.status_code == 200, first.json()
    assert first.json() == {"champion": v1, "previous": None}
    second = _promote(client, env, v2)
    assert second.json() == {"champion": v2, "previous": v1}
    assert env.registry.resolve(env.name, "champion") == v2
    assert env.registry.resolve(env.name, "previous_champion") == v1
    row = (
        db["super"]
        .execute(
            "SELECT actor, state, gate->>'approver' FROM core.promotions "
            "WHERE model_name = %s AND to_version = %s",
            (env.name, v2),
        )
        .fetchone()
    )
    assert row == ("bob", "DONE", "bob")


def test_promote_gate_failure_is_409_with_reasons_and_changes_nothing(
    make_env: Callable[..., Env], api_client: ApiClientFactory, db: Db
) -> None:
    env = make_env()
    weak = env.version(WEAK)
    r = _promote(api_client(roles=("approver",)), env, weak)
    assert r.status_code == 409
    assert any("below the minimum" in x for x in r.json()["reasons"])
    assert r.json()["detail"]
    assert env.registry.resolve(env.name, "champion") is None
    count = (
        db["super"]
        .execute("SELECT count(*) FROM core.promotions WHERE model_name = %s", (env.name,))
        .fetchone()
    )
    assert count == (0,)


def test_promote_worse_than_champion_is_refused(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    good = env.version(GOOD)
    worse = env.version({**GOOD, "wape": 0.5})
    client = api_client(roles=("approver",))
    assert _promote(client, env, good).status_code == 200
    r = _promote(client, env, worse)
    assert r.status_code == 409
    assert any("champion WAPE" in x for x in r.json()["reasons"])


def test_promote_unknown_version_and_model_are_404(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    env.version(GOOD)
    client = api_client(roles=("approver",))
    assert _promote(client, env, 42).status_code == 404
    r = client.put("/v1/models/ghost/aliases/champion", json={"version": 1, "reason": ""})
    assert r.status_code == 404


def test_distinct_approver_refuses_the_author(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env({"min": 0.05, "approval": "required", "distinct_approver": True})
    v = env.version(GOOD, author="alice")
    refused = _promote(api_client(roles=("approver",), principal="alice"), env, v)
    assert refused.status_code == 409
    assert any("differ from the run's author" in x for x in refused.json()["reasons"])
    assert _promote(api_client(roles=("approver",), principal="bob"), env, v).status_code == 200


@pytest.mark.parametrize("roles", [("viewer",), ("modeler",)])
def test_non_approvers_cannot_promote_or_roll_back(
    make_env: Callable[..., Env], api_client: ApiClientFactory, roles: tuple[str, ...]
) -> None:
    env = make_env()
    v = env.version(GOOD)
    client = api_client(roles=roles)
    assert _promote(client, env, v).status_code == 403
    assert client.post(f"/v1/models/{env.name}:rollback", json={"reason": "x"}).status_code == 403


def test_rollback_after_two_promotions_and_nothing_left(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    v1, v2 = env.version(GOOD), env.version(GOOD)
    client = api_client(roles=("approver",))
    _promote(client, env, v1)
    _promote(client, env, v2)
    r = client.post(f"/v1/models/{env.name}:rollback", json={"reason": "bad day"})
    assert r.status_code == 200, r.json()
    assert r.json() == {"champion": v1, "previous": None}
    assert env.registry.resolve(env.name, "champion") == v1
    again = client.post(f"/v1/models/{env.name}:rollback", json={"reason": "again"})
    assert again.status_code == 409


def test_rollback_to_unknown_version_is_409(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    v1, v2 = env.version(GOOD), env.version(GOOD)
    client = api_client(roles=("approver",))
    _promote(client, env, v1)
    _promote(client, env, v2)
    r = client.post(f"/v1/models/{env.name}:rollback", json={"reason": "x", "to_version": 77})
    assert r.status_code == 409


def test_promotions_history_newest_first_and_paged(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    v1, v2 = env.version(GOOD), env.version(GOOD)
    client = api_client(roles=("approver",))
    _promote(client, env, v1)
    _promote(client, env, v2)
    client.post(f"/v1/models/{env.name}:rollback", json={"reason": "r"})
    client = api_client()
    page = client.get(f"/v1/models/{env.name}/promotions").json()
    assert [(i["kind"], i["to_version"]) for i in page["items"]] == [
        ("rollback", v1),
        ("promote", v2),
        ("promote", v1),
    ]
    assert page["total"] == 3
    second = client.get(f"/v1/models/{env.name}/promotions?limit=1&offset=1").json()
    assert [i["to_version"] for i in second["items"]] == [v2]
    assert client.get("/v1/models/ghost/promotions").status_code == 404


MODEL_IMAGE = f"registry.example.com/peyto/models@sha256:{'f' * 64}"


@pytest.fixture
def image_catalog_row(db: Db) -> Any:
    db["super"].execute("DELETE FROM core.model_images")
    caps = (
        '{"requires_fit": true, "global_model": true, "past_covariates": false,'
        ' "future_covariates": false, "static_covariates": false, "output": "point"}'
    )
    db["super"].execute(
        "INSERT INTO core.model_images (ref, repository, lock_hash, plugin, plugin_version,"
        " capabilities, params_schema, contract, python, peyto_version, conformance,"
        " requirements, created_by) VALUES (%s, 'peyto/models', 'l', 'catalog_only', '1.0.0',"
        " %s, '{}', '1.0', '3.12', '0.1', 'passed', '{}', 'tester')",
        (MODEL_IMAGE, caps),
    )
    yield
    db["super"].execute("DELETE FROM core.model_images")


def _image_version(env: Env) -> int:
    v = env.version(GOOD, plugin="catalog_only", plugin_version="1.0.0", model_image=MODEL_IMAGE)
    return v


def test_a_version_trained_in_an_image_is_runnable_only_with_a_container_backend(
    make_env: Callable[..., Env],
    image_catalog_row: None,
    api_settings: ApiSettings,
    db: Db,
) -> None:
    from api_fixtures import make_key
    from fastapi.testclient import TestClient

    from peyto.api.app import create_app

    env = make_env()
    v = _image_version(env)
    key = make_key(db["api"], "tester", ["viewer"])

    def runnable(*, backend: bool) -> dict[str, Any]:
        settings = api_settings.model_copy(update={"container_backend": backend})
        with TestClient(
            create_app(settings, registry=env.registry), headers={"X-API-Key": key}
        ) as c:
            body: dict[str, Any] = c.get(f"/v1/models/{env.name}/versions/{v}/runnable").json()
            return body

    assert runnable(backend=True) == {"runnable": True, "problems": []}
    refused = runnable(backend=False)
    assert refused["runnable"] is False
    assert "no container executor" in refused["problems"][0]


def test_gate_sees_an_image_version_as_loadable_through_the_catalog(
    make_env: Callable[..., Env],
    image_catalog_row: None,
    db: Db,
    connect_as: Callable[..., psycopg.Connection[Any]],
) -> None:
    from peyto.plugins.catalog import PluginCatalog

    env = make_env()
    v = _image_version(env)
    catalog = PluginCatalog(lambda: connect_as("api_role"))
    _, without = assemble_evidence(db["api"], env.registry, env.name, v)
    _, with_image = assemble_evidence(
        db["api"], env.registry, env.name, v, catalog=catalog, container_backend=True
    )
    assert without.loadable.plugin_installed is False
    assert with_image.loadable.plugin_installed is True


def test_retiring_an_image_does_not_unrun_the_versions_trained_in_it(
    make_env: Callable[..., Env],
    image_catalog_row: None,
    api_settings: ApiSettings,
    db: Db,
    connect_as: Callable[..., psycopg.Connection[Any]],
) -> None:
    from api_fixtures import make_key
    from fastapi.testclient import TestClient

    from peyto.api.app import create_app
    from peyto.plugins.catalog import PluginCatalog

    env = make_env()
    v = _image_version(env)
    db["super"].execute("UPDATE core.model_images SET retired_at = now()")
    key = make_key(db["api"], "tester", ["viewer"])
    settings = api_settings.model_copy(update={"container_backend": True})
    with TestClient(create_app(settings, registry=env.registry), headers={"X-API-Key": key}) as c:
        body = c.get(f"/v1/models/{env.name}/versions/{v}/runnable").json()
    assert body == {"runnable": True, "problems": []}
    catalog = PluginCatalog(lambda: connect_as("api_role"))
    _, evidence = assemble_evidence(
        db["api"], env.registry, env.name, v, catalog=catalog, container_backend=True
    )
    assert evidence.loadable.plugin_installed is True
