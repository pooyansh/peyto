"""Model, gate, promotion and rollback routes against real Postgres and a filesystem registry."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from contract import make_manifest, save_model

from peyto.api._gate_evidence import assemble_evidence
from peyto.api.settings import ApiSettings
from peyto.plugins.discovery import discover_plugins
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


class Env:
    """A registered spec plus helpers to register versions into the shared registry."""

    def __init__(self, name: str, registry: FilesystemRegistry, tmp: Path) -> None:
        self.name = name
        self.registry = registry
        self._tmp = tmp

    def version(self, metrics: dict[str, float], author: str = "alice", **tags: str) -> int:
        model_dir = self._tmp / f"m{uuid4().hex[:6]}"
        model_dir.mkdir()
        _, artifact = save_model(model_dir)
        manifest = dataclasses.replace(make_manifest(f"run-{uuid4().hex[:6]}"), spec_name=self.name)
        number = self.registry.register(self.name, str(model_dir), artifact, manifest, metrics)
        recorded = {
            "backtest_state": "SUCCEEDED",
            "conformance": "passed",
            "submitted_by": author,
            "spec_version": "1",
            **tags,
        }
        for key, value in recorded.items():
            self.registry.set_tag(self.name, number, key, value)
        return number


@pytest.fixture
def make_env(db: Db, api_settings: ApiSettings, tmp_path: Path) -> Callable[..., Env]:
    db["super"].execute("TRUNCATE core.promotions")

    def factory(gate: dict[str, Any] | None = None) -> Env:
        name = f"mdl_{uuid4().hex[:10]}"
        gate_cfg = gate or {"min": 0.05, "approval": "required"}
        spec = ForecastSpec.model_validate(_spec_dict(name, gate_cfg))
        stored = SpecStore().register(
            db["api"], spec, submitted_by="alice", plugins=discover_plugins()
        )
        assert stored.version.version == 1
        return Env(name, FilesystemRegistry(api_settings.registry_root or ""), tmp_path)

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


def test_non_numeric_backtest_spec_version_fails_backtest_exists_without_500(
    make_env: Callable[..., Env], api_client: ApiClientFactory
) -> None:
    env = make_env()
    v = env.version(GOOD, backtest_spec_version="latest")
    r = api_client().get(f"/v1/models/{env.name}/versions/{v}/gate")
    assert r.status_code == 200
    checks = {c["name"]: c for c in r.json()["checks"]}
    assert checks["backtest_exists"]["status"] == "failed"
    assert r.json()["ready_for_approval"] is False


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
