"""Promotions and rollbacks appear in lineage as ``{spec}.promote`` COMPLETE events (LIN-3)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from test_api_models import GOOD, Env, _promote, make_env  # noqa: F401

from peyto.lineage.emitters import EVENTS_FILE

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def lineage_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Set before the app is built: its lifespan reads the lineage env."""
    directory = tmp_path / "lineage"
    monkeypatch.setenv("OPENLINEAGE_FILE_DIR", str(directory))
    monkeypatch.setenv("OPENLINEAGE_NAMESPACE", "test-ns")
    return directory


def _events(directory: Path, spec: str) -> list[dict[str, Any]]:
    lines = (directory / EVENTS_FILE).read_text("utf-8").splitlines()
    return [e for e in map(json.loads, lines) if e["job"]["name"] == f"{spec}.promote"]


def test_promote_and_rollback_each_emit_one_promote_event(
    make_env: Callable[..., Env], api_client: ApiClientFactory, lineage_dir: Path
) -> None:
    env = make_env()
    v1, v2 = env.version(GOOD), env.version(GOOD)
    client = api_client(roles=("approver",), principal="bob")
    assert _promote(client, env, v1).status_code == 200
    assert _promote(client, env, v2).status_code == 200
    assert client.post(f"/v1/models/{env.name}:rollback", json={"reason": "x"}).status_code == 200

    events = _events(lineage_dir, env.name)
    assert [e["eventType"] for e in events] == ["COMPLETE"] * 3
    assert len({e["run"]["runId"] for e in events}) == 3
    first, second, rolled = events
    assert [i["name"] for i in second["inputs"]] == [f"models/{env.name}/versions/{v2}"]
    assert [o["name"] for o in second["outputs"]] == [f"models/{env.name}/aliases/champion"]
    assert second["job"]["namespace"] == "test-ns"
    assert second["run"]["facets"]["forecastManifest"]["previousVersion"] == v1
    assert [i["name"] for i in rolled["inputs"]] == [f"models/{env.name}/versions/{v1}"]
    assert first["run"]["facets"]["forecastManifest"]["modelVersion"] == v1


def test_a_refused_promotion_emits_nothing(
    make_env: Callable[..., Env], api_client: ApiClientFactory, lineage_dir: Path
) -> None:
    env = make_env()
    weak = env.version({"skill_vs_snaive": 0.01, "wape": 0.10, "coverage80": 0.8})
    client = api_client(roles=("approver",))
    assert _promote(client, env, weak).status_code == 409
    assert not (lineage_dir / EVENTS_FILE).exists()
