"""I-28: official chains are keyed per rule, so two rules on one origin keep their own steps."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from api_job_support import spec_content

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
ORIGIN = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)


@pytest.fixture
def spec(api_client: ApiClientFactory) -> str:  # noqa: F811
    name = f"rk_{uuid4().hex[:8]}"
    content = spec_content(name)
    content["time"]["runs"] = [
        {"name": "tick", "on": "period", "steps": ["predict"]},
        {"name": "hourly", "cron": "0 * * * *", "steps": ["predict", "evaluate"]},
    ]
    assert api_client(("modeler",)).post("/v1/specs", json=content).status_code == 201
    return name


def _post(client: Any, spec: str, rule: str | None, steps: list[str]) -> Any:
    body: dict[str, Any] = {"spec": spec, "steps": steps, "origin": ORIGIN.isoformat()}
    if rule is not None:
        body["rule"] = rule
    return client.post("/v1/chains", json=body)


def test_two_rules_on_the_same_origin_get_two_chains_with_their_own_steps(
    spec: str,
    db: Db,
    api_client: ApiClientFactory,  # noqa: F811
) -> None:
    client = api_client(("service",))
    assert _post(client, spec, "tick", ["predict"]).status_code == 201
    assert _post(client, spec, "hourly", ["predict", "evaluate"]).status_code == 201
    assert _post(client, spec, "tick", ["predict"]).status_code == 200  # still idempotent
    chains = (
        db["super"]
        .execute(
            "SELECT idempotency_key, steps, cardinality(job_ids) FROM core.chains"
            " WHERE spec_name = %s ORDER BY idempotency_key",
            (spec,),
        )
        .fetchall()
    )
    assert [(c[1], c[2]) for c in chains] == [(["predict", "evaluate"], 2), (["predict"], 1)]
    assert chains[0][0] == f"official:{spec}:hourly:{ORIGIN.isoformat()}"


def test_a_request_without_a_rule_keeps_the_legacy_key(
    spec: str,
    db: Db,
    api_client: ApiClientFactory,  # noqa: F811
) -> None:
    assert _post(api_client(("service",)), spec, None, ["predict"]).status_code == 201
    [(key,)] = (
        db["super"]
        .execute("SELECT idempotency_key FROM core.chains WHERE spec_name = %s", (spec,))
        .fetchall()
    )
    assert key == f"official:{spec}:{ORIGIN.isoformat()}"


def test_an_unknown_rule_is_422(spec: str, api_client: ApiClientFactory) -> None:  # noqa: F811
    assert _post(api_client(("service",)), spec, "nope", ["predict"]).status_code == 422
