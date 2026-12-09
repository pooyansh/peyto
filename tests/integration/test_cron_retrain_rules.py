"""Cron retrains follow the stored rule, obey RET-5 and reach the ledger only through a function."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from api_job_support import spec_content

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
INSTANT = datetime(2026, 12, 7, 2, 0, tzinfo=UTC)
RULES = [
    {"name": "nightly", "strategy": "full", "cron": "0 2 * * *", "window": "30d"},
    {"name": "weekly", "strategy": "incremental", "cron": "0 3 * * 1", "budget": {"epochs": 2}},
    {"name": "decay_only", "strategy": "full", "on": {"skill_below": 0.0, "for_origins": 3}},
]


@pytest.fixture
def spec(api_client: ApiClientFactory) -> str:  # noqa: F811
    name = f"rr_{uuid4().hex[:8]}"
    content = spec_content(name)
    content["retrain"] = RULES
    assert api_client(("modeler",)).post("/v1/specs", json=content).status_code == 201
    return name


def _post(client: Any, spec: str, rule: str, at: datetime = INSTANT, **extra: Any) -> Any:
    body = {
        "spec": spec,
        "steps": ["backtest", "train"],
        "scheduled_at": at.isoformat(),
        "retrain": {"rule": rule, **extra},
    }
    return client.post("/v1/chains", json=body)


def test_the_payload_comes_from_the_stored_rule_not_the_request(
    spec: str,
    db: Db,
    api_client: ApiClientFactory,  # noqa: F811
) -> None:
    resp = _post(
        api_client(("service",)), spec, "nightly", strategy="incremental", window="1d", replay=0.5
    )
    assert resp.status_code == 201, resp.text
    payloads = (
        db["super"]
        .execute("SELECT payload FROM core.jobs WHERE spec_name = %s", (spec,))
        .fetchall()
    )
    assert len(payloads) == 2
    for (payload,) in payloads:
        assert payload["strategy"] == "full" and payload["window"] == "30d"
        assert "replay" not in payload and payload["trigger"] == "cron"


@pytest.mark.parametrize("rule", ["nope", "decay_only"])
def test_an_unknown_or_non_cron_rule_is_422(
    spec: str,
    rule: str,
    api_client: ApiClientFactory,  # noqa: F811
) -> None:
    assert _post(api_client(("service",)), spec, rule).status_code == 422


def test_a_second_retrain_while_one_is_in_flight_is_409_and_recorded_superseded(
    spec: str,
    db: Db,
    api_client: ApiClientFactory,  # noqa: F811
) -> None:
    client = api_client(("service",))
    assert _post(client, spec, "nightly").status_code == 201
    later = INSTANT + timedelta(hours=1)
    resp = _post(client, spec, "weekly", later)
    assert resp.status_code == 409, resp.text
    [(count,)] = (
        db["super"]
        .execute("SELECT count(*) FROM core.chains WHERE spec_name = %s", (spec,))
        .fetchall()
    )
    assert count == 1
    rows = (
        db["super"]
        .execute(
            "SELECT rule, state, reason, trigger, chain_id FROM monitoring.retrains"
            " WHERE spec = %s ORDER BY rule",
            (spec,),
        )
        .fetchall()
    )
    assert rows == [
        ("nightly", "triggered", None, "cron", rows[0][4]),
        ("weekly", "superseded", "in_flight", "cron", None),
    ]
    # once the first retrain finished the spec is free again
    db["super"].execute("UPDATE core.jobs SET state = 'SUCCEEDED' WHERE spec_name = %s", (spec,))
    assert _post(client, spec, "weekly", later + timedelta(hours=1)).status_code == 201


def test_a_repeat_of_the_in_flight_chain_itself_is_not_a_conflict(
    spec: str,
    api_client: ApiClientFactory,  # noqa: F811
) -> None:
    client = api_client(("service",))
    assert _post(client, spec, "nightly").status_code == 201
    assert _post(client, spec, "nightly").status_code == 200


def test_api_role_cannot_insert_into_the_ledger_directly(db: Db) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["api"].execute(
            "INSERT INTO monitoring.retrains (spec, rule, last_origin, strategy, state)"
            " VALUES ('s', 'r', now(), 'full', 'promoted')"
        )


def test_the_ledger_function_rejects_a_chain_that_is_not_a_cron_retrain(spec: str, db: Db) -> None:
    db["super"].execute(
        "INSERT INTO core.chains (spec_name, origin, steps, purpose, idempotency_key)"
        " VALUES (%s, now(), '{train}', 'adhoc', %s)",
        (spec, f"retrain:{spec}:nightly:2026-12-07T00:00:00+00:00"),
    )
    [(chain,)] = (
        db["super"].execute("SELECT id FROM core.chains WHERE spec_name = %s", (spec,)).fetchall()
    )
    with pytest.raises(psycopg.errors.CheckViolation):
        db["api"].execute(
            "SELECT monitoring.record_cron_retrain(%s, 'nightly', now(), %s, 'full')",
            (spec, chain),
        )


def test_the_ledger_function_binds_the_rule_of_the_chain(
    spec: str,
    db: Db,
    api_client: ApiClientFactory,  # noqa: F811
) -> None:
    assert _post(api_client(("service",)), spec, "nightly").status_code == 201
    [(chain,)] = (
        db["super"].execute("SELECT id FROM core.chains WHERE spec_name = %s", (spec,)).fetchall()
    )
    with pytest.raises(psycopg.errors.CheckViolation):  # a chain of rule nightly, named weekly
        db["api"].execute(
            "SELECT monitoring.record_cron_retrain(%s, 'weekly', now(), %s, 'incremental')",
            (spec, chain),
        )


def test_the_ledger_functions_pin_the_search_path(db: Db) -> None:
    rows = (
        db["super"]
        .execute(
            "SELECT proname, proconfig FROM pg_proc WHERE proname IN"
            " ('record_cron_retrain', 'record_cron_superseded')"
        )
        .fetchall()
    )
    assert len(rows) == 2
    for _, config in rows:
        assert config == ["search_path=pg_catalog, pg_temp"]
