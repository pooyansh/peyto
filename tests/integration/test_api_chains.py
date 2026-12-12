"""POST/GET /v1/chains: tick collapse, origin rules, pinning, cross-queue status, roles."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from api_job_support import AT, new_spec, spec_content

from peyto.plugins.discovery import discover_plugins
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
# With a 10-minute grid and a 1h lag, ticks in [13:00, 13:10) all derive the origin 11:50.
TICK = datetime(2026, 12, 7, 13, 0, tzinfo=UTC)
TICK_ORIGIN = datetime(2026, 12, 7, 11, 50, tzinfo=UTC)
ORIGIN = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)


@pytest.fixture
def spec(db: Db) -> str:
    return new_spec(db)


def test_ten_ticks_in_one_period_collapse_onto_one_chain(
    api_client: ApiClientFactory, spec: str
) -> None:
    client = api_client(roles=("service",))
    responses = [
        client.post(
            "/v1/chains",
            json={
                "spec": spec,
                "steps": ["predict"],
                "scheduled_at": (TICK + timedelta(seconds=50 * i)).isoformat(),
            },
        )
        for i in range(10)
    ]
    assert [r.status_code for r in responses] == [201] + [200] * 9
    assert [r.json()["created"] for r in responses] == [True] + [False] * 9
    assert len({r.json()["chain_id"] for r in responses}) == 1
    assert datetime.fromisoformat(responses[0].json()["origin"]) == TICK_ORIGIN


def test_origin_that_is_not_a_period_start_is_422(api_client: ApiClientFactory, spec: str) -> None:
    r = api_client(roles=("service",)).post(
        "/v1/chains",
        json={"spec": spec, "steps": ["predict"], "origin": "2026-12-07T12:03:00Z"},
    )
    assert r.status_code == 422
    assert "period start" in r.json()["detail"]


@pytest.mark.parametrize(
    "extra",
    [
        {"steps": ["bogus"], "origin": "2026-12-07T12:00:00Z"},
        {"steps": [], "origin": "2026-12-07T12:00:00Z"},
        {"steps": ["predict"]},
        {
            "steps": ["predict"],
            "origin": "2026-12-07T12:00:00Z",
            "scheduled_at": "2026-12-07T13:00:00Z",
        },
        {"steps": ["materialize"], "origin": "2026-12-07T12:00:00Z"},
    ],
)
def test_bad_chain_requests_are_422(
    api_client: ApiClientFactory, spec: str, extra: dict[str, Any]
) -> None:
    r = api_client(roles=("service",)).post("/v1/chains", json={"spec": spec, **extra})
    assert r.status_code == 422


def test_unknown_spec_is_404(api_client: ApiClientFactory) -> None:
    r = api_client(roles=("admin",)).post(
        "/v1/chains", json={"spec": "nope", "steps": ["predict"], "origin": ORIGIN.isoformat()}
    )
    assert r.status_code == 404


def test_chain_status_spans_queues(api_client: ApiClientFactory, db: Db, spec: str) -> None:
    created = api_client(roles=("service",)).post(
        "/v1/chains",
        json={
            "spec": spec,
            "steps": ["train", "predict", "evaluate"],
            "origin": ORIGIN.isoformat(),
        },
    )
    chain_id = created.json()["chain_id"]
    viewer = api_client()
    body = viewer.get(f"/v1/chains/{chain_id}").json()
    assert body["status"] == "PENDING" and body["spec"] == spec
    assert [(s["kind"], s["queue"], s["state"]) for s in body["steps"]] == [
        ("train", "experiment", "PENDING"),
        ("predict", "inference", "PENDING"),
        ("evaluate", "monitoring", "PENDING"),
    ]
    job_ids = [s["job_id"] for s in body["steps"]]
    db["super"].execute("UPDATE core.jobs SET state = 'SUCCEEDED' WHERE id = %s", (job_ids[0],))
    db["super"].execute(
        "UPDATE core.jobs SET state = 'FAILED', error = 'boom', attempts = 3 WHERE id = %s",
        (job_ids[1],),
    )
    body = viewer.get(f"/v1/chains/{chain_id}").json()
    assert body["status"] == "FAILED"
    assert [s["state"] for s in body["steps"]] == ["SUCCEEDED", "FAILED", "PENDING"]
    assert (body["steps"][1]["error"], body["steps"][1]["attempts"]) == ("boom", 3)


def test_backfill_pins_as_of_to_period_end_plus_lag(
    api_client: ApiClientFactory, db: Db, spec: str
) -> None:
    client = api_client(roles=("service",))
    client.post(
        "/v1/chains", json={"spec": spec, "steps": ["predict"], "origin": ORIGIN.isoformat()}
    )
    row = db["super"].execute("SELECT as_of, pin_as_of FROM core.jobs").fetchone()
    assert row == (ORIGIN + timedelta(minutes=10) + timedelta(hours=1), True)


def test_scheduled_tick_and_at_run_backfill_do_not_pin(
    api_client: ApiClientFactory, db: Db, spec: str
) -> None:
    client = api_client(roles=("service",))
    client.post(
        "/v1/chains", json={"spec": spec, "steps": ["predict"], "scheduled_at": TICK.isoformat()}
    )
    client.post(
        "/v1/chains",
        json={
            "spec": spec,
            "steps": ["predict"],
            "origin": (ORIGIN - timedelta(hours=1)).isoformat(),
            "as_of": "at_run",
        },
    )
    rows = db["super"].execute("SELECT as_of, pin_as_of FROM core.jobs").fetchall()
    assert rows == [(None, False), (None, False)]


def test_explicit_as_of_is_pinned(api_client: ApiClientFactory, db: Db, spec: str) -> None:
    as_of = datetime(2026, 12, 7, 20, tzinfo=UTC)
    api_client(roles=("admin",)).post(
        "/v1/chains",
        json={
            "spec": spec,
            "steps": ["predict"],
            "origin": ORIGIN.isoformat(),
            "as_of": as_of.isoformat(),
        },
    )
    assert db["super"].execute("SELECT as_of, pin_as_of FROM core.jobs").fetchone() == (
        as_of,
        True,
    )


def test_chain_creation_creates_the_origin_partition(
    api_client: ApiClientFactory, db: Db, spec: str
) -> None:
    api_client(roles=("service",)).post(
        "/v1/chains", json={"spec": spec, "steps": ["predict"], "origin": ORIGIN.isoformat()}
    )
    row = (
        db["super"]
        .execute(
            "SELECT count(*) FROM pg_class WHERE relname = %s", (f"forecasts_{spec}_20261207",)
        )
        .fetchone()
    )
    assert row == (1,)


@pytest.mark.parametrize("roles", [("viewer",), ("modeler",), ("approver",)])
def test_only_service_or_admin_create_chains(
    api_client: ApiClientFactory, spec: str, roles: tuple[str, ...]
) -> None:
    r = api_client(roles=roles).post(
        "/v1/chains", json={"spec": spec, "steps": ["predict"], "origin": ORIGIN.isoformat()}
    )
    assert r.status_code == 403


def test_get_chain_needs_key_and_404_for_unknown(api_client: ApiClientFactory) -> None:
    unknown = "00000000-0000-0000-0000-000000000000"
    assert api_client(roles=None).get(f"/v1/chains/{unknown}").status_code == 401
    assert api_client().get(f"/v1/chains/{unknown}").status_code == 404


def test_spec_whose_grid_cannot_be_rebuilt_is_422(api_client: ApiClientFactory, db: Db) -> None:
    name = new_spec(db)
    row = (
        db["super"]
        .execute("SELECT content FROM core.spec_versions WHERE spec_name = %s", (name,))
        .fetchone()
    )
    assert row is not None
    content = row[0]
    content["time"]["grid"] = {"kind": "fixed", "every": "0m"}
    db["super"].execute(
        "UPDATE core.spec_versions SET content = %s::jsonb WHERE spec_name = %s",
        (json.dumps(content), name),
    )
    r = api_client(roles=("service",)).post(
        "/v1/chains", json={"spec": name, "steps": ["predict"], "origin": ORIGIN.isoformat()}
    )
    assert r.status_code == 422
    assert "cannot build grid" in r.json()["detail"]


RETRAIN = {"rule": "weekly"}
STORED_RULES = [
    {"name": "weekly", "strategy": "full", "cron": "0 2 * * 1", "window": "30d"},
    {"name": "nightly", "strategy": "incremental", "cron": "0 2 * * *", "budget": {"epochs": 3}},
]


@pytest.fixture
def retrain_spec(db: Db) -> str:
    """A spec whose stored retrain rules are STORED_RULES."""
    name = f"rt_{uuid4().hex[:10]}"
    content = spec_content(name)
    content["retrain"] = STORED_RULES
    SpecStore().register(
        db["api"],
        ForecastSpec.model_validate(content),
        submitted_by="alice",
        plugins=discover_plugins(),
        at=AT,
    )
    return name


def _retrain_body(spec: str, **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "spec": spec,
        "steps": ["backtest", "train"],
        "scheduled_at": TICK.isoformat(),
        "retrain": RETRAIN,
    }
    body.update(overrides)
    return body


def test_cron_retrain_chain_carries_the_rule_payload_on_both_steps(
    api_client: ApiClientFactory, db: Db, retrain_spec: str
) -> None:
    spec = retrain_spec
    client = api_client(roles=("service",))
    first = client.post("/v1/chains", json=_retrain_body(spec))
    assert first.status_code == 201
    rows = (
        db["super"]
        .execute(
            "SELECT kind, purpose, payload, idempotency_key FROM core.jobs"
            " WHERE spec_name = %s ORDER BY kind",
            (spec,),
        )
        .fetchall()
    )
    assert {r[0] for r in rows} == {"backtest", "train"}
    for _, purpose, payload, _key in rows:
        assert purpose == "adhoc"
        assert payload == {
            "retrain": True,
            "trigger": "cron",
            "rule": "weekly",
            "strategy": "full",
            "promotion": "auto",
            "window": "30d",
        }
    assert all(key.startswith(f"retrain:{spec}:cron:weekly:") for *_, key in rows)
    again = client.post("/v1/chains", json=_retrain_body(spec))
    assert (again.status_code, again.json()["created"]) == (200, False)
    assert again.json()["chain_id"] == first.json()["chain_id"]


def test_a_second_retrain_rule_in_the_same_slot_is_refused_while_one_is_in_flight(
    api_client: ApiClientFactory, retrain_spec: str
) -> None:
    client = api_client(roles=("service",))
    a = client.post("/v1/chains", json=_retrain_body(retrain_spec))
    b = client.post("/v1/chains", json=_retrain_body(retrain_spec, retrain={"rule": "nightly"}))
    assert (a.status_code, b.status_code) == (201, 409)


@pytest.mark.parametrize("steps", [["predict"], ["backtest", "predict"], ["evaluate"]])
def test_retrain_chains_only_backtest_and_train(
    api_client: ApiClientFactory, retrain_spec: str, steps: list[str]
) -> None:
    r = api_client(roles=("service",)).post(
        "/v1/chains", json=_retrain_body(retrain_spec, steps=steps)
    )
    assert r.status_code == 422


def _chain_payloads(db: Db, chain_id: str) -> dict[str, dict[str, Any]]:
    rows = (
        db["super"]
        .execute("SELECT kind, payload FROM core.jobs WHERE chain_id = %s", (chain_id,))
        .fetchall()
    )
    return {kind: payload for kind, payload in rows}


def _client(api_settings: Any, db: Db, *, backend: bool) -> Any:
    from api_fixtures import make_key
    from fastapi.testclient import TestClient

    from peyto.api.app import create_app
    from peyto.registry import FilesystemRegistry

    settings = api_settings.model_copy(update={"container_backend": backend})
    app = create_app(settings, registry=FilesystemRegistry(settings.registry_root or ""))
    key = make_key(db["api"], "svc", ["service"])
    return TestClient(app, headers={"X-API-Key": key})


@pytest.fixture
def image_spec(db: Db, connect_as: Any) -> Any:
    from api_job_support import image_only_spec, insert_model_image

    db["super"].execute("DELETE FROM core.model_images")
    insert_model_image(db["super"])
    yield image_only_spec(db, lambda: connect_as("api_role"))
    db["super"].execute("DELETE FROM core.model_images")


def test_chain_steps_share_fit_image(api_settings: Any, db: Db, image_spec: str) -> None:
    from api_job_support import IMAGE_REF

    with _client(api_settings, db, backend=True) as client:
        r = client.post(
            "/v1/chains",
            json={"spec": image_spec, "steps": ["backtest", "train"], "origin": ORIGIN.isoformat()},
        )
    assert r.status_code == 201, r.text
    payloads = _chain_payloads(db, r.json()["chain_id"])
    assert payloads["backtest"]["fit_image"] == payloads["train"]["fit_image"] == IMAGE_REF


def test_inprocess_chain_carries_no_fit_image(
    api_client: ApiClientFactory, db: Db, spec: str
) -> None:
    r = api_client(roles=("service",)).post(
        "/v1/chains",
        json={"spec": spec, "steps": ["backtest", "train"], "origin": ORIGIN.isoformat()},
    )
    assert r.status_code == 201, r.text
    assert all("fit_image" not in p for p in _chain_payloads(db, r.json()["chain_id"]).values())


def test_a_container_spec_is_refused_without_a_container_backend(
    api_settings: Any, db: Db, image_spec: str
) -> None:
    with _client(api_settings, db, backend=False) as client:
        r = client.post(
            "/v1/chains",
            json={"spec": image_spec, "steps": ["backtest", "train"], "origin": ORIGIN.isoformat()},
        )
    assert r.status_code == 422
    assert "no container executor" in r.json()["detail"]
    row = db["super"].execute(
        "SELECT count(*) FROM core.chains WHERE spec_name = %s", (image_spec,)
    )
    assert row.fetchone() == (0,)


def test_a_chain_without_fit_steps_needs_no_image(
    api_settings: Any, db: Db, image_spec: str
) -> None:
    with _client(api_settings, db, backend=False) as client:
        r = client.post(
            "/v1/chains",
            json={"spec": image_spec, "steps": ["predict"], "origin": ORIGIN.isoformat()},
        )
    assert r.status_code == 201, r.text


def test_reposting_a_chain_after_its_image_was_retired_collapses_onto_it(
    api_settings: Any, db: Db, image_spec: str
) -> None:
    body = {"spec": image_spec, "steps": ["backtest", "train"], "origin": ORIGIN.isoformat()}
    with _client(api_settings, db, backend=True) as client:
        first = client.post("/v1/chains", json=body)
        assert first.status_code == 201, first.text
        db["super"].execute("UPDATE core.model_images SET retired_at = now()")
        again = client.post("/v1/chains", json=body)
    assert again.status_code == 200, again.text
    assert again.json()["chain_id"] == first.json()["chain_id"]
