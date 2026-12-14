"""POST /v1/runs, reruns and manifests: model resolution, 409s, idempotency, roles."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from api_job_support import new_spec, register_model
from psycopg.types.json import Jsonb

from peyto.api.settings import ApiSettings
from peyto.jobqueue import QueueClient

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
ORIGIN = "2026-12-07T12:00:00Z"
NO_SUCH_MODEL = "00000000-0000-0000-0000-000000000000"


@pytest.fixture
def spec(db: Db) -> str:
    return new_spec(db)


def _root(settings: ApiSettings) -> str:
    assert settings.registry_root
    return settings.registry_root


def _job(db: Db, job_id: str) -> dict[str, Any]:
    cur = db["super"].execute(
        "SELECT purpose, model_version, queue, kind, spec_version, origin, submitted_by,"
        " idempotency_key FROM core.jobs WHERE id = %s",
        (job_id,),
    )
    row = cur.fetchone()
    assert row is not None
    return dict(zip([c.name for c in cur.description or []], row, strict=True))


def test_official_predict_resolves_the_champion(
    api_client: ApiClientFactory, api_settings: ApiSettings, db: Db, spec: str, tmp_path: Path
) -> None:
    register_model(db, _root(api_settings), spec, tmp_path)
    r = api_client(roles=("service",)).post(
        "/v1/runs", json={"spec": spec, "kind": "predict", "origin": ORIGIN}
    )
    assert r.status_code == 202, r.text
    job = _job(db, r.json()["job_id"])
    assert (job["purpose"], job["model_version"], job["queue"], job["kind"]) == (
        "official",
        1,
        "inference",
        "predict",
    )
    assert job["spec_version"] == 1 and job["submitted_by"] == "tester"
    assert job["idempotency_key"].startswith(f"official:{spec}:predict:")
    again = api_client(roles=("admin",)).post(
        "/v1/runs", json={"spec": spec, "kind": "predict", "origin": ORIGIN}
    )
    assert again.status_code == 202 and again.json() == r.json()


def test_explicit_model_version_is_an_adhoc_run(
    api_client: ApiClientFactory, api_settings: ApiSettings, db: Db, spec: str, tmp_path: Path
) -> None:
    register_model(db, _root(api_settings), spec, tmp_path)  # v1, champion
    register_model(db, _root(api_settings), spec, tmp_path, promote=False)  # v2, challenger
    modeler = api_client(roles=("modeler",))
    body = {"spec": spec, "kind": "predict", "origin": ORIGIN, "model_version": 2}
    r = modeler.post("/v1/runs", json=body)
    assert r.status_code == 202, r.text
    job = _job(db, r.json()["job_id"])
    assert (job["purpose"], job["model_version"]) == ("adhoc", 2)
    assert job["idempotency_key"].endswith(":v2")
    assert modeler.post("/v1/runs", json=body).json() == r.json()
    # a different version is a different job
    other = modeler.post("/v1/runs", json={**body, "model_version": 1})
    assert other.json()["job_id"] != r.json()["job_id"]


def test_unknown_model_version_is_404(
    api_client: ApiClientFactory, api_settings: ApiSettings, db: Db, spec: str, tmp_path: Path
) -> None:
    register_model(db, _root(api_settings), spec, tmp_path)
    r = api_client(roles=("modeler",)).post(
        "/v1/runs", json={"spec": spec, "kind": "predict", "origin": ORIGIN, "model_version": 9}
    )
    assert r.status_code == 404


def test_no_champion_is_409(api_client: ApiClientFactory, spec: str) -> None:
    r = api_client(roles=("service",)).post(
        "/v1/runs", json={"spec": spec, "kind": "predict", "origin": ORIGIN}
    )
    assert r.status_code == 409
    assert "champion" in r.json()["detail"]


def test_runnable_problems_are_409_with_reasons(
    api_client: ApiClientFactory, api_settings: ApiSettings, db: Db, spec: str, tmp_path: Path
) -> None:
    register_model(db, _root(api_settings), spec, tmp_path, plugin_version="9.9.9")
    r = api_client(roles=("service",)).post(
        "/v1/runs", json={"spec": spec, "kind": "predict", "origin": ORIGIN}
    )
    assert r.status_code == 409
    body = r.json()
    assert body["detail"] == "model version is not runnable"
    assert len(body["reasons"]) == 1 and "not installed" in body["reasons"][0]
    assert db["super"].execute("SELECT count(*) FROM core.jobs").fetchone() == (0,)


def test_train_and_backtest_are_adhoc_and_idempotent_by_key(
    api_client: ApiClientFactory, db: Db, spec: str
) -> None:
    modeler = api_client(roles=("modeler",))
    body = {"spec": spec, "kind": "train", "origin": ORIGIN, "idempotency_key": "k1"}
    first = modeler.post("/v1/runs", json=body)
    assert first.status_code == 202
    assert modeler.post("/v1/runs", json=body).json() == first.json()
    other = modeler.post("/v1/runs", json={**body, "idempotency_key": "k2"})
    assert other.json()["job_id"] != first.json()["job_id"]
    job = _job(db, first.json()["job_id"])
    assert (job["purpose"], job["queue"], job["model_version"]) == ("adhoc", "experiment", None)
    bt = modeler.post("/v1/runs", json={"spec": spec, "kind": "backtest", "origin": ORIGIN})
    assert _job(db, bt.json()["job_id"])["queue"] == "experiment"


def test_dry_run_is_keyed_by_request(
    api_client: ApiClientFactory, api_settings: ApiSettings, db: Db, spec: str, tmp_path: Path
) -> None:
    register_model(db, _root(api_settings), spec, tmp_path)
    modeler = api_client(roles=("modeler",))
    body = {
        "spec": spec,
        "kind": "predict",
        "origin": ORIGIN,
        "purpose": "dry_run",
        "idempotency_key": "d1",
    }
    r = modeler.post("/v1/runs", json=body)
    assert r.status_code == 202
    assert _job(db, r.json()["job_id"])["idempotency_key"] == f"dry_run:{spec}:d1"
    assert modeler.post("/v1/runs", json=body).json() == r.json()


def test_origin_defaults_to_the_last_complete_period(
    api_client: ApiClientFactory, db: Db, spec: str
) -> None:
    r = api_client(roles=("modeler",)).post("/v1/runs", json={"spec": spec, "kind": "train"})
    origin = _job(db, r.json()["job_id"])["origin"]
    assert origin.minute % 10 == 0 and origin < datetime.now(UTC)


def test_bad_origin_and_unknown_spec(api_client: ApiClientFactory, spec: str) -> None:
    modeler = api_client(roles=("modeler",))
    bad = modeler.post(
        "/v1/runs", json={"spec": spec, "kind": "train", "origin": "2026-12-07T12:03:00Z"}
    )
    assert bad.status_code == 422
    assert modeler.post("/v1/runs", json={"spec": "nope", "kind": "train"}).status_code == 404


@pytest.mark.parametrize(
    "extra",
    [
        {"kind": "train", "purpose": "official"},
        {"kind": "predict", "purpose": "official", "model_version": 1},
        {"kind": "predict", "purpose": "shadow"},
        {"kind": "bogus"},
    ],
)
def test_inconsistent_bodies_are_422(
    api_client: ApiClientFactory, spec: str, extra: dict[str, Any]
) -> None:
    r = api_client(roles=("admin",)).post("/v1/runs", json={"spec": spec, **extra})
    assert r.status_code == 422


def test_role_matrix(
    api_client: ApiClientFactory, api_settings: ApiSettings, db: Db, spec: str, tmp_path: Path
) -> None:
    register_model(db, _root(api_settings), spec, tmp_path)
    official = {"spec": spec, "kind": "predict", "origin": ORIGIN}
    adhoc = {"spec": spec, "kind": "train", "origin": ORIGIN}
    viewer = api_client(roles=("viewer",))
    assert viewer.post("/v1/runs", json=official).status_code == 403
    assert viewer.post("/v1/runs", json=adhoc).status_code == 403
    modeler = api_client(roles=("modeler",))
    assert modeler.post("/v1/runs", json=official).status_code == 403
    assert modeler.post("/v1/runs", json=adhoc).status_code == 202
    service = api_client(roles=("service",))
    assert service.post("/v1/runs", json=adhoc).status_code == 403
    assert service.post("/v1/runs", json=official).status_code == 202
    assert api_client(roles=None).post("/v1/runs", json=official).status_code == 401


def _seed_run(db: Db, spec: str) -> tuple[str, str, datetime]:
    as_of = datetime(2026, 12, 7, 13, 1, 2, tzinfo=UTC)
    job = (
        db["super"]
        .execute(
            "INSERT INTO core.jobs (queue, kind, spec_name, spec_version, origin, state, attempts,"
            " purpose, model_version, image_tag, idempotency_key, payload)"
            " VALUES ('inference', 'predict', %s, 1, %s, 'SUCCEEDED', 1, 'official', 3, 'img:1',"
            " 'seed-job', '{\"x\": 1}') RETURNING id",
            (spec, ORIGIN),
        )
        .fetchone()
    )
    assert job is not None
    run = (
        db["super"]
        .execute(
            "INSERT INTO core.runs (job_id, attempt, worker_id, as_of, outcome, manifest)"
            " VALUES (%s, 1, 'w1', %s, 'SUCCEEDED', '{\"rows\": 12}') RETURNING id",
            (job[0], as_of),
        )
        .fetchone()
    )
    assert run is not None
    return str(job[0]), str(run[0]), as_of


def test_rerun_pins_the_recorded_as_of_and_model(
    api_client: ApiClientFactory, db: Db, spec: str
) -> None:
    job_id, run_id, as_of = _seed_run(db, spec)
    modeler = api_client(roles=("modeler",))
    r = modeler.post(f"/v1/runs/{run_id}:rerun")
    assert r.status_code == 202, r.text
    new_id = r.json()["job_id"]
    assert new_id != job_id
    row = (
        db["super"]
        .execute(
            "SELECT purpose, pin_as_of, as_of, model_version, spec_version, origin, image_tag,"
            " state, payload FROM core.jobs WHERE id = %s",
            (new_id,),
        )
        .fetchone()
    )
    assert row == (
        "rerun",
        True,
        as_of,
        3,
        1,
        datetime(2026, 12, 7, 12, tzinfo=UTC),
        "img:1",
        "PENDING",
        {"x": 1},
    )
    # every rerun request is its own job unless it repeats its idempotency key
    assert modeler.post(f"/v1/runs/{run_id}:rerun").json()["job_id"] != new_id
    keyed = {"idempotency_key": "again"}
    first = modeler.post(f"/v1/runs/{run_id}:rerun", json=keyed).json()
    assert modeler.post(f"/v1/runs/{run_id}:rerun", json=keyed).json() == first


def test_rerun_unknown_run_404_and_roles(api_client: ApiClientFactory, db: Db, spec: str) -> None:
    _, run_id, _ = _seed_run(db, spec)
    assert api_client(roles=("modeler",)).post(f"/v1/runs/{NO_SUCH_MODEL}:rerun").status_code == 404
    assert api_client(roles=("viewer",)).post(f"/v1/runs/{run_id}:rerun").status_code == 403
    assert api_client(roles=("service",)).post(f"/v1/runs/{run_id}:rerun").status_code == 403


def test_manifest_read(api_client: ApiClientFactory, db: Db, spec: str) -> None:
    job_id, run_id, as_of = _seed_run(db, spec)
    viewer = api_client()
    body = viewer.get(f"/v1/runs/{run_id}/manifest").json()
    assert UUID(body["run_id"]) == UUID(run_id) and body["job_id"] == job_id
    assert body["manifest"] == {"rows": 12} and body["attempt"] == 1
    assert datetime.fromisoformat(body["as_of"]) == as_of
    assert viewer.get(f"/v1/runs/{NO_SUCH_MODEL}/manifest").status_code == 404
    assert api_client(roles=None).get(f"/v1/runs/{run_id}/manifest").status_code == 401


def test_run_metrics_read(api_client: ApiClientFactory, db: Db, spec: str) -> None:
    job_id, run_id, _ = _seed_run(db, spec)
    db["super"].execute(
        "INSERT INTO forecast.backtests (job_id, attempt, spec, spec_version, config_hash, plugin,"
        " plugin_version, origins, metrics, champion_version, champion_metrics)"
        " VALUES (%s, 1, %s, 1, 'h', 'seasonal_naive', '1', %s, %s, 2, %s)",
        (
            job_id,
            spec,
            [datetime(2026, 12, 7, 12, tzinfo=UTC)],
            Jsonb({"wape": 0.25, "skill": 0.1}),
            Jsonb({"wape": 0.3}),
        ),
    )
    viewer = api_client()
    body = viewer.get(f"/v1/runs/{run_id}/metrics").json()
    assert UUID(body["run_id"]) == UUID(run_id) and body["job_id"] == job_id
    assert body["metrics"] == {"wape": 0.25, "skill": 0.1}
    assert body["champion_version"] == 2 and body["champion_metrics"] == {"wape": 0.3}
    assert len(body["origins"]) == 1 and body["spec"] == spec


def test_run_metrics_404_for_unknown_run_and_run_without_backtest(
    api_client: ApiClientFactory, db: Db, spec: str
) -> None:
    _, run_id, _ = _seed_run(db, spec)
    viewer = api_client()
    assert viewer.get(f"/v1/runs/{NO_SUCH_MODEL}/metrics").status_code == 404
    assert viewer.get(f"/v1/runs/{run_id}/metrics").status_code == 404
    assert api_client(roles=None).get(f"/v1/runs/{run_id}/metrics").status_code == 401


def _official_predict(
    api_client: ApiClientFactory, api_settings: ApiSettings, db: Db, spec: str, tmp_path: Path
) -> tuple[Any, dict[str, Any], str]:
    register_model(db, _root(api_settings), spec, tmp_path)
    client = api_client(roles=("service",))
    body = {"spec": spec, "kind": "predict", "origin": ORIGIN}
    first = client.post("/v1/runs", json=body)
    assert first.status_code == 202, first.text
    assert first.json()["reset"] is False
    return client, body, first.json()["job_id"]


def _state(db: Db, job_id: str) -> tuple[str, int, int, int]:
    row = (
        db["super"]
        .execute(
            "SELECT state, attempts, attempt_base, deferrals FROM core.jobs WHERE id = %s",
            (job_id,),
        )
        .fetchone()
    )
    assert row is not None
    return row


@pytest.mark.parametrize("terminal", ["FAILED", "CANCELLED"])
def test_official_predict_in_a_dead_state_is_reset_and_claimable(
    api_client: ApiClientFactory,
    api_settings: ApiSettings,
    db: Db,
    spec: str,
    tmp_path: Path,
    terminal: str,
) -> None:
    client, body, job_id = _official_predict(api_client, api_settings, db, spec, tmp_path)
    lease = QueueClient(db["inf"]).claim("inference", "w1")
    assert lease is not None and str(lease.job.id) == job_id
    db["super"].execute(
        "UPDATE core.jobs SET state = %s, error = 'boom', deferrals = 2, finished_at = now()"
        " WHERE id = %s",
        (terminal, job_id),
    )
    db["super"].commit()
    r = client.post("/v1/runs", json=body)
    assert r.status_code == 202, r.text
    assert r.json() == {"job_id": job_id, "reset": True}
    assert _state(db, job_id) == ("PENDING", 1, 1, 0)
    again = QueueClient(db["inf"]).claim("inference", "w2")
    assert again is not None and str(again.job.id) == job_id and again.attempt == 2


@pytest.mark.parametrize("state", ["PENDING", "RUNNING", "SUCCEEDED"])
def test_official_predict_in_a_live_state_is_left_alone(
    api_client: ApiClientFactory,
    api_settings: ApiSettings,
    db: Db,
    spec: str,
    tmp_path: Path,
    state: str,
) -> None:
    client, body, job_id = _official_predict(api_client, api_settings, db, spec, tmp_path)
    if state != "PENDING":
        assert QueueClient(db["inf"]).claim("inference", "w1") is not None
    if state == "SUCCEEDED":
        db["super"].execute(
            "UPDATE core.jobs SET state = 'SUCCEEDED', finished_at = now() WHERE id = %s",
            (job_id,),
        )
        db["super"].commit()
    before = _state(db, job_id)
    r = client.post("/v1/runs", json=body)
    assert r.status_code == 202 and r.json() == {"job_id": job_id, "reset": False}
    assert _state(db, job_id) == before and before[0] == state


def test_failed_adhoc_run_is_not_reset(
    api_client: ApiClientFactory, api_settings: ApiSettings, db: Db, spec: str, tmp_path: Path
) -> None:
    register_model(db, _root(api_settings), spec, tmp_path)
    modeler = api_client(roles=("modeler",))
    body = {"spec": spec, "kind": "predict", "origin": ORIGIN, "model_version": 1}
    job_id = modeler.post("/v1/runs", json=body).json()["job_id"]
    db["super"].execute(
        "UPDATE core.jobs SET state = 'FAILED', finished_at = now() WHERE id = %s", (job_id,)
    )
    db["super"].commit()
    r = modeler.post("/v1/runs", json=body)
    assert r.json() == {"job_id": job_id, "reset": False}
    assert _state(db, job_id)[0] == "FAILED"


def test_resetting_a_failed_official_run_needs_the_official_role(
    api_client: ApiClientFactory, api_settings: ApiSettings, db: Db, spec: str, tmp_path: Path
) -> None:
    _, body, job_id = _official_predict(api_client, api_settings, db, spec, tmp_path)
    db["super"].execute(
        "UPDATE core.jobs SET state = 'FAILED', finished_at = now() WHERE id = %s", (job_id,)
    )
    db["super"].commit()
    assert api_client(roles=("modeler",)).post("/v1/runs", json=body).status_code == 403
    assert _state(db, job_id)[0] == "FAILED"


def _modeler_client(api_settings: ApiSettings, db: Db, *, backend: bool) -> Any:
    from api_fixtures import make_key
    from fastapi.testclient import TestClient

    from peyto.api.app import create_app
    from peyto.registry import FilesystemRegistry

    settings = api_settings.model_copy(update={"container_backend": backend})
    app = create_app(settings, registry=FilesystemRegistry(_root(settings)))
    key = make_key(db["api"], "mod", ["modeler"])
    return TestClient(app, headers={"X-API-Key": key})


def test_a_train_run_pins_the_fit_image_and_a_rerun_keeps_it(
    api_settings: ApiSettings, db: Db, connect_as: Any
) -> None:
    from api_job_support import IMAGE_REF, image_only_spec, insert_model_image

    db["super"].execute("DELETE FROM core.model_images")
    insert_model_image(db["super"])
    try:
        name = image_only_spec(db, lambda: connect_as("api_role"))
        with _modeler_client(api_settings, db, backend=True) as client:
            r = client.post("/v1/runs", json={"spec": name, "kind": "train", "origin": ORIGIN})
            assert r.status_code == 202, r.text
            row = (
                db["super"]
                .execute("SELECT payload FROM core.jobs WHERE id = %s", (r.json()["job_id"],))
                .fetchone()
            )
            assert row is not None and row[0] == {"fit_image": IMAGE_REF}
            refused = _modeler_client(api_settings, db, backend=False)
            with refused as c2:
                no = c2.post("/v1/runs", json={"spec": name, "kind": "backtest", "origin": ORIGIN})
            assert no.status_code == 422
            assert "no container executor" in no.json()["detail"]
    finally:
        db["super"].execute("DELETE FROM core.model_images")


def test_replaying_a_train_run_after_its_image_was_retired_returns_the_same_job(
    api_settings: ApiSettings, db: Db, connect_as: Any
) -> None:
    from api_job_support import image_only_spec, insert_model_image

    db["super"].execute("DELETE FROM core.model_images")
    insert_model_image(db["super"])
    try:
        name = image_only_spec(db, lambda: connect_as("api_role"))
        body = {"spec": name, "kind": "train", "origin": ORIGIN, "idempotency_key": "replay"}
        with _modeler_client(api_settings, db, backend=True) as client:
            first = client.post("/v1/runs", json=body)
            assert first.status_code == 202, first.text
            db["super"].execute("UPDATE core.model_images SET retired_at = now()")
            again = client.post("/v1/runs", json=body)
        assert again.status_code == 202, again.text
        assert again.json()["job_id"] == first.json()["job_id"]
    finally:
        db["super"].execute("DELETE FROM core.model_images")


def test_an_inprocess_train_run_has_no_fit_image(
    api_client: ApiClientFactory, spec: str, db: Db
) -> None:
    r = api_client(roles=("modeler",)).post(
        "/v1/runs", json={"spec": spec, "kind": "train", "origin": ORIGIN}
    )
    row = (
        db["super"]
        .execute("SELECT payload FROM core.jobs WHERE id = %s", (r.json()["job_id"],))
        .fetchone()
    )
    assert row is not None and "fit_image" not in row[0]


def test_an_official_predict_of_a_champion_in_a_retired_image_is_still_accepted(
    api_settings: ApiSettings, db: Db, spec: str, tmp_path: Path
) -> None:
    from api_fixtures import make_key
    from api_job_support import IMAGE_REF, insert_model_image
    from fastapi.testclient import TestClient

    from peyto.api.app import create_app
    from peyto.registry import FilesystemRegistry

    db["super"].execute("DELETE FROM core.model_images")
    insert_model_image(db["super"], plugin="seasonal_naive", version="0.1.0")
    try:
        version = register_model(db, _root(api_settings), spec, tmp_path)
        FilesystemRegistry(_root(api_settings)).set_tag(spec, version, "model_image", IMAGE_REF)
        db["super"].execute("UPDATE core.model_images SET retired_at = now()")
        settings = api_settings.model_copy(update={"container_backend": True})
        key = make_key(db["api"], "svc", ["service"])
        app = create_app(settings, registry=FilesystemRegistry(_root(settings)))
        with TestClient(app, headers={"X-API-Key": key}) as client:
            r = client.post("/v1/runs", json={"spec": spec, "kind": "predict", "origin": ORIGIN})
        assert r.status_code == 202, r.text
    finally:
        db["super"].execute("DELETE FROM core.model_images")
