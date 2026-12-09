"""Worker loop lineage: START on claim, a terminal event at the end, one run id per attempt."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from api_job_support import lineage_events, register_model, worker_ctx
from test_worker_handlers import (
    DATASET,
    ORIGIN,
    Db,
    Env,
    _make_env,
    _stale_env,
)
from testcontainers.community.postgres import PostgresContainer

from peyto.lineage.emitters import EVENTS_FILE, FileEmitter
from peyto.lineage.port import NoopEmitter
from peyto.registry.mlflow import MlflowRegistry
from peyto.worker.context import WorkerContext
from peyto.worker.loop import run_once

pytestmark = pytest.mark.integration


@pytest.fixture
def env(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
) -> Env:
    return _make_env(db, postgres_container, tmp_path, insert_job)


def _run(env: Env, queue: str, user: str, lineage_dir: Path) -> None:
    ctx = dataclasses.replace(env.ctx(user), lineage=FileEmitter(lineage_dir, "test-ns"))
    assert run_once(ctx, queue)


def _by_job(events: list[dict[str, Any]], job: str) -> dict[str, dict[str, Any]]:
    return {e["eventType"]: e for e in events if e["job"]["name"] == job}


def _run_id(env: Env, job_id: UUID) -> str:
    return str(env.scalar("SELECT id FROM core.runs WHERE job_id = %s", job_id))


def test_backtest_train_predict_each_emit_start_and_complete_under_their_run_id(
    env: Env, lineage_dir: Path
) -> None:
    backtest = env.job(kind="backtest", queue="experiment")
    _run(env, "experiment", "exp_role", lineage_dir)
    train = env.job(kind="train", queue="experiment", depends_on=[backtest])
    _run(env, "experiment", "exp_role", lineage_dir)
    predict = env.job(kind="predict", queue="inference", model_version=1)
    _run(env, "inference", "inf_role", lineage_dir)
    assert env.row(predict)["state"] == "SUCCEEDED"

    events = lineage_events(lineage_dir)
    for job_id, kind in ((backtest, "backtest"), (train, "train"), (predict, "predict")):
        pair = _by_job(events, f"{env.spec}.{kind}")
        assert set(pair) == {"START", "COMPLETE"}, kind
        assert {e["run"]["runId"] for e in pair.values()} == {_run_id(env, job_id)}
        assert pair["START"]["job"]["namespace"] == "test-ns"
        assert pair["START"]["run"]["facets"]["nominalTime"]["nominalStartTime"] == (
            ORIGIN.isoformat()
        )
    assert len({e["run"]["runId"] for e in events}) == 3  # one run id per attempt


def test_train_reads_the_backtests_dataset_and_outputs_the_model_version(
    env: Env, lineage_dir: Path
) -> None:
    backtest = env.job(kind="backtest", queue="experiment")
    _run(env, "experiment", "exp_role", lineage_dir)
    env.job(kind="train", queue="experiment", depends_on=[backtest])
    _run(env, "experiment", "exp_role", lineage_dir)

    events = lineage_events(lineage_dir)
    train = _by_job(events, f"{env.spec}.train")
    # no parent facet: Marquez would rename the train job after its parent
    assert all("parent" not in e["run"]["facets"] for e in events)
    inputs = [(i["namespace"], i["name"]) for i in train["COMPLETE"]["inputs"]]
    assert ("postgres://postgres:5432", "forecast_app.forecast.backtests") in inputs
    outputs = [(o["namespace"], o["name"]) for o in train["COMPLETE"]["outputs"]]
    assert ("mlflow://mlflow:5000", f"models/{env.spec}/versions/1") in outputs
    assert train["COMPLETE"]["run"]["facets"]["forecastManifest"]["modelVersion"] == 1
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", backtest)
    assert manifest is not None
    train_manifest = env.scalar(
        "SELECT manifest -> 'train' ->> 'backtest_job_id' FROM core.runs r JOIN core.jobs j"
        " ON j.id = r.job_id WHERE j.kind = 'train'"
    )
    assert train_manifest == str(backtest)


def test_predict_names_the_forecasts_dataset_the_model_and_the_feature_views(
    env: Env, lineage_dir: Path
) -> None:
    backtest = env.job(kind="backtest", queue="experiment")
    _run(env, "experiment", "exp_role", lineage_dir)
    env.job(kind="train", queue="experiment", depends_on=[backtest])
    _run(env, "experiment", "exp_role", lineage_dir)
    env.job(kind="predict", queue="inference", model_version=1)
    _run(env, "inference", "inf_role", lineage_dir)

    done = _by_job(lineage_events(lineage_dir), f"{env.spec}.predict")["COMPLETE"]
    assert [(o["namespace"], o["name"]) for o in done["outputs"]] == [
        ("postgres://postgres:5432", "forecast_app.forecast.forecasts")
    ]
    inputs = {(i["namespace"], i["name"]) for i in done["inputs"]}
    assert ("feast://forecasting", DATASET) in inputs
    assert ("mlflow://mlflow:5000", f"models/{env.spec}/versions/1") in inputs
    facets = done["run"]["facets"]
    assert facets["modelSelection"]["selection"] == "champion"
    manifest = facets["forecastManifest"]
    assert (manifest["specName"], manifest["specVersion"], manifest["attempt"]) == (env.spec, 1, 1)
    assert manifest["imageTag"] == "img:test"
    assert manifest["plugin"] == "seasonal_naive"
    assert manifest["seed"] == 42


def test_complete_comes_after_the_publish(env: Env, lineage_dir: Path) -> None:
    backtest = env.job(kind="backtest", queue="experiment")
    _run(env, "experiment", "exp_role", lineage_dir)
    env.job(kind="train", queue="experiment", depends_on=[backtest])
    _run(env, "experiment", "exp_role", lineage_dir)
    predict = env.job(kind="predict", queue="inference", model_version=1)

    seen: list[int] = []

    class Spy(FileEmitter):
        def emit(self, event: Any) -> None:
            if event.event_type.value == "COMPLETE" and event.job_name.endswith(".predict"):
                seen.append(
                    env.scalar("SELECT count(*) FROM forecast.published WHERE job_id = %s", predict)
                )
            super().emit(event)

    ctx = dataclasses.replace(env.ctx("inf_role"), lineage=Spy(lineage_dir, "ns"))
    assert run_once(ctx, "inference")
    assert seen == [1]


def test_a_failing_job_emits_fail_with_the_error(env: Env, lineage_dir: Path) -> None:
    job = env.job(kind="predict", queue="inference")  # no pin and no champion to resolve
    _run(env, "inference", "inf_role", lineage_dir)

    events = _by_job(lineage_events(lineage_dir), f"{env.spec}.predict")
    assert set(events) == {"START", "FAIL"}
    assert events["FAIL"]["run"]["runId"] == _run_id(env, job)
    message = events["FAIL"]["run"]["facets"]["errorMessage"]["message"]
    assert message == f"no model version pinned and {env.spec} has no champion"


def test_a_deferred_attempt_is_aborted_and_the_retry_has_its_own_run_id(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
    lineage_dir: Path,
) -> None:
    env = _stale_env(db, postgres_container, tmp_path, insert_job)
    job = env.job(kind="predict", queue="inference", model_version=1)
    _run(env, "inference", "inf_role", lineage_dir)
    assert env.row(job)["state"] == "PENDING"

    events = lineage_events(lineage_dir)
    assert [e["eventType"] for e in events] == ["START", "ABORT"]
    assert events[1]["run"]["runId"] == events[0]["run"]["runId"] == _run_id(env, job)


def test_an_unfinished_handler_error_is_a_fail_event(
    env: Env, lineage_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.worker import handlers

    def boom(*_: Any) -> None:
        raise ValueError("bad input")

    monkeypatch.setitem(handlers.HANDLERS, "evaluate", boom)
    env.job(kind="evaluate", queue="monitoring")
    _run(env, "monitoring", "monitor_role", lineage_dir)

    events = _by_job(lineage_events(lineage_dir), f"{env.spec}.evaluate")
    assert set(events) == {"START", "FAIL"}
    assert "ValueError: bad input" in events["FAIL"]["run"]["facets"]["errorMessage"]["message"]


def test_materialize_without_a_spec_emits_under_the_platform_name(
    env: Env, lineage_dir: Path
) -> None:
    env.job(kind="materialize", queue="experiment", spec_name=None, spec_version=None, origin=None)
    _run(env, "experiment", "exp_role", lineage_dir)
    events = _by_job(lineage_events(lineage_dir), "platform.materialize")
    assert set(events) == {"START", "COMPLETE"}


def test_an_emitter_that_always_fails_never_fails_the_job_and_is_counted_in_the_manifest(
    env: Env, tmp_path: Path
) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    emitter = FileEmitter(tmp_path / "ok", "ns")
    emitter._path = blocked / EVENTS_FILE  # every append fails
    ctx = dataclasses.replace(env.ctx("exp_role"), lineage=emitter)
    kwargs: dict[str, Any] = {"spec_name": None, "spec_version": None, "origin": None}
    first = env.job(kind="materialize", queue="experiment", **kwargs)
    assert run_once(ctx, "experiment")
    second = env.job(kind="materialize", queue="experiment", **kwargs)
    assert run_once(ctx, "experiment")

    assert env.row(first)["state"] == "SUCCEEDED"
    assert env.row(second)["state"] == "SUCCEEDED"
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", second)
    assert manifest["lineage_emit_failed"] == 1  # this attempt's START only, not the history
    assert emitter.failures == 4


def test_no_emitter_configured_means_no_events_and_no_change(env: Env) -> None:
    ctx = env.ctx("exp_role")
    assert isinstance(ctx.lineage, NoopEmitter)
    job = env.job(kind="materialize", queue="experiment", spec_name=None, origin=None)
    assert run_once(ctx, "experiment")
    assert env.row(job)["state"] == "SUCCEEDED"


def test_mlflow_platform_run_id_tag_equals_core_runs_id_and_the_openlineage_run_id(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
    lineage_dir: Path,
) -> None:
    """LIN-2: core.runs.id = OpenLineage runId = MLflow run tag, end to end."""
    env = _make_env(db, postgres_container, tmp_path, insert_job)
    registry = MlflowRegistry(
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        artifact_root=(tmp_path / "artifacts").as_uri(),
    )
    ctx: WorkerContext = worker_ctx(
        postgres_container, "exp_role", tmp_path, features=env.features, registry=registry
    )
    ctx = dataclasses.replace(ctx, lineage=FileEmitter(lineage_dir, "ns"))
    backtest = env.job(kind="backtest", queue="experiment")
    assert run_once(ctx, "experiment")
    train = env.job(kind="train", queue="experiment", depends_on=[backtest])
    assert run_once(ctx, "experiment")
    assert env.row(train)["state"] == "SUCCEEDED", env.row(train)["error"]

    core_run_id = _run_id(env, train)
    version = registry.get_version(env.spec, 1)
    assert version.tags["platform_run_id"] == core_run_id
    client = registry._client  # type: ignore[attr-defined]
    mlflow_run = client.get_run(client.get_model_version(env.spec, "1").run_id)
    assert mlflow_run.data.tags["platform_run_id"] == core_run_id
    start = _by_job(lineage_events(lineage_dir), f"{env.spec}.train")["START"]
    assert start["run"]["runId"] == core_run_id


def test_unpinned_official_predict_reports_the_champion_it_resolved(
    env: Env, lineage_dir: Path, tmp_path: Path
) -> None:
    version = register_model(env.db, str(env.registry_root), env.spec, tmp_path)
    env.job(kind="predict", queue="inference")  # no pin: the worker resolves @champion (I-25)
    _run(env, "inference", "inf_role", lineage_dir)

    done = _by_job(lineage_events(lineage_dir), f"{env.spec}.predict")["COMPLETE"]
    inputs = {(i["namespace"], i["name"]) for i in done["inputs"]}
    assert ("mlflow://mlflow:5000", f"models/{env.spec}/versions/{version}") in inputs
    facets = done["run"]["facets"]
    assert facets["forecastManifest"]["modelVersion"] == version
    assert facets["modelSelection"]["selection"] == "champion"
