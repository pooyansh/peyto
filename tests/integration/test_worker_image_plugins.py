"""Handlers on a plugin that is not installed here: it lives in a model image.

The image is simulated: the catalog row describes ``ar_recursive`` and the worker is made to
think the plugin is missing, while the fake image executor's child process still has it. Nothing
in the handlers may then need the plugin class.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from api_job_support import (
    AT,
    IMAGE_REF,
    FakeImageExecutor,
    job_row,
    scalar,
    spec_content,
    worker_ctx,
)
from contract import make_manifest
from psycopg.types.json import Jsonb
from testcontainers.community.postgres import PostgresContainer

from peyto.features import InMemoryFeatureSource
from peyto.plugins.ar_recursive import ARRecursive, ARRecursiveParams
from peyto.plugins.catalog import PluginCatalog
from peyto.plugins.discovery import discover_plugins
from peyto.registry import FilesystemRegistry
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore
from peyto.testing.synthetic import make_inputs
from peyto.timegrid import FixedGrid, last_complete
from peyto.worker.context import WorkerContext
from peyto.worker.loop import run_once

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
DATASET = "target_daily"
GRID = FixedGrid(timedelta(minutes=10), "UTC")
DATA_LAG = timedelta(hours=1)
ORIGIN = last_complete(GRID, AT, DATA_LAG).start
LOADED = datetime(2020, 1, 1, tzinfo=UTC)
PLUGIN = "ar_recursive"


@dataclass
class ImageEnv:
    db: Db
    container: PostgresContainer
    tmp_path: Path
    spec: str
    executor: FakeImageExecutor
    insert_job: Callable[..., UUID]

    def ctx(self, user: str) -> WorkerContext:
        base = worker_ctx(
            self.container,
            user,
            self.tmp_path,
            features=self._features,
            registry=FilesystemRegistry(self.tmp_path / "reg"),
        )
        missing = {
            n: c for n, c in discover_plugins().items() if n != PLUGIN or not self.hide_plugin
        }
        catalog = PluginCatalog(base.connect, discover=lambda: missing)  # plugin "not installed"
        return dataclasses.replace(base, executor=self.executor, catalog=catalog)

    _features: InMemoryFeatureSource = dataclasses.field(default_factory=InMemoryFeatureSource)
    hide_plugin: bool = True

    def job(self, **values: Any) -> UUID:
        base = {"spec_name": self.spec, "spec_version": 1, "origin": ORIGIN}
        return self.insert_job(self.db["api"], **{**base, **values})

    def run(self, queue: str, user: str) -> bool:
        return run_once(self.ctx(user), queue)

    def row(self, job_id: UUID) -> dict[str, Any]:
        return job_row(self.db["super"], job_id)


@pytest.fixture
def env(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
    connect_as: Callable[..., psycopg.Connection[Any]],
) -> Iterator[ImageEnv]:
    db["super"].execute("DELETE FROM core.model_images")
    caps = dataclasses.asdict(ARRecursive.capabilities)
    db["super"].execute(
        "INSERT INTO core.model_images (ref, repository, lock_hash, plugin, plugin_version,"
        " capabilities, params_schema, retrain_strategies, contract, python, peyto_version,"
        " conformance, requirements, created_by) VALUES (%s, 'peyto/models', 'l', %s, %s, %s, %s,"
        " '{full,incremental}', '1.0', '3.12', '0.1', 'passed', '{}', 'tester')",
        (
            IMAGE_REF,
            PLUGIN,
            ARRecursive.version,
            Jsonb(caps),
            Jsonb(ARRecursiveParams.model_json_schema()),
        ),
    )
    name = f"i_{uuid4().hex[:10]}"
    content = spec_content(name)
    content["model"] = {
        "plugin": PLUGIN,
        "plugin_version": f">={ARRecursive.version},<1",
        "params": {"lags": 3},
        "quantiles": [0.5],
        "seed": 1,
    }
    content["horizon"] = {"steps": 3, "gap": 0}
    SpecStore().register(
        db["api"],
        ForecastSpec.model_validate(content),
        submitted_by="alice",
        plugins=discover_plugins(),
        at=AT,
        catalog=PluginCatalog(lambda: connect_as("api_role")),
    )
    features = InMemoryFeatureSource()
    history = make_inputs(GRID, n_series=2, n_periods=200, at=AT, data_lag=DATA_LAG).history
    features.add(DATASET, history, LOADED)
    image_env = ImageEnv(
        db, postgres_container, tmp_path, name, FakeImageExecutor(), insert_job, features
    )
    yield image_env
    db["super"].execute("DELETE FROM core.model_images")


def _fit_job(env: ImageEnv, kind: str, **extra: Any) -> UUID:
    payload = {"fit_image": IMAGE_REF, **extra}
    return env.job(kind=kind, queue="experiment", payload=Jsonb(payload))


def _tags(env: ImageEnv, version: int) -> dict[str, str]:
    registry = FilesystemRegistry(env.tmp_path / "reg")
    return dict(registry.get_version(env.spec, version).tags)


def _train_in_image(env: ImageEnv) -> UUID:
    backtest = _fit_job(env, "backtest")
    assert env.run("experiment", "exp_role")
    assert env.row(backtest)["state"] == "SUCCEEDED", env.row(backtest)["error"]
    train = _fit_job(env, "train")
    assert env.run("experiment", "exp_role")
    assert env.row(train)["state"] == "SUCCEEDED", env.row(train)["error"]
    return backtest


def test_train_image_only_plugin_reaches_modelops(env: ImageEnv) -> None:
    backtest = _train_in_image(env)
    tags = _tags(env, 1)
    assert tags["plugin"] == PLUGIN
    assert tags["conformance"] == "passed"  # recorded at build time, not computed from a class
    assert tags["backtest_run_id"] == str(backtest)  # same fit image, so it is evidence
    assert tags["model_image"] == IMAGE_REF
    assert tags["python"].count(".") >= 1
    assert tags["deps_hash"]  # the image's own environment, captured by the run
    assert set(env.executor.checked) == {IMAGE_REF}
    manifest = (
        env.db["super"]
        .execute("SELECT manifest FROM core.runs WHERE job_id = %s", (backtest,))
        .fetchone()
    )
    assert manifest is not None and manifest[0]["executor"]["fit_image"] == IMAGE_REF


def test_backtest_image_only_plugin_stores_info_name_version(env: ImageEnv) -> None:
    backtest = _fit_job(env, "backtest")
    assert env.run("experiment", "exp_role")
    row = (
        env.db["super"]
        .execute(
            "SELECT plugin, plugin_version FROM forecast.backtests WHERE job_id = %s", (backtest,)
        )
        .fetchone()
    )
    assert row == (PLUGIN, ARRecursive.version)


def test_a_chain_without_fit_image_cannot_run_an_uninstalled_plugin(env: ImageEnv) -> None:
    job = env.job(kind="train", queue="experiment")
    assert env.run("experiment", "exp_role")
    state = env.row(job)
    assert state["state"] != "SUCCEEDED"
    assert "not installed" in (state["error"] or "")


def test_a_fit_image_missing_from_the_catalog_fails_the_job(env: ImageEnv) -> None:
    env.db["super"].execute("DELETE FROM core.model_images")
    job = _fit_job(env, "train")
    assert env.run("experiment", "exp_role")
    assert env.row(job)["state"] == "FAILED"
    assert "not in the catalog" in env.row(job)["error"]


def test_a_retired_image_still_runs_the_job_pinned_to_it(env: ImageEnv) -> None:
    env.db["super"].execute("UPDATE core.model_images SET retired_at = now()")
    job = _fit_job(env, "backtest")
    assert env.run("experiment", "exp_role")
    assert env.row(job)["state"] == "SUCCEEDED", env.row(job)["error"]


def _register_image_version(env: ImageEnv, *, champion: bool, image: str | None = IMAGE_REF) -> int:
    """A version trained 'in the image' (an ar_recursive artifact tagged with the image)."""
    model = ARRecursive(ARRecursiveParams(lags=3))
    inputs = make_inputs(GRID, n_series=2, n_periods=200, at=AT, data_lag=DATA_LAG)
    model.fit(inputs)
    directory = env.tmp_path / f"art_{uuid4().hex[:6]}"
    artifact = model.save(str(directory))
    registry = FilesystemRegistry(env.tmp_path / "reg")
    manifest = dataclasses.replace(
        make_manifest(f"run-{uuid4().hex[:6]}"),
        spec_name=env.spec,
        plugin=PLUGIN,
        plugin_version=ARRecursive.version,
        params={"lags": 3},
    )
    number = registry.register(env.spec, str(directory), artifact, manifest, {})
    if image is not None:
        registry.set_tag(env.spec, number, "model_image", image)
    if champion:
        registry.set_alias(env.spec, "champion", number)
    return number


def test_champion_from_tags_and_fetch_artifact_without_plugin(
    env: ImageEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = _register_image_version(env, champion=True)

    def no_load(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("the plugin must not be loaded here")

    monkeypatch.setattr(FilesystemRegistry, "load", no_load)
    backtest = _fit_job(env, "backtest")
    assert env.run("experiment", "exp_role")
    assert env.row(backtest)["state"] == "SUCCEEDED", env.row(backtest)["error"]
    champion = scalar(
        env.db["super"],
        "SELECT champion_version FROM forecast.backtests WHERE job_id = %s",
        backtest,
    )
    assert champion == version


def test_predict_version_with_model_image_fetches_artifact(
    env: ImageEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = _register_image_version(env, champion=False)

    def no_load(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("the plugin must not be loaded here")

    monkeypatch.setattr(FilesystemRegistry, "load", no_load)
    job = env.job(kind="predict", queue="inference", model_version=version, purpose="adhoc")
    assert env.run("inference", "inf_role")
    assert env.row(job)["state"] == "SUCCEEDED", env.row(job)["error"]
    rows = scalar(
        env.db["super"], "SELECT count(*) FROM forecast.adhoc_forecasts WHERE job_id = %s", job
    )
    assert rows == 3 * 2
    assert IMAGE_REF in env.executor.checked


def test_train_incremental_flag_from_catalog(env: ImageEnv) -> None:
    """The row says ``incremental`` is supported, so the strategy is attempted (the stand-in
    plugin cannot do it, so it falls back, but not with 'plugin does not support incremental')."""
    _register_image_version(env, champion=True)
    job = _fit_job(env, "train", strategy="incremental")
    assert env.run("experiment", "exp_role")
    state = env.row(job)
    assert state["state"] == "SUCCEEDED", state["error"]
    tags = _tags(env, 2)
    assert tags["retrain_strategy"] == "full"
    assert tags["fallback_reason"].startswith("incremental_failed")


OTHER_IMAGE = f"registry.example.com/peyto/models@sha256:{'7' * 64}"


def test_incremental_is_not_continued_from_a_parent_in_another_image(env: ImageEnv) -> None:
    _register_image_version(env, champion=True, image=OTHER_IMAGE)
    job = _fit_job(env, "train", strategy="incremental")
    assert env.run("experiment", "exp_role")
    assert env.row(job)["state"] == "SUCCEEDED", env.row(job)["error"]
    tags = _tags(env, 2)
    assert tags["retrain_strategy"] == "full"
    assert tags["fallback_reason"] == "parent_placement_differs"
    assert tags["model_image"] == IMAGE_REF  # the environment that actually ran
    assert "parent_version" not in tags


def test_incremental_is_not_continued_from_an_inprocess_parent_when_the_fit_is_pinned(
    env: ImageEnv,
) -> None:
    env.hide_plugin = False  # the plugin is installed here, so the parent runs in-process
    _register_image_version(env, champion=True, image=None)
    job = _fit_job(env, "train", strategy="incremental")
    assert env.run("experiment", "exp_role")
    assert env.row(job)["state"] == "SUCCEEDED", env.row(job)["error"]
    tags = _tags(env, 2)
    assert tags["fallback_reason"] == "parent_placement_differs"
    assert tags["model_image"] == IMAGE_REF


def test_a_champion_in_an_image_this_worker_cannot_run_is_skipped_not_fatal(
    env: ImageEnv,
) -> None:
    from peyto.executor.subprocess import SubprocessExecutor

    env.hide_plugin = False  # the candidate runs in-process
    env.executor = SubprocessExecutor()  # refuses images
    _register_image_version(env, champion=True)
    backtest = env.job(kind="backtest", queue="experiment")
    assert env.run("experiment", "exp_role")
    assert env.row(backtest)["state"] == "SUCCEEDED", env.row(backtest)["error"]
    row = (
        env.db["super"]
        .execute("SELECT champion_version FROM forecast.backtests WHERE job_id = %s", (backtest,))
        .fetchone()
    )
    assert row == (None,)
    manifest = (
        env.db["super"]
        .execute("SELECT manifest FROM core.runs WHERE job_id = %s", (backtest,))
        .fetchone()
    )
    assert manifest is not None and "no container executor" in manifest[0]["champion_skipped"]
