"""backtest, train and predict handlers against a real queue, registry and publish path."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, Self
from uuid import UUID, uuid4

import psycopg
import pytest
from api_job_support import AT, job_row, register_model, scalar, spec_content, worker_ctx
from psycopg.rows import dict_row
from testcontainers.community.postgres import PostgresContainer

from peyto.contracts import Capabilities
from peyto.features import InMemoryFeatureSource
from peyto.jobqueue import LeaseKeeper, LeaseLost, QueueClient
from peyto.plugins.discovery import discover_plugins
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.promotion.evidence import assemble_evidence
from peyto.promotion.gate import evaluate as gate_evaluate
from peyto.registry import FilesystemRegistry, VersionNotFound
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore
from peyto.testing.synthetic import make_inputs
from peyto.timegrid import FixedGrid, last_complete
from peyto.worker.context import WorkerContext
from peyto.worker.handlers import train as train_handler
from peyto.worker.handlers.backtest import handle_backtest
from peyto.worker.handlers.train import handle_train
from peyto.worker.loop import run_once

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
DATASET = "target_daily"
GRID = FixedGrid(timedelta(minutes=10), "UTC")
DATA_LAG = timedelta(hours=1)
ORIGIN = last_complete(GRID, AT, DATA_LAG).start
LOADED = datetime(2020, 1, 1, tzinfo=UTC)  # before any real claim, so as_of always sees it
N_SERIES = 2
HORIZON = 10
N_ORIGINS = 6
N_CELLS = N_ORIGINS * N_SERIES * HORIZON


@dataclass
class Env:
    db: Db
    container: PostgresContainer
    tmp_path: Path
    spec: str
    registry_root: Path
    features: InMemoryFeatureSource
    insert_job: Callable[..., UUID]

    def ctx(self, user: str, worker_id: str = "w1") -> WorkerContext:
        return worker_ctx(
            self.container, user, self.tmp_path, features=self.features, worker_id=worker_id
        )

    def job(self, db_key: str = "api", **overrides: Any) -> UUID:
        values: dict[str, Any] = {"spec_name": self.spec, "spec_version": 1, "origin": ORIGIN}
        values.update(overrides)
        return self.insert_job(self.db[db_key], **values)

    def run(self, queue: str, user: str) -> bool:
        return run_once(self.ctx(user), queue)

    def row(self, job_id: UUID) -> dict[str, Any]:
        return job_row(self.db["super"], job_id)

    def scalar(self, query: str, *params: Any) -> Any:
        return scalar(self.db["super"], query, *params)

    def backtest(self) -> UUID:
        job_id = self.job(kind="backtest", queue="experiment")
        assert self.run("experiment", "exp_role")
        assert self.row(job_id)["state"] == "SUCCEEDED", self.row(job_id)["error"]
        return job_id

    def train(self, **payload: Any) -> UUID:
        job_id = self.job(
            kind="train", queue="experiment", payload=psycopg.types.json.Jsonb(payload)
        )
        assert self.run("experiment", "exp_role")
        return job_id


def _history(*, stale_series: str | None = None) -> Any:
    table = make_inputs(GRID, n_series=N_SERIES, n_periods=200, at=AT, data_lag=DATA_LAG).history
    if stale_series is None:
        return table
    keep = [
        not (s == stale_series and ds >= ORIGIN)
        for s, ds in zip(table["series_id"].to_pylist(), table["ds"].to_pylist(), strict=True)
    ]
    return table.filter(keep)


def _make_env(
    db: Db,
    container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
    *,
    content_edit: Callable[[dict[str, Any]], None] | None = None,
    stale_series: str | None = None,
) -> Env:
    name = f"w_{uuid4().hex[:10]}"
    content = spec_content(name)
    if content_edit is not None:
        content_edit(content)
    SpecStore().register(
        db["api"],
        ForecastSpec.model_validate(content),
        submitted_by="alice",
        plugins=discover_plugins(),
        at=AT,
    )
    features = InMemoryFeatureSource()
    features.add(DATASET, _history(stale_series=stale_series), LOADED)
    return Env(db, container, tmp_path, name, tmp_path / "reg", features, insert_job)


@pytest.fixture
def env(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
) -> Env:
    return _make_env(db, postgres_container, tmp_path, insert_job)


# -- backtest ---------------------------------------------------------------------------------


def test_backtest_writes_cells_and_summary_and_succeeds(env: Env) -> None:
    job_id = env.backtest()
    cells = env.scalar(
        "SELECT count(*) FROM forecast.backtest_cells WHERE job_id = %s AND scored = 'candidate'",
        job_id,
    )
    bench = env.scalar(
        "SELECT count(*) FROM forecast.backtest_cells WHERE job_id = %s AND scored = 'benchmark'",
        job_id,
    )
    assert (cells, bench) == (N_CELLS, N_CELLS)
    with env.db["super"].cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM forecast.backtests WHERE job_id = %s", (job_id,))
        summary = cur.fetchone()
    assert summary is not None
    assert summary["spec"] == env.spec
    assert summary["spec_version"] == 1
    assert summary["plugin"] == "seasonal_naive"
    assert len(summary["origins"]) == N_ORIGINS
    assert summary["origins"][-1] == ORIGIN - (HORIZON) * timedelta(minutes=10)
    assert {"wape", "skill_vs_snaive", "coverage80", "mae"} <= set(summary["metrics"])
    assert summary["champion_version"] is None
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", job_id)
    assert manifest["backtest"]["origins"] == N_ORIGINS


def test_backtest_reads_the_feature_source_once_per_job(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[Any] = []
    original = env.features.history

    def counting(*args: Any, **kwargs: Any) -> Any:
        reads.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(env.features, "history", counting)
    env.backtest()
    assert len(reads) == 1


def test_backtest_scores_the_current_champion(env: Env, tmp_path: Path) -> None:
    version = register_model(env.db, str(env.registry_root), env.spec, tmp_path)
    job_id = env.backtest()
    champ = env.scalar(
        "SELECT count(*) FROM forecast.backtest_cells WHERE job_id = %s AND scored = 'champion'",
        job_id,
    )
    assert champ == N_CELLS
    row = (
        env.db["super"]
        .execute(
            "SELECT champion_version, champion_metrics FROM forecast.backtests WHERE job_id = %s",
            (job_id,),
        )
        .fetchone()
    )
    assert row is not None
    assert row[0] == version
    assert "wape" in row[1]


class _Spy(SeasonalNaive):
    """Needs a fit; records every fit as (season_length, newest history ds)."""

    capabilities: ClassVar[Capabilities] = dataclasses.replace(
        SeasonalNaive.capabilities, requires_fit=True
    )
    fits: ClassVar[list[tuple[Any, datetime]]] = []
    fail_season: ClassVar[int | None] = None

    def fit(self, inputs: Any, *, seed: int | None = None) -> Self:
        if self.params.season_length == type(self).fail_season:
            raise RuntimeError("champion cannot fit")
        type(self).fits.append((self.params.season_length, max(inputs.history["ds"].to_pylist())))
        return self


@pytest.fixture
def spy_plugin(monkeypatch: pytest.MonkeyPatch) -> type[_Spy]:
    _Spy.fits = []
    _Spy.fail_season = None
    plugins = {"seasonal_naive": _Spy}
    monkeypatch.setattr("peyto.worker.specs.discover_plugins", lambda: plugins)
    monkeypatch.setattr("peyto.plugins.catalog.discover_plugins", lambda: plugins)
    monkeypatch.setattr("peyto.registry.loader.discover_plugins", lambda: plugins)
    return _Spy


def _season_3(content: dict[str, Any]) -> None:
    content["model"]["params"]["season_length"] = 3  # the champion was saved with 5


def test_backtest_refits_the_champion_at_every_origin_with_its_saved_params(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
    spy_plugin: type[_Spy],
) -> None:
    env = _make_env(db, postgres_container, tmp_path, insert_job, content_edit=_season_3)
    register_model(env.db, str(env.registry_root), env.spec, tmp_path)
    job_id = env.backtest()
    origins = env.scalar("SELECT origins FROM forecast.backtests WHERE job_id = %s", job_id)
    champion_fits = [ds for season, ds in spy_plugin.fits if season == 5]
    candidate_fits = [ds for season, ds in spy_plugin.fits if season == 3]
    assert champion_fits == origins  # one fit per origin, on data up to that origin only
    assert candidate_fits == origins


def test_backtest_skips_a_champion_whose_plugin_is_not_installed(env: Env, tmp_path: Path) -> None:
    register_model(env.db, str(env.registry_root), env.spec, tmp_path, plugin_version="9.9.9")
    job_id = env.backtest()
    row = (
        env.db["super"]
        .execute(
            "SELECT champion_version, champion_metrics FROM forecast.backtests WHERE job_id = %s",
            (job_id,),
        )
        .fetchone()
    )
    assert row == (None, None)
    assert (
        env.scalar(
            "SELECT count(*) FROM forecast.backtest_cells WHERE job_id = %s"
            " AND scored = 'champion'",
            job_id,
        )
        == 0
    )
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", job_id)
    assert "not installed" in manifest["champion_skipped"]


def test_backtest_skips_a_champion_that_fails_to_fit(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
    spy_plugin: type[_Spy],
) -> None:
    env = _make_env(db, postgres_container, tmp_path, insert_job, content_edit=_season_3)
    register_model(env.db, str(env.registry_root), env.spec, tmp_path)
    spy_plugin.fail_season = 5
    job_id = env.backtest()
    row = (
        env.db["super"]
        .execute(
            "SELECT champion_version, champion_metrics FROM forecast.backtests WHERE job_id = %s",
            (job_id,),
        )
        .fetchone()
    )
    assert row == (None, None)
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", job_id)
    assert "champion cannot fit" in manifest["champion_skipped"]
    assert (
        env.scalar(
            "SELECT count(*) FROM forecast.backtest_cells"
            " WHERE job_id = %s AND scored = 'candidate'",
            job_id,
        )
        == N_CELLS
    )


def test_backtest_without_history_fails_with_message(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
) -> None:
    env = _make_env(db, postgres_container, tmp_path, insert_job)
    env.features = InMemoryFeatureSource()
    job_id = env.job(kind="backtest", queue="experiment")
    env.run("experiment", "exp_role")
    row = env.row(job_id)
    assert row["state"] == "FAILED"
    assert "no observations" in row["error"]


# -- train ------------------------------------------------------------------------------------


def _tags(env: Env, version: int) -> dict[str, str]:
    return dict(FilesystemRegistry(env.registry_root).get_version(env.spec, version).tags)


def test_train_registers_v1_with_gate_tags_and_metrics(env: Env) -> None:
    backtest_id = env.backtest()
    train_id = env.job(
        kind="train",
        queue="experiment",
        submitted_by="alice",
        depends_on=[backtest_id],
    )
    env.run("experiment", "exp_role")
    assert env.row(train_id)["state"] == "SUCCEEDED", env.row(train_id)["error"]

    registry = FilesystemRegistry(env.registry_root)
    assert [v.number for v in registry.list_versions(env.spec)] == [1]
    tags = _tags(env, 1)
    assert not {"backtest_state", "backtest_spec_version", "backtest_config_hash"} & set(tags)
    assert tags["spec_hash"] != tags["config_hash"]  # spec_hash stays the spec content hash
    assert tags["conformance"] == "passed"
    assert tags["submitted_by"] == "alice"
    assert tags["retrain_strategy"] == "full"
    assert tags["backtest_run_id"] == str(backtest_id)
    assert tags["platform_run_id"] == str(
        env.scalar("SELECT id FROM core.runs WHERE job_id = %s", train_id)
    )
    assert tags["image_tag"] == "img:test"
    assert {"skill_vs_snaive", "wape"} <= set(registry.metrics(env.spec, 1))


def test_a_backtest_and_a_train_write_only_to_the_workdir_and_the_registry(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    monkeypatch.chdir(sandbox)
    monkeypatch.setenv("HOME", str(sandbox))
    monkeypatch.setenv("TMPDIR", str(sandbox))
    env.backtest()
    env.train()
    assert list(sandbox.iterdir()) == []  # nothing in the cwd, HOME or TMPDIR
    assert {p.name for p in tmp_path.iterdir()} <= {"sandbox", "reg", "work"}


def test_train_version_passes_gate_backtest_exists_and_loadable(env: Env) -> None:
    env.backtest()
    env.train()
    config, evidence = assemble_evidence(
        env.db["api"], FilesystemRegistry(env.registry_root), env.spec, 1
    )
    result = gate_evaluate(config, evidence, approver=None)
    status = {c.name: c.status for c in result.checks}
    assert status["backtest_exists"] == "passed"
    assert status["loadable_here"] == "passed"


def test_inprocess_train_records_no_model_image_or_python_tag(env: Env) -> None:
    env.backtest()
    env.train()
    tags = _tags(env, 1)
    assert "model_image" not in tags and "python" not in tags


def test_train_ignores_a_backtest_from_another_plugin_version(env: Env) -> None:
    job_id = env.backtest()
    env.db["super"].execute(
        "UPDATE forecast.backtests SET plugin_version = '0.0.1' WHERE job_id = %s", (job_id,)
    )
    env.train()
    assert not _tags(env, 1).get("backtest_run_id")


WINDOW = "2h"  # 12 periods on the 10-minute grid
WINDOW_PERIODS = 12


def test_backtest_honours_the_payload_window_and_the_train_it_feeds_matches_it(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.worker import backtest_core

    windows: list[int | None] = []
    real = backtest_core.build_inputs

    def spy(*args: Any, **kwargs: Any) -> Any:
        windows.append(kwargs["window"])
        return real(*args, **kwargs)

    monkeypatch.setattr(backtest_core, "build_inputs", spy)
    job_id = env.job(
        kind="backtest",
        queue="experiment",
        payload=psycopg.types.json.Jsonb({"window": WINDOW, "strategy": "full"}),
    )
    assert env.run("experiment", "exp_role")
    assert env.row(job_id)["state"] == "SUCCEEDED", env.row(job_id)["error"]
    assert set(windows) == {WINDOW_PERIODS}
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", job_id)
    assert manifest["backtest"]["window"] == str(WINDOW_PERIODS)

    env.train(window=WINDOW)
    tags = _tags(env, 1)
    assert tags["backtest_run_id"] == str(job_id)
    assert tags["train_window"] == str(WINDOW_PERIODS)


def test_backtest_without_a_window_records_the_specs_own(env: Env) -> None:
    job_id = env.backtest()  # the spec is expanding: all history
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", job_id)
    assert manifest["backtest"]["window"] == "all"


def test_train_ignores_a_backtest_run_on_another_window(env: Env) -> None:
    env.backtest()  # all history
    env.train(window=WINDOW)
    assert not _tags(env, 1).get("backtest_run_id")


def test_gate_rejects_a_backtest_run_on_another_window_than_the_trained_one(env: Env) -> None:
    env.backtest()
    env.train()
    registry = FilesystemRegistry(env.registry_root)
    _, evidence = assemble_evidence(env.db["api"], registry, env.spec, 1)
    assert evidence.backtest is not None  # both ran on all history

    registry.set_tag(env.spec, 1, "train_window", str(WINDOW_PERIODS))
    _, mismatched = assemble_evidence(env.db["api"], registry, env.spec, 1)
    assert mismatched.backtest is None


def test_evidence_requires_same_fit_image(env: Env) -> None:
    job_id = env.backtest()  # in-process: no fit image
    image = f"registry.example.com/peyto/models@sha256:{'1' * 64}"
    env.db["super"].execute(
        "UPDATE core.runs SET manifest = manifest || jsonb_build_object('executor',"
        " jsonb_build_object('fit_image', %s::text)) WHERE job_id = %s",
        (image, job_id),
    )  # the backtest ran in a model image, this train runs in-process
    env.train()
    assert not _tags(env, 1).get("backtest_run_id")


def test_evidence_without_an_executor_block_is_an_inprocess_backtest(env: Env) -> None:
    env.backtest()
    env.train()
    assert _tags(env, 1).get("backtest_run_id")


def test_train_attaches_the_succeeded_attempt_not_the_latest_written_row(env: Env) -> None:
    job_id = env.backtest()
    env.db["super"].execute(
        "INSERT INTO forecast.backtests (job_id, attempt, spec, spec_version, config_hash, plugin,"
        " plugin_version, origins, metrics) SELECT job_id, 0, spec, spec_version, config_hash,"
        ' plugin, plugin_version, origins, \'{"wape": 99, "skill_vs_snaive": -9}\''
        " FROM forecast.backtests WHERE job_id = %s",
        (job_id,),
    )  # a lost attempt's row, written after the succeeded one
    env.train()
    metrics = FilesystemRegistry(env.registry_root).metrics(env.spec, 1)
    assert metrics["wape"] != 99


class _Lost:
    """A keeper stand-in: the lease is gone, but nothing here notices before the store."""

    def check(self) -> None:
        return None

    def stop(self) -> None:
        return None


def test_backtest_store_is_fenced_so_a_lost_lease_writes_nothing(env: Env) -> None:
    job_id = env.job(kind="backtest", queue="experiment")
    ctx = env.ctx("exp_role")
    conn = ctx.connect()
    lease = QueueClient(conn).claim("experiment", "w1")
    assert lease is not None
    env.db["super"].execute("UPDATE core.jobs SET worker_id = 'thief' WHERE id = %s", (job_id,))
    with pytest.raises(LeaseLost):
        handle_backtest(ctx, conn, lease, _Lost())  # type: ignore[arg-type]
    conn.close()
    for table in ("backtests", "backtest_cells"):
        assert env.scalar(f"SELECT count(*) FROM forecast.{table} WHERE job_id = %s", job_id) == 0


def test_train_without_backtest_registers_but_fails_backtest_exists(env: Env) -> None:
    train_id = env.train()
    assert env.row(train_id)["state"] == "SUCCEEDED"
    tags = _tags(env, 1)
    assert not tags.get("backtest_run_id")
    registry = FilesystemRegistry(env.registry_root)
    assert dict(registry.metrics(env.spec, 1)) == {}
    config, evidence = assemble_evidence(env.db["api"], registry, env.spec, 1)
    result = gate_evaluate(config, evidence, approver=None)
    assert {c.name: c.status for c in result.checks}["backtest_exists"] == "failed"


def test_gate_scores_the_champion_from_the_backtest_row(env: Env, tmp_path: Path) -> None:
    champion = register_model(env.db, str(env.registry_root), env.spec, tmp_path)
    env.backtest()
    env.train()
    registry = FilesystemRegistry(env.registry_root)
    _, evidence = assemble_evidence(env.db["api"], registry, env.spec, champion + 1)
    row_metrics = env.scalar(
        "SELECT champion_metrics FROM forecast.backtests WHERE spec = %s", env.spec
    )
    assert evidence.champion is not None
    assert evidence.champion.version == champion
    assert evidence.champion.wape == row_metrics["wape"]  # the registry has no metrics for it


def test_train_incremental_on_full_only_plugin_falls_back_to_full(env: Env, tmp_path: Path) -> None:
    register_model(env.db, str(env.registry_root), env.spec, tmp_path)  # a champion exists
    env.backtest()
    env.train(strategy="incremental")
    tags = _tags(env, 2)
    assert tags["retrain_strategy"] == "full"
    assert tags["fallback_reason"] == "plugin does not support incremental"
    assert "parent_version" not in tags
    assert "champion_wape" not in tags


def test_train_without_origin_fails_with_message(env: Env) -> None:
    job_id = env.job(kind="train", queue="experiment", origin=None)
    env.run("experiment", "exp_role")
    row = env.row(job_id)
    assert (row["state"], row["error"]) == ("FAILED", "train job has no origin")


def test_train_unknown_strategy_fails_the_job(env: Env) -> None:
    train_id = env.train(strategy="sideways")
    row = env.row(train_id)
    assert row["state"] == "FAILED"
    assert "unknown retrain strategy" in row["error"]


class _Incremental(SeasonalNaive):
    retrain_strategies: ClassVar[tuple[str, ...]] = ("full", "incremental")
    calls: ClassVar[list[tuple[int, dict[str, float]]]] = []
    fail: ClassVar[bool] = False

    def fit_incremental(self, inputs: Any, *, budget: dict[str, float], seed: int | None) -> Self:
        if type(self).fail:
            raise RuntimeError("diverged")
        type(self).calls.append((inputs.history.num_rows, dict(budget)))
        return self


@pytest.fixture
def incremental_plugin(monkeypatch: pytest.MonkeyPatch) -> type[_Incremental]:
    _Incremental.calls = []
    _Incremental.fail = False
    plugins = {"seasonal_naive": _Incremental}
    monkeypatch.setattr("peyto.worker.specs.discover_plugins", lambda: plugins)
    monkeypatch.setattr("peyto.plugins.catalog.discover_plugins", lambda: plugins)
    monkeypatch.setattr("peyto.registry.loader.discover_plugins", lambda: plugins)
    return _Incremental


def test_train_incremental_continues_from_the_champion(
    env: Env, tmp_path: Path, incremental_plugin: type[_Incremental]
) -> None:
    register_model(env.db, str(env.registry_root), env.spec, tmp_path)
    env.backtest()
    env.train(strategy="incremental", budget={"epochs": 3})
    tags = _tags(env, 2)
    assert tags["retrain_strategy"] == "incremental"
    assert tags["parent_version"] == "1"
    assert "fallback_reason" not in tags
    assert incremental_plugin.calls == [(incremental_plugin.calls[0][0], {"epochs": 3})]


def test_train_failed_incremental_is_retried_as_full(
    env: Env, tmp_path: Path, incremental_plugin: type[_Incremental]
) -> None:
    register_model(env.db, str(env.registry_root), env.spec, tmp_path)
    incremental_plugin.fail = True
    env.train(strategy="incremental")
    tags = _tags(env, 2)
    assert tags["retrain_strategy"] == "full"
    assert tags["fallback_reason"] == "incremental_failed: RuntimeError"


# -- predict ----------------------------------------------------------------------------------


def _trained(env: Env) -> int:
    env.backtest()
    env.train()
    return 1


def _predict(env: Env, **overrides: Any) -> UUID:
    job_id = env.job(kind="predict", queue="inference", model_version=1, **overrides)
    assert env.run("inference", "inf_role")
    return job_id


def test_predict_official_publishes_horizon_times_series_and_ledger_row(env: Env) -> None:
    _trained(env)
    job_id = _predict(env)
    assert env.row(job_id)["state"] == "SUCCEEDED", env.row(job_id)["error"]
    n_rows = env.scalar("SELECT count(*) FROM forecast.forecasts WHERE spec = %s", env.spec)
    assert n_rows == HORIZON * N_SERIES
    ledger = (
        env.db["super"]
        .execute(
            "SELECT job_id, model_version, n_rows FROM forecast.published"
            " WHERE spec = %s AND origin = %s",
            (env.spec, ORIGIN),
        )
        .fetchall()
    )
    assert ledger == [(job_id, 1, HORIZON * N_SERIES)]
    row = (
        env.db["super"]
        .execute(
            "SELECT min(h), max(h), count(q10), count(q90) FROM forecast.forecasts WHERE spec = %s",
            (env.spec,),
        )
        .fetchone()
    )
    assert row == (1, HORIZON, HORIZON * N_SERIES, HORIZON * N_SERIES)


def test_predict_official_twice_fails_already_published(env: Env) -> None:
    _trained(env)
    _predict(env)
    second = _predict(env)
    row = env.row(second)
    assert row["state"] == "FAILED"
    assert "already published" in row["error"]
    assert env.scalar("SELECT count(*) FROM forecast.forecasts WHERE spec = %s", env.spec) == (
        HORIZON * N_SERIES
    )


def test_predict_official_drops_its_staging_when_staging_fails_before_publish(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    _trained(env)

    def boom(*_: Any, **__: Any) -> int:
        raise RuntimeError("disk full")

    monkeypatch.setattr("peyto.worker.handlers.predict.insert_staged", boom)
    job_id = _predict(env)
    row = env.row(job_id)
    assert row["state"] == "FAILED"
    assert "disk full" in row["error"]
    staged = env.scalar(
        "SELECT count(*) FROM pg_tables WHERE schemaname = 'forecast_stage'"
        " AND tablename = core.stage_name(%s, %s)",
        job_id,
        row["attempts"],
    )
    assert staged == 0


def test_predict_adhoc_writes_adhoc_forecasts_only(env: Env) -> None:
    _trained(env)
    job_id = _predict(env, purpose="adhoc")
    assert env.row(job_id)["state"] == "SUCCEEDED", env.row(job_id)["error"]
    assert (
        env.scalar(
            "SELECT count(*) FROM forecast.adhoc_forecasts WHERE job_id = %s AND purpose = 'adhoc'",
            job_id,
        )
        == HORIZON * N_SERIES
    )
    assert env.scalar("SELECT count(*) FROM forecast.forecasts WHERE spec = %s", env.spec) == 0


def test_predict_official_without_pin_resolves_the_champion(env: Env, tmp_path: Path) -> None:
    version = register_model(env.db, str(env.registry_root), env.spec, tmp_path)
    job_id = env.job(kind="predict", queue="inference")
    assert env.run("inference", "inf_role")
    row = env.row(job_id)
    assert row["state"] == "SUCCEEDED", row["error"]
    assert row["model_version"] == version
    ledger = env.db["super"].execute(
        "SELECT model_version FROM forecast.published WHERE spec = %s", (env.spec,)
    )
    assert ledger.fetchall() == [(version,)]
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", job_id)
    assert manifest["predict"]["model_version"] == version
    assert manifest["predict"]["resolved_from"] == "champion"


def test_predict_official_without_pin_or_champion_fails_clearly(env: Env) -> None:
    job_id = env.job(kind="predict", queue="inference")
    env.run("inference", "inf_role")
    row = env.row(job_id)
    assert row["state"] == "FAILED"
    assert row["error"] == f"no model version pinned and {env.spec} has no champion"
    assert env.scalar("SELECT count(*) FROM forecast.published WHERE spec = %s", env.spec) == 0


def test_predict_adhoc_without_pin_still_fails(env: Env, tmp_path: Path) -> None:
    register_model(env.db, str(env.registry_root), env.spec, tmp_path)
    job_id = env.job(kind="predict", queue="inference", purpose="adhoc")
    env.run("inference", "inf_role")
    row = env.row(job_id)
    assert (row["state"], row["error"]) == ("FAILED", "no model version pinned")


def test_predict_explicit_pin_wins_over_the_champion(env: Env, tmp_path: Path) -> None:
    _trained(env)  # version 1, challenger only
    register_model(env.db, str(env.registry_root), env.spec, tmp_path)  # version 2, champion
    job_id = _predict(env)  # pinned to 1
    assert env.row(job_id)["state"] == "SUCCEEDED", env.row(job_id)["error"]
    assert env.scalar("SELECT model_version FROM forecast.published WHERE spec = %s", env.spec) == 1


def test_predict_unknown_version_fails_with_reason(env: Env) -> None:
    job_id = env.job(kind="predict", queue="inference", model_version=7)
    env.run("inference", "inf_role")
    row = env.row(job_id)
    assert row["state"] == "FAILED"
    assert "version 7" in row["error"]


def _stale_env(
    db: Db, container: PostgresContainer, tmp_path: Path, insert_job: Callable[..., UUID]
) -> Env:
    def long_deadline(content: dict[str, Any]) -> None:
        content["time"]["runs"][0]["deadline"] = "3650d"  # keeps the defer window open

    return _make_env(
        db, container, tmp_path, insert_job, content_edit=long_deadline, stale_series="s1"
    )


def test_predict_stale_history_defers_while_deadline_allows(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
) -> None:
    env = _stale_env(db, postgres_container, tmp_path, insert_job)
    job_id = env.job(kind="predict", queue="inference", model_version=1)
    env.run("inference", "inf_role")
    row = env.row(job_id)
    assert row["state"] == "PENDING"
    assert row["deferrals"] == 1
    assert row["not_before"] is not None
    assert row["error"] == "stale history"
    assert env.scalar("SELECT count(*) FROM forecast.forecasts WHERE spec = %s", env.spec) == 0


def test_predict_stale_history_with_pinned_as_of_fails(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
) -> None:
    env = _stale_env(db, postgres_container, tmp_path, insert_job)
    job_id = env.job(kind="predict", queue="inference", model_version=1, pin_as_of=True, as_of=AT)
    env.run("inference", "inf_role")
    row = env.row(job_id)
    assert row["state"] == "FAILED"
    assert row["error"] == "stale history: s1"


def test_predict_stale_history_after_deadline_fails(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
) -> None:
    # An origin a month back has no history and a deadline long past: defer is refused.
    env = _make_env(db, postgres_container, tmp_path, insert_job)
    old = ORIGIN - timedelta(days=30)
    job_id = env.job(kind="predict", queue="inference", model_version=1, origin=old)
    env.run("inference", "inf_role")
    row = env.row(job_id)
    assert row["state"] == "FAILED"
    assert row["error"].startswith("stale history")
    assert row["deferrals"] == 0


def test_train_does_not_register_once_its_lease_was_released_during_the_fit(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.job(kind="train", queue="experiment")
    ctx = env.ctx("exp_role")
    conn = ctx.connect()
    lease = QueueClient(conn).claim("experiment", "w1")
    assert lease is not None
    keeper = LeaseKeeper(ctx.connect, lease)
    keeper.start()
    real_fit = train_handler._fit

    def fit_then_drain_releases(*args: Any, **kwargs: Any) -> Any:
        out = real_fit(*args, **kwargs)
        keeper.abandon()  # what the drain does just before it releases the job
        return out

    monkeypatch.setattr(train_handler, "_fit", fit_then_drain_releases)
    with pytest.raises(LeaseLost):
        handle_train(ctx, conn, lease, keeper)
    keeper.stop()
    conn.close()
    with pytest.raises(VersionNotFound):  # nothing was registered
        FilesystemRegistry(env.registry_root).list_versions(env.spec)
