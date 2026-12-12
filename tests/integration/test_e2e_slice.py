"""End-to-end slice: backtest -> train -> gate -> promote -> materialize -> predict -> published,
then evaluate -> accuracy and a decayed series -> retrain chain -> auto-promotion.

Runs the workers in-process (``run_once`` until idle) against a real queue, a filesystem
registry and each feature source (Postgres table, Feast), on a daily market grid and a
10-minute grid. The Feast case reads through the least-privilege ``feast_worker`` login.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import psycopg
import pyarrow as pa
import pytest
from api_fixtures import make_key
from api_job_support import APP_DB, AT, scalar, spec_content, worker_ctx
from fastapi.testclient import TestClient
from feast import FeatureStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from testcontainers.community.postgres import PostgresContainer

from peyto.api.deps import connect_kwargs
from peyto.features.online import FeastOnlineSource
from peyto.features.port import FeatureSource
from peyto.features.postgres import (
    PostgresFeatureSource,
    load_feast_observations,
    load_observations,
)
from peyto.jobqueue.chains import create_chain
from peyto.monitor import PostgresSink
from peyto.monitor.checks.base import stored_specs
from peyto.monitor.decay import AUTO_APPROVER, DecayRetrain
from peyto.plugins.discovery import discover_plugins
from peyto.promotion import service
from peyto.promotion.evidence import assemble_evidence
from peyto.promotion.gate import evaluate as gate_evaluate
from peyto.registry import (
    FilesystemRegistry,
    ReadOnlyRegistry,
    RegistrationManifest,
)
from peyto.serve.app import create_app
from peyto.serve.models import ModelCache, postgres_spec_loader
from peyto.serve.requests_log import postgres_request_log
from peyto.serve.settings import ServeSettings
from peyto.specs.calendars import PostgresCalendarSource
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore
from peyto.testing.calendars import MARKET_HOLIDAYS, MARKET_TZ, weekdays
from peyto.testing.synthetic import make_inputs
from peyto.timegrid import (
    CalendarGrid,
    FixedGrid,
    TimeGrid,
    last_complete,
    period_starting,
    previous_periods,
)
from peyto.timegrid.period import next_periods
from peyto.worker.context import WorkerContext
from peyto.worker.inputs import build_inputs, payload_window
from peyto.worker.loop import run_once

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
SOURCES = ("postgres", "feast")
DATASETS = {"postgres": "target_daily", "feast": "target_values"}  # feast: the view's name
LOADED = datetime(2020, 1, 1, tzinfo=UTC)  # before any real claim, so as_of always sees it
N_SERIES = 3
FIRST_DAY = date(2024, 1, 1)  # >= history_window (400) listed days before the origin
LAST_DAY = date(2027, 6, 30)
MAX_JOBS = 20
QUANTILES = ("q10", "q50", "q90")


@dataclass(frozen=True)
class Case:
    """One grid/model combination."""

    id: str
    grid_cfg: dict[str, Any]
    tz: str
    data_lag: str
    horizon: int
    plugin: str
    params: dict[str, Any]
    n_periods: int
    calendar: bool


CASES = [
    Case(
        "daily_market",
        {"kind": "calendar"},
        MARKET_TZ,
        "6h",
        5,
        "seasonal_naive",
        {"season_length": 5},
        150,
        True,
    ),
    Case(
        "ten_minute",
        {"kind": "fixed", "every": "10m"},
        "UTC",
        "2m",
        6,
        "ar_recursive",
        {"lags": 5},
        200,
        False,
    ),
]


def _spec_content(case: Case, name: str, calendar: str | None, dataset: str) -> dict[str, Any]:
    grid = {**case.grid_cfg, **({"calendar": calendar} if calendar is not None else {})}
    content = spec_content(name)
    content["data"]["target"]["feature_view"] = dataset
    content["time"].update(timezone=case.tz, grid=grid, data_lag=case.data_lag)
    # A long deadline keeps the late-data defer window open whatever the real clock is.
    content["time"]["runs"][0]["deadline"] = "3650d"
    content["model"].update(plugin=case.plugin, params=case.params)
    content["horizon"]["steps"] = case.horizon
    # The synthetic series are near-deterministic and the benchmark is a seasonal-naive model,
    # so the candidate cannot be expected to beat it by a margin, and the noise is too small for
    # the 80% interval to land in the default coverage band. Minimum skill -1.0 and no coverage
    # band only require the evidence to exist; the other checks (backtest exists, loadable,
    # approved by someone else) still run for real.
    content["promotion"]["gate"] = {
        "metric": "skill_vs_snaive",
        "min": -1.0,
        "coverage_band": None,
        "approval": "required",
    }
    # Three evaluated origins below zero skill retrain from the last 20 days, and the result is
    # promoted without a human when the gate passes.
    content["retrain"] = [
        {
            "name": "decay",
            "strategy": "full",
            "on": {"skill_below": 0.0, "for_origins": 3},
            "window": "20d",
            "promotion": "auto",
        }
    ]
    return content


@dataclass
class Slice:
    """Everything one e2e run needs."""

    case: Case
    source: str
    db: Db
    container: PostgresContainer
    feature_conns: dict[str, psycopg.Connection[Any]]
    features: FeatureSource
    tmp_path: Path
    name: str
    grid: TimeGrid
    origin: datetime
    spec: ForecastSpec
    conns: list[psycopg.Connection[Any]] = field(default_factory=list)

    def ctx(self, user: str, *, readonly: bool) -> WorkerContext:
        registry: Any = FilesystemRegistry(self.tmp_path / "reg")
        if readonly:
            registry = ReadOnlyRegistry(registry)
        return worker_ctx(
            self.container,
            user,
            self.tmp_path,
            features=self.features,
            registry=registry,
            image_tag="img:e2e",
            worker_id=f"w-{user}",
        )

    def drain(self, queue: str, user: str) -> int:
        """Run the worker until the queue is idle; returns how many jobs it processed."""
        ctx = self.ctx(user, readonly=queue == "inference")
        done = 0
        while run_once(ctx, queue):
            done += 1
            assert done <= MAX_JOBS, "worker did not go idle"
        return done

    def scalar(self, query: str, *params: Any) -> Any:
        return scalar(self.db["super"], query, *params)

    def states(self, job_ids: tuple[Any, ...]) -> list[tuple[str, str | None]]:
        with self.db["super"].cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT state, error FROM core.jobs WHERE id = ANY(%s)", (list(job_ids),))
            by_state = cur.fetchall()
        return [(r["state"], r["error"]) for r in by_state]

    def load(self, table: pa.Table) -> None:
        conn = self.feature_conns["loader"]
        if self.source == "postgres":
            load_observations(conn, DATASETS["postgres"], table, loaded_at=LOADED)
            return
        load_feast_observations(conn, table, LOADED)


def _build_grid(case: Case, days: list[date]) -> TimeGrid:
    if case.calendar:
        return CalendarGrid(days, tz=case.tz)
    return FixedGrid(timedelta(minutes=10), "UTC")


def _delay(case: Case) -> timedelta:
    return {"6h": timedelta(hours=6), "2m": timedelta(minutes=2)}[case.data_lag]


@pytest.fixture(scope="session")
def feast_worker_store(feast_store: FeatureStore, feast_dsn: Any) -> FeatureStore:
    """A FeatureStore logged in as the workers' ``feast_worker`` role (registry applied)."""
    from dataclasses import replace

    from peyto.feast_repo.config import repo_config

    return FeatureStore(config=repo_config(replace(feast_dsn, user="feast_worker")))


@pytest.fixture(
    params=[(c, src) for src in SOURCES for c in CASES], ids=lambda p: f"{p[0].id}-{p[1]}"
)
def sl(
    request: pytest.FixtureRequest,
    db: Db,
    postgres_container: PostgresContainer,
    features_conns: dict[str, psycopg.Connection[Any]],
    tmp_path: Path,
) -> Slice:
    case, source = request.param
    features_conns["super"].execute("TRUNCATE features.observations, features.target_values")
    features: FeatureSource
    if source == "feast":
        build = request.getfixturevalue("feast_source_for")
        features = build("feast_worker", request.getfixturevalue("feast_worker_store"))
    else:
        features = PostgresFeatureSource(features_conns["reader"])
    name = f"e2e_{uuid4().hex[:10]}"
    calendar = f"cal_{uuid4().hex[:8]}" if case.calendar else None
    days = weekdays(FIRST_DAY, LAST_DAY, MARKET_HOLIDAYS)
    if calendar is not None:
        for day in days:
            db["api"].execute(
                "INSERT INTO core.calendars (name, day) VALUES (%s, %s)", (calendar, day)
            )
    grid = _build_grid(case, days)
    spec = ForecastSpec.model_validate(_spec_content(case, name, calendar, DATASETS[source]))
    SpecStore().register(
        db["api"],
        spec,
        submitted_by="alice",
        plugins=discover_plugins(),
        calendars=PostgresCalendarSource(db["api"]),
        at=AT,
    )
    origin = last_complete(grid, AT, _delay(case)).start
    return Slice(
        case,
        source,
        db,
        postgres_container,
        features_conns,
        features,
        tmp_path,
        name,
        grid,
        origin,
        spec,
    )


def _history(sl: Slice, extra_periods: int) -> pa.Table:
    """Synthetic history ending ``extra_periods`` periods after the origin."""
    at = AT
    if extra_periods:
        at = next_periods(sl.grid, sl.origin, extra_periods)[-1].end + _delay(sl.case)
    return make_inputs(
        sl.grid,
        n_series=N_SERIES,
        n_periods=sl.case.n_periods + extra_periods,
        horizon=sl.case.horizon,
        at=at,
        data_lag=_delay(sl.case),
    ).history


def _split_at_origin(table: pa.Table, origin: datetime) -> tuple[pa.Table, pa.Table]:
    keep = [ds <= origin for ds in table["ds"].to_pylist()]
    return table.filter(keep), table.filter([not k for k in keep])


def _train_promote_publish(sl: Slice, upto_origin: pa.Table) -> Any:
    """Load history up to the origin, then backtest, train, promote and publish the origin.

    Returns:
        The official materialize + predict chain.
    """
    case, db = sl.case, sl.db
    sl.load(upto_origin)

    # experiment queue: backtest then train
    experiment = create_chain(
        db["api"],
        spec_name=sl.name,
        steps=["backtest", "train"],
        grid=sl.grid,
        data_lag=_delay(case),
        origin=sl.origin,
        purpose="adhoc",
        submitted_by="alice",
        model_version=1,
    )
    assert experiment.created
    assert sl.drain("experiment", "exp_role") == 2
    assert sl.states(experiment.job_ids) == [("SUCCEEDED", None), ("SUCCEEDED", None)]

    # gate and promote (approver differs from the submitter)
    registry = FilesystemRegistry(sl.tmp_path / "reg")
    config, evidence = assemble_evidence(db["api"], registry, sl.name, 1)
    gate = gate_evaluate(config, evidence, approver="approver")
    assert gate.passed, [c for c in gate.checks if c.status != "passed"]
    service.promote(db["api"], registry, sl.name, 1, actor="approver", reason="e2e", gate=gate)
    assert registry.resolve(sl.name, "champion") == 1

    # inference queue: materialize then predict
    official = create_chain(
        db["api"],
        spec_name=sl.name,
        steps=["materialize", "predict"],
        grid=sl.grid,
        data_lag=_delay(case),
        origin=sl.origin,
        purpose="official",
        model_version=1,
        trigger=f"e2e-{sl.name}",
    )
    assert sl.drain("inference", "inf_role") == 2
    assert sl.states(official.job_ids) == [("SUCCEEDED", None), ("SUCCEEDED", None)]
    return official


def test_slice_backtest_train_promote_predict_publish_and_late_data(sl: Slice) -> None:
    case, db = sl.case, sl.db
    upto_origin, after = _split_at_origin(_history(sl, 1), sl.origin)
    official = _train_promote_publish(sl, upto_origin)
    published = sl.scalar(
        "SELECT count(*) FROM forecast.published WHERE spec = %s AND origin = %s",
        sl.name,
        sl.origin,
    )
    assert published == 1
    n_rows, h_min, h_max = db["super"].execute(
        "SELECT count(*), min(h), max(h) FROM forecast.forecasts WHERE spec = %s", (sl.name,)
    ).fetchone() or (None, None, None)
    assert (n_rows, h_min, h_max) == (N_SERIES * case.horizon, 1, case.horizon)

    # resending the same chain collapses onto it and publishes nothing new
    again = create_chain(
        db["api"],
        spec_name=sl.name,
        steps=["materialize", "predict"],
        grid=sl.grid,
        data_lag=_delay(case),
        origin=sl.origin,
        purpose="official",
        model_version=1,
        trigger=f"e2e-{sl.name}",
    )
    assert (again.created, again.chain_id) == (False, official.chain_id)
    assert sl.drain("inference", "inf_role") == 0
    assert sl.scalar("SELECT count(*) FROM forecast.published WHERE spec = %s", sl.name) == 1
    assert sl.scalar("SELECT count(*) FROM forecast.forecasts WHERE spec = %s", sl.name) == (
        N_SERIES * case.horizon
    )

    # late data: origin + 1 has no data yet, so predict defers until it arrives
    next_origin = next_periods(sl.grid, sl.origin, 1)[0].start
    late = create_chain(
        db["api"],
        spec_name=sl.name,
        steps=["predict"],
        grid=sl.grid,
        data_lag=_delay(case),
        origin=next_origin,
        purpose="official",
        model_version=1,
    )
    assert sl.drain("inference", "inf_role") == 1
    assert sl.states(late.job_ids) == [("PENDING", "stale history")]
    assert sl.scalar("SELECT count(*) FROM forecast.published WHERE spec = %s", sl.name) == 1

    sl.load(after)
    db["super"].execute(
        "UPDATE core.jobs SET not_before = NULL WHERE id = ANY(%s)", (list(late.job_ids),)
    )
    assert sl.drain("inference", "inf_role") == 1
    assert sl.states(late.job_ids) == [("SUCCEEDED", None)]
    assert (
        sl.scalar(
            "SELECT count(*) FROM forecast.published WHERE spec = %s AND origin = %s",
            sl.name,
            next_origin,
        )
        == 1
    )
    steps = (
        db["super"]
        .execute(
            "SELECT DISTINCT h FROM forecast.forecasts WHERE spec = %s AND origin = %s ORDER BY h",
            (sl.name, next_origin),
        )
        .fetchall()
    )
    assert [h for (h,) in steps] == list(range(1, case.horizon + 1))


# --- monitoring: evaluate -> accuracy, and decay -> retrain -> auto-promotion ---

DECAY_SKILL = -0.4


def _evaluate_published(sl: Slice, after: pa.Table) -> tuple[Any, datetime]:
    """Mature the actuals of the published origin and run the evaluate step on the monitoring
    queue as monitor_role. Returns the chain and the as_of the step was pinned to."""
    sl.load(after)
    as_of = next_periods(sl.grid, sl.origin, sl.case.horizon)[-1].end + _delay(sl.case)
    chain = create_chain(
        sl.db["api"],
        spec_name=sl.name,
        steps=["evaluate"],
        grid=sl.grid,
        data_lag=_delay(sl.case),
        origin=sl.origin,
        purpose="official",
    )
    sl.db["super"].execute(
        "UPDATE core.jobs SET as_of = %s, pin_as_of = true WHERE id = ANY(%s)",
        (as_of, list(chain.job_ids)),
    )
    ctx = sl.ctx("monitor_role", readonly=True)
    ctx = replace(ctx, sink=PostgresSink(ctx.connect))
    assert run_once(ctx, "monitoring")
    assert sl.states(chain.job_ids) == [("SUCCEEDED", None)]
    return chain, as_of


def _inject_decayed_evaluations(sl: Slice, as_of: datetime) -> None:
    """Three evaluated origins (the published one and the two before) with skill < 0.

    The synthetic series cannot make a model genuinely lose to seasonal-naive, so the skill is
    written the way the evaluate handler records it, in ``monitoring.origin_skill`` (version 1
    is the champion; the published origin is re-scored by a later run).
    """
    earlier = previous_periods(sl.grid, sl.origin, 2)
    assert earlier is not None
    origins = [p.start for p in earlier] + [sl.origin]
    for origin in origins:
        sl.db["super"].execute(
            "INSERT INTO monitoring.origin_skill (spec, origin, model_version, as_of, skill,"
            " matured_cells, total_cells, fully_matured, job_id)"
            " VALUES (%s, %s, 1, %s, %s, 10, 10, true, gen_random_uuid())",
            (sl.name, origin, as_of + timedelta(minutes=1), DECAY_SKILL),
        )


def test_evaluate_scores_the_published_forecast_then_decay_retrains_and_auto_promotes(
    sl: Slice, connect_as: Any
) -> None:
    case, db = sl.case, sl.db
    upto_origin, after = _split_at_origin(_history(sl, case.horizon), sl.origin)
    _train_promote_publish(sl, upto_origin)

    # evaluate: matured actuals become accuracy rows (and a skill per origin in the manifest)
    chain, as_of = _evaluate_published(sl, after)
    assert sl.scalar("SELECT count(*) FROM monitoring.accuracy WHERE spec = %s", sl.name) == (
        N_SERIES * case.horizon
    )
    horizons = (
        db["super"]
        .execute(
            "SELECT h, n FROM monitoring.accuracy_summary"
            " WHERE spec = %s AND grain = 'h' ORDER BY h",
            (sl.name,),
        )
        .fetchall()
    )
    assert horizons == [(h, N_SERIES) for h in range(1, case.horizon + 1)]
    manifest = (
        db["super"]
        .execute("SELECT manifest FROM core.runs WHERE job_id = %s", (chain.job_ids[0],))
        .fetchone()
    )
    assert manifest is not None
    assert sl.origin.isoformat() in manifest[0]["skill_vs_snaive_by_origin"]

    # decay: three evaluated origins below zero skill create a backtest -> train chain
    _inject_decayed_evaluations(sl, as_of)
    registry = FilesystemRegistry(sl.tmp_path / "reg")
    decay = DecayRetrain(lambda: connect_as("api_role"), registry)
    decay.run_cycle(db["monitor"], AT, stored_specs(db["monitor"]))
    [(steps, submitted_by, key)] = (
        db["super"]
        .execute(
            "SELECT steps, submitted_by, idempotency_key FROM core.chains"
            " WHERE starts_with(idempotency_key, 'retrain:')"
        )
        .fetchall()
    )
    assert steps == ["backtest", "train"] and submitted_by == "system:decay"
    assert key == f"retrain:{sl.name}:decay:{sl.origin.isoformat()}"

    # the experiment worker runs it; the train honours the rule's window
    assert sl.drain("experiment", "exp_role") == 2
    jobs = (
        db["super"]
        .execute(
            "SELECT kind, state, payload FROM core.jobs"
            " WHERE starts_with(idempotency_key, 'retrain:') ORDER BY kind"
        )
        .fetchall()
    )
    assert [(k, st) for k, st, _ in jobs] == [("backtest", "SUCCEEDED"), ("train", "SUCCEEDED")]
    assert jobs[1][2]["window"] == "20d" and jobs[1][2]["strategy"] == "full"
    window = payload_window({"window": "20d"}, sl.spec, sl.grid, sl.origin)
    assert window is not None
    backtest_window = sl.scalar(
        "SELECT r.manifest -> 'backtest' ->> 'window' FROM core.runs r JOIN core.jobs j"
        " ON j.id = r.job_id WHERE j.kind = 'backtest' AND starts_with(j.idempotency_key,"
        " 'retrain:')"
    )
    assert backtest_window == str(window)  # the evidence was scored on the trained window
    assert registry.resolve(sl.name, "champion") == 1  # nothing promoted yet

    # the monitor loop promotes it through the full gate, audited as system:auto
    decay.run_cycle(db["monitor"], AT, stored_specs(db["monitor"]))
    assert registry.resolve(sl.name, "champion") == 2
    assert registry.resolve(sl.name, "previous_champion") == 1
    audit = (
        db["super"]
        .execute(
            "SELECT actor, to_version, state, gate ->> 'approver', (gate ->> 'passed')::bool"
            " FROM core.promotions WHERE model_name = %s ORDER BY created_at",
            (sl.name,),
        )
        .fetchall()
    )
    assert audit == [
        ("approver", 1, "DONE", "approver", True),
        (AUTO_APPROVER, 2, "DONE", AUTO_APPROVER, True),
    ]
    again = sl.scalar(
        "SELECT count(*) FROM core.chains WHERE starts_with(idempotency_key, 'retrain:')"
    )
    decay.run_cycle(db["monitor"], AT, stored_specs(db["monitor"]))
    assert (
        sl.scalar("SELECT count(*) FROM core.chains WHERE starts_with(idempotency_key, 'retrain:')")
        == again
    )
    assert sl.scalar("SELECT count(*) FROM core.promotions WHERE model_name = %s", sl.name) == 2


# --- online serving parity (CMP-6): serve answers what the official batch run published ---


@dataclass
class Serving:
    """A serve app wired to the slice's databases, registry and Feast store."""

    client: TestClient
    cache: ModelCache
    registry: FilesystemRegistry
    viewer: dict[str, str]
    modeler: dict[str, str]
    now: list[datetime]


def _serving(sl: Slice, feast_dsn: Any, origin: datetime) -> Serving:
    """Serve app with real auth, spec catalog, registry, online store and request log.

    The clock is frozen at the instant the origin period becomes complete, so
    ``last_complete(now)`` is the batch run's origin.
    """
    from peyto.feast_repo.config import repo_config

    host = sl.container.get_container_host_ip()
    port = int(sl.container.get_exposed_port(5432))
    dsn = f"postgresql://serve_role@{host}:{port}/{APP_DB}"
    period = period_starting(sl.grid, origin)
    assert period is not None
    now = [period.end + _delay(sl.case)]
    registry = FilesystemRegistry(sl.tmp_path / "reg")
    pool: ConnectionPool[Any] = ConnectionPool(
        dsn, min_size=1, max_size=2, kwargs=connect_kwargs(), open=True
    )
    pool.wait()
    cache = ModelCache(ReadOnlyRegistry(registry), (sl.name,), postgres_spec_loader(pool))
    cache.refresh()
    store = FeatureStore(config=repo_config(replace(feast_dsn, user="feast_serve")))
    settings = ServeSettings(dsn=dsn, specs=(sl.name,))
    app = create_app(
        settings,
        cache=cache,
        online=FeastOnlineSource(store),
        clock=lambda: now[0],
        request_log=postgres_request_log(pool),
    )
    app.state.pool = pool  # the test owns the pool (TestClient does not run the lifespan)
    return Serving(
        TestClient(app),
        cache,
        registry,
        {"X-API-Key": make_key(sl.db["api"], f"viewer-{sl.name}", ["viewer"])},
        {"X-API-Key": make_key(sl.db["api"], f"modeler-{sl.name}", ["modeler"])},
        now,
    )


def _published(sl: Slice) -> dict[tuple[str, int], dict[str, float]]:
    with sl.db["super"].cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT series_id, h, yhat, q10, q50, q90 FROM forecast.forecasts"
            " WHERE spec = %s AND origin = %s",
            (sl.name, sl.origin),
        )
        return {(r["series_id"], r["h"]): r for r in cur.fetchall()}


def _batch_rows(sl: Slice, registry: FilesystemRegistry) -> dict[tuple[str, int], dict[str, float]]:
    """The batch predict path re-run in double precision (the published columns are float4)."""
    spec = sl.spec
    inputs = build_inputs(
        spec,
        sl.grid,
        sl.features,
        origin=sl.origin,
        as_of=_official_as_of(sl),
        window=spec.data.features.history_window,
    )
    output = registry.load(sl.name, 1).forecaster.predict(inputs, quantiles=spec.model.quantiles)
    rows = output.table.to_pylist()
    return {(r["series_id"], r["h"]): r for r in rows}


def _assert_equals_published(sl: Slice, registry: FilesystemRegistry, body: dict[str, Any]) -> None:
    """Online rows equal the batch forecast: to rtol 1e-9, and exactly what was published."""
    published = _published(sl)
    batch = _batch_rows(sl, registry)
    assert len(body["rows"]) == len(published) == len(batch) == N_SERIES * sl.case.horizon
    for row in body["rows"]:
        key = (row["series_id"], row["h"])
        values = {"mean": row["mean"], **row["quantiles"]}
        stored = {"mean": published[key]["yhat"], **{q: published[key][q] for q in QUANTILES}}
        for name, online in values.items():
            assert online == pytest.approx(batch[key][name], rel=1e-9)
            # Published columns are float4: the online double must round to the stored value.
            assert np.float32(online) == np.float32(stored[name])


def _official_as_of(sl: Slice) -> datetime:
    row = (
        sl.db["super"]
        .execute(
            "SELECT as_of FROM core.jobs WHERE spec_name = %s AND kind = 'predict' AND origin = %s",
            (sl.name, sl.origin),
        )
        .fetchone()
    )
    assert row is not None
    as_of: datetime = row[0]
    return as_of


@pytest.fixture
def served(sl: Slice, feast_dsn: Any) -> Serving:
    if sl.source != "feast":
        pytest.skip("online serving reads the Feast online store")
    upto_origin, _ = _split_at_origin(_history(sl, 1), sl.origin)
    _train_promote_publish(sl, upto_origin)
    # Rebuild target_recent and materialize at the predict job's as_of A.
    sl.features.materialize(_official_as_of(sl), windows={DATASETS["feast"]: 400})
    return _serving(sl, feast_dsn, sl.origin)


def _forecast(served: Serving, sl: Slice, **extra: Any) -> Any:
    headers = served.modeler if "model_version" in extra else served.viewer
    body = {"spec": sl.name, "series": [f"s{i}" for i in range(N_SERIES)], **extra}
    return served.client.post("/v1/online/forecast", json=body, headers=headers)


def test_online_forecast_equals_the_published_batch_forecast(sl: Slice, served: Serving) -> None:
    got = _forecast(served, sl)

    assert got.status_code == 200, got.text
    body = got.json()
    assert body["model_version"] == 1 and body["stale"] is False
    assert datetime.fromisoformat(body["origin"]) == sl.origin
    _assert_equals_published(sl, served.registry, body)
    logged = (
        sl.db["super"]
        .execute(
            "SELECT model_version, origin, series_ids FROM forecast.online_requests"
            " WHERE spec = %s",
            (sl.name,),
        )
        .fetchall()
    )
    assert logged == [(1, sl.origin, ["s0", "s1", "s2"])]


def test_online_forecast_with_a_target_returns_the_published_rows_of_that_period(
    sl: Slice, served: Serving
) -> None:
    period = next_periods(sl.grid, sl.origin, 2)[1]  # the h=2 period
    target = period.start + (period.end - period.start) / 2

    got = _forecast(served, sl, target=target.isoformat())

    assert got.status_code == 200, got.text
    body = got.json()
    assert body["h"] == 2
    assert datetime.fromisoformat(body["target_period"]["start"]) == period.start
    assert datetime.fromisoformat(body["target_period"]["end"]) == period.end
    published = _published(sl)
    assert sorted(r["series_id"] for r in body["rows"]) == [f"s{i}" for i in range(N_SERIES)]
    for row in body["rows"]:
        assert datetime.fromisoformat(row["ds"]) == period.start
        stored = published[(row["series_id"], 2)]
        assert np.float32(row["mean"]) == np.float32(stored["yhat"])
        assert np.float32(row["quantiles"]["q50"]) == np.float32(stored["q50"])
    logged = (
        sl.db["super"]
        .execute(
            "SELECT target, response FROM forecast.online_requests WHERE spec = %s", (sl.name,)
        )
        .fetchall()
    )
    assert len(logged) == 1 and logged[0][0] == target
    assert logged[0][1] == body  # the stored response is exactly what was sent
    past = _forecast(served, sl, target=sl.origin.isoformat())
    assert past.status_code == 422 and past.json()["detail"]["reason"] == "already_observed"


def test_online_forecast_is_stale_once_the_clock_moves_past_the_loaded_history(
    sl: Slice, served: Serving
) -> None:
    served.now[0] = next_periods(sl.grid, sl.origin, 1)[0].end + _delay(sl.case)

    assert _forecast(served, sl).status_code == 409
    late = _forecast(served, sl, allow_stale=True)
    assert late.status_code == 200 and late.json()["stale"] is True
    _assert_equals_published(sl, served.registry, late.json())


def test_a_champion_promoted_mid_flight_is_served_after_one_refresh(
    sl: Slice, served: Serving
) -> None:
    assert _forecast(served, sl).json()["model_version"] == 1

    # Register an identical second version and make it champion.
    loaded = served.registry.load(sl.name, 1)
    model_dir = sl.tmp_path / "v2"
    artifact = loaded.forecaster.save(str(model_dir))
    manifest = RegistrationManifest(
        run_id="e2e-v2",
        spec_name=sl.name,
        spec_version=1,
        spec_hash="h",
        plugin=sl.case.plugin,
        plugin_version="0.1.0",
        feast_repo_sha="sha",
        image_tag="img:e2e",
    )
    v2 = served.registry.register(sl.name, str(model_dir), artifact, manifest, {})
    served.registry.set_alias(sl.name, "previous_champion", 1)  # what a promotion records
    served.registry.set_alias(sl.name, "champion", v2)

    assert _forecast(served, sl).json()["model_version"] == 1  # nothing swapped yet
    served.cache.refresh()  # one refresh interval later
    after = _forecast(served, sl)
    assert after.json()["model_version"] == v2
    _assert_equals_published(sl, served.registry, after.json())
    # The previous champion is still servable by version (modeler role) and unchanged.
    previous = _forecast(served, sl, model_version=1)
    assert previous.json()["model_version"] == 1
    _assert_equals_published(sl, served.registry, previous.json())
    unloaded = _forecast(served, sl, model_version=99)
    assert unloaded.status_code == 409 and unloaded.json()["detail"]["allowed"] == [1, v2]
    # model_version is a modeler privilege.
    as_viewer = served.client.post(
        "/v1/online/forecast",
        json={"spec": sl.name, "series": ["s0"], "model_version": 1},
        headers=served.viewer,
    )
    assert as_viewer.status_code == 403
    assert served.client.post("/v1/online/forecast", json={}).status_code == 401
