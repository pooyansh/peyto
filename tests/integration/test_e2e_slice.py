"""End-to-end slice: backtest -> train -> gate -> promote -> materialize -> predict -> published.

Runs the workers in-process (``run_once`` until idle) against a real queue, a filesystem
registry and the Postgres feature source, on a daily market grid and a 10-minute grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pyarrow as pa
import pytest
from api_job_support import AT
from psycopg.rows import dict_row
from testcontainers.community.postgres import PostgresContainer

from peyto.api._gate_evidence import assemble_evidence
from peyto.features.postgres import PostgresFeatureSource, load_observations
from peyto.jobqueue.chains import create_chain
from peyto.plugins.discovery import discover_plugins
from peyto.promotion import service
from peyto.promotion.gate import evaluate as gate_evaluate
from peyto.registry import FilesystemRegistry, ReadOnlyRegistry
from peyto.specs.calendars import PostgresCalendarSource
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore
from peyto.testing.calendars import MARKET_HOLIDAYS, MARKET_TZ, weekdays
from peyto.testing.synthetic import make_inputs
from peyto.timegrid import CalendarGrid, FixedGrid, TimeGrid, last_complete
from peyto.timegrid.period import next_periods
from peyto.worker.context import WorkerContext
from peyto.worker.loop import run_once

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
APP_DB = "forecast_app"
DATASET = "target_daily"
LOADED = datetime(2020, 1, 1, tzinfo=UTC)  # before any real claim, so as_of always sees it
N_SERIES = 3
FIRST_DAY = date(2024, 1, 1)  # >= history_window (400) listed days before the origin
LAST_DAY = date(2027, 6, 30)
MAX_JOBS = 20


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


def _spec_content(case: Case, name: str, calendar: str | None) -> dict[str, Any]:
    grid = dict(case.grid_cfg)
    if calendar is not None:
        grid["calendar"] = calendar
    return {
        "metadata": {"name": name, "owner": "ds-team"},
        "data": {
            "series_keys": ["entity_id"],
            "target": {"feature_view": DATASET, "column": "y"},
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
            "timezone": case.tz,
            "grid": grid,
            "data_lag": case.data_lag,
            # A long deadline keeps the late-data defer window open whatever the real clock is.
            "runs": [{"name": "tick", "on": "period", "steps": ["predict"], "deadline": "3650d"}],
        },
        "model": {
            "plugin": case.plugin,
            "plugin_version": ">=0.1,<1",
            "params": case.params,
            "quantiles": [0.1, 0.5, 0.9],
            "seed": 42,
        },
        "horizon": {"steps": case.horizon, "gap": 0},
        "backtest": {
            "strategy": "expanding",
            "n_origins": 6,
            "step": 5,
            "metrics": ["wape"],
            "breakdowns": ["h"],
        },
        # The synthetic series are near-deterministic and the benchmark is a seasonal-naive
        # model, so the candidate cannot be expected to beat it by a margin, and the noise is
        # too small for the 80% interval to land in the default coverage band. Minimum skill
        # -1.0 and no coverage band only require the evidence to exist; the other checks
        # (backtest exists, loadable, approved by someone else) still run for real.
        "promotion": {
            "gate": {
                "metric": "skill_vs_snaive",
                "min": -1.0,
                "coverage_band": None,
                "approval": "required",
            }
        },
        "monitoring": {"actuals": {"feature_service": "labels_daily_v1"}},
    }


@dataclass
class Slice:
    """Everything one e2e run needs."""

    case: Case
    db: Db
    container: PostgresContainer
    feature_conns: dict[str, psycopg.Connection[Any]]
    tmp_path: Path
    name: str
    grid: TimeGrid
    origin: datetime
    spec: ForecastSpec
    conns: list[psycopg.Connection[Any]] = field(default_factory=list)

    def ctx(self, user: str, *, readonly: bool) -> WorkerContext:
        container = self.container

        def connect() -> psycopg.Connection[Any]:
            return psycopg.connect(
                host=container.get_container_host_ip(),
                port=int(container.get_exposed_port(5432)),
                user=user,
                dbname=APP_DB,
                autocommit=True,
            )

        registry: Any = FilesystemRegistry(self.tmp_path / "reg")
        if readonly:
            registry = ReadOnlyRegistry(registry)
        return WorkerContext(
            connect=connect,
            features=PostgresFeatureSource(self.feature_conns["reader"]),
            registry=registry,
            image_tag="img:e2e",
            workdir=self.tmp_path / "work",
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
        found = self.db["super"].execute(query, params).fetchone()
        assert found is not None
        return found[0]

    def states(self, job_ids: tuple[Any, ...]) -> list[tuple[str, str | None]]:
        with self.db["super"].cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT state, error FROM core.jobs WHERE id = ANY(%s)", (list(job_ids),))
            by_state = cur.fetchall()
        return [(r["state"], r["error"]) for r in by_state]

    def load(self, table: pa.Table) -> None:
        load_observations(self.feature_conns["loader"], DATASET, table, loaded_at=LOADED)


def _build_grid(case: Case, days: list[date]) -> TimeGrid:
    if case.calendar:
        return CalendarGrid(days, tz=case.tz)
    return FixedGrid(timedelta(minutes=10), "UTC")


def _delay(case: Case) -> timedelta:
    return {"6h": timedelta(hours=6), "2m": timedelta(minutes=2)}[case.data_lag]


@pytest.fixture(params=CASES, ids=lambda c: c.id)
def sl(
    request: pytest.FixtureRequest,
    db: Db,
    postgres_container: PostgresContainer,
    features_conns: dict[str, psycopg.Connection[Any]],
    tmp_path: Path,
) -> Slice:
    case: Case = request.param
    features_conns["super"].execute("TRUNCATE features.observations")
    name = f"e2e_{uuid4().hex[:10]}"
    calendar = f"cal_{uuid4().hex[:8]}" if case.calendar else None
    days = weekdays(FIRST_DAY, LAST_DAY, MARKET_HOLIDAYS)
    if calendar is not None:
        for day in days:
            db["api"].execute(
                "INSERT INTO core.calendars (name, day) VALUES (%s, %s)", (calendar, day)
            )
    grid = _build_grid(case, days)
    spec = ForecastSpec.model_validate(_spec_content(case, name, calendar))
    SpecStore().register(
        db["api"],
        spec,
        submitted_by="alice",
        plugins=discover_plugins(),
        calendars=PostgresCalendarSource(db["api"]),
        at=AT,
    )
    origin = last_complete(grid, AT, _delay(case)).start
    return Slice(case, db, postgres_container, features_conns, tmp_path, name, grid, origin, spec)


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


def test_slice_backtest_train_promote_predict_publish_and_late_data(sl: Slice) -> None:
    case, db = sl.case, sl.db
    upto_origin, after = _split_at_origin(_history(sl, 1), sl.origin)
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
