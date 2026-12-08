"""End to end: scheduler ticks -> chains (real API app) -> workers -> published, with lineage.

A simulated window is ticked on a daily market grid and a 10-minute grid. The workers run
in-process until the queue is idle with the file transport on (no Marquez), and the events are
checked against the queue: one START and one terminal event per attempt, one run id per attempt,
the predict events name the forecasts dataset and the champion version the worker resolved, and
the promotion has its event.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings, make_key  # noqa: F401
from api_job_support import AT
from test_e2e_slice import (
    CASES,
    DATASETS,
    FIRST_DAY,
    LAST_DAY,
    Case,
    Slice,
    _build_grid,
    _delay,
    _history,
    _spec_content,
)
from testcontainers.community.postgres import PostgresContainer

from peyto.features.postgres import PostgresFeatureSource
from peyto.jobqueue.chains import create_chain
from peyto.lineage.emitters import EVENTS_FILE, FileEmitter
from peyto.lineage.promotion import promotion_hook
from peyto.promotion import service
from peyto.promotion.evidence import assemble_evidence
from peyto.promotion.gate import evaluate as gate_evaluate
from peyto.registry import FilesystemRegistry
from peyto.scheduler import ApiClient, FireState
from peyto.scheduler.plan import Schedule
from peyto.scheduler.tick import run_tick
from peyto.specs.model import ForecastSpec
from peyto.testing.calendars import MARKET_HOLIDAYS, weekdays
from peyto.timegrid import last_complete
from peyto.worker.loop import run_once

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
SOURCE = "postgres"
NAMESPACE = "e2e-ns"
MAX_JOBS = 40
FORECASTS = ("postgres://postgres:5432", "forecast_app.forecast.forecasts")
# (window start, window end, tick step) of the simulated scheduler, all before AT's last origin.
WINDOWS = {
    "daily_market": (
        datetime(2026, 11, 30, 5, tzinfo=UTC),
        datetime(2026, 12, 5, 5, tzinfo=UTC),
        timedelta(hours=6),
    ),
    "ten_minute": (
        datetime(2026, 12, 8, 9, 0, tzinfo=UTC),
        datetime(2026, 12, 8, 9, 30, tzinfo=UTC),
        timedelta(minutes=1),
    ),
}
# Periods whose end plus the data lag falls in the window: Mon-Thu of the trading week (Friday's
# lands after the window end); three 10-minute periods.
EXPECTED_CHAINS = {"daily_market": 4, "ten_minute": 3}


class ScopedClient(ApiClient):
    """Sees only one spec's schedules (the database keeps every test's specs)."""

    spec: str = ""

    def schedules(self) -> list[Schedule]:
        return [s for s in super().schedules() if s.spec == self.spec]


@dataclass
class Run:
    sl: Slice
    scheduler: ScopedClient
    emitter: FileEmitter
    lineage_dir: Path
    window: tuple[datetime, datetime, timedelta]

    def drain(self, queue: str, user: str) -> int:
        ctx = replace(self.sl.ctx(user, readonly=queue == "inference"), lineage=self.emitter)
        done = 0
        while run_once(ctx, queue):
            done += 1
            assert done <= MAX_JOBS, "worker did not go idle"
        return done

    def events(self) -> list[dict[str, Any]]:
        path = self.lineage_dir / EVENTS_FILE
        return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


@pytest.fixture(params=CASES, ids=lambda c: c.id)
def run(
    request: pytest.FixtureRequest,
    db: Db,
    postgres_container: PostgresContainer,
    features_conns: dict[str, psycopg.Connection[Any]],
    api_client: ApiClientFactory,  # noqa: F811
    tmp_path: Path,
) -> Run:
    case: Case = request.param
    features_conns["super"].execute("TRUNCATE features.observations, features.target_values")
    name = f"e2es_{uuid4().hex[:10]}"
    calendar = f"cal_{uuid4().hex[:8]}" if case.calendar else None
    days = weekdays(FIRST_DAY, LAST_DAY, MARKET_HOLIDAYS)
    for day in days if calendar is not None else ():
        db["api"].execute("INSERT INTO core.calendars (name, day) VALUES (%s, %s)", (calendar, day))
    content = _spec_content(case, name, calendar, DATASETS[SOURCE])
    registered = api_client(("modeler",)).post("/v1/specs", json=content)
    assert registered.status_code == 201, registered.text
    grid = _build_grid(case, days)
    sl = Slice(
        case,
        SOURCE,
        db,
        postgres_container,
        features_conns,
        PostgresFeatureSource(features_conns["reader"]),
        tmp_path,
        name,
        grid,
        last_complete(grid, AT, _delay(case)).start,
        ForecastSpec.model_validate(content),
    )
    key = make_key(db["api"], f"sched-{uuid4().hex[:6]}", ["service"])
    scheduler = ScopedClient("http://testserver", key, http=api_client(None), retries=1)
    scheduler.spec = name
    lineage_dir = tmp_path / "lineage"
    return Run(sl, scheduler, FileEmitter(lineage_dir, NAMESPACE), lineage_dir, WINDOWS[case.id])


def _train_and_promote(run: Run) -> None:
    sl, db = run.sl, run.sl.db
    sl.load(_history(sl, 0))
    chain = create_chain(
        db["api"],
        spec_name=sl.name,
        steps=["backtest", "train"],
        grid=sl.grid,
        data_lag=_delay(sl.case),
        origin=sl.origin,
        purpose="adhoc",
        submitted_by="alice",
        model_version=1,
    )
    assert run.drain("experiment", "exp_role") == 2
    assert sl.states(chain.job_ids) == [("SUCCEEDED", None), ("SUCCEEDED", None)]
    registry = FilesystemRegistry(sl.tmp_path / "reg")
    config, evidence = assemble_evidence(db["api"], registry, sl.name, 1)
    gate = gate_evaluate(config, evidence, approver="approver")
    assert gate.passed, [c for c in gate.checks if c.status != "passed"]
    service.promote(
        db["api"],
        registry,
        sl.name,
        1,
        actor="approver",
        reason="e2e",
        gate=gate,
        on_promoted=promotion_hook(run.emitter),
    )


def _simulate(run: Run) -> tuple[int, int]:
    """Tick the scheduler through the window; returns (created, collapsed) chains."""
    start, end, step = run.window
    state = FireState()
    state.advance((run.sl.name, "tick"), start)
    created = collapsed = 0
    now = start
    while now < end:
        now += step
        report = run_tick(run.scheduler, state, now, step * 2)
        created += report.created
        collapsed += report.collapsed
        assert report.rejected == 0 and not report.unavailable
    return created, collapsed


def test_scheduled_chains_run_to_published_with_complete_lineage(run: Run) -> None:
    sl = run.sl
    _train_and_promote(run)

    created, _ = _simulate(run)
    assert created == EXPECTED_CHAINS[sl.case.id]
    chains = (
        sl.db["super"]
        .execute(
            "SELECT job_ids FROM core.chains WHERE spec_name = %s AND purpose = 'official'",
            (sl.name,),
        )
        .fetchall()
    )
    assert len(chains) == created
    job_ids = [j for (ids,) in chains for j in ids]
    assert run.drain("inference", "inf_role") == created
    assert [s for s, _ in sl.states(tuple(job_ids))] == ["SUCCEEDED"] * created
    published = sl.scalar("SELECT count(*) FROM forecast.published WHERE spec = %s", sl.name)
    assert published == created

    # a replayed window creates nothing new and the workers have nothing to do
    assert _simulate(run) == (0, created)
    assert run.drain("inference", "inf_role") == 0

    events = run.events()
    _assert_every_attempt_has_start_and_a_terminal_event(sl, events)
    _assert_predict_events_name_forecasts_and_the_champion(run, events, job_ids)
    promote = [e for e in events if e["job"]["name"] == f"{sl.name}.promote"]
    assert [e["eventType"] for e in promote] == ["COMPLETE"]
    assert [(i["namespace"], i["name"]) for i in promote[0]["inputs"]] == [
        ("mlflow://mlflow:5000", f"models/{sl.name}/versions/1")
    ]


def _assert_every_attempt_has_start_and_a_terminal_event(
    sl: Slice, events: list[dict[str, Any]]
) -> None:
    by_run: dict[str, list[str]] = {}
    for event in events:
        if event["job"]["name"] != f"{sl.name}.promote":
            by_run.setdefault(event["run"]["runId"], []).append(event["eventType"])
    assert by_run
    for run_id, types in by_run.items():
        assert types[0] == "START", run_id
        assert len(types) == 2 and types[1] in {"COMPLETE", "FAIL", "ABORT"}, (run_id, types)
    attempts = sl.scalar("SELECT count(*) FROM core.runs")
    assert len(by_run) == attempts  # one run id per attempt


def _assert_predict_events_name_forecasts_and_the_champion(
    run: Run, events: list[dict[str, Any]], job_ids: list[Any]
) -> None:
    sl = run.sl
    run_ids = {
        str(r)
        for (r,) in sl.db["super"]
        .execute("SELECT id FROM core.runs WHERE job_id = ANY(%s)", (job_ids,))
        .fetchall()
    }
    done = [
        e
        for e in events
        if e["job"]["name"] == f"{sl.name}.predict" and e["eventType"] == "COMPLETE"
    ]
    assert {e["run"]["runId"] for e in done} == run_ids and len(done) == len(job_ids)
    for event in done:
        assert [(o["namespace"], o["name"]) for o in event["outputs"]] == [FORECASTS]
        inputs = {(i["namespace"], i["name"]) for i in event["inputs"]}
        assert ("mlflow://mlflow:5000", f"models/{sl.name}/versions/1") in inputs
        assert event["run"]["facets"]["modelSelection"]["selection"] == "champion"
        assert event["job"]["namespace"] == NAMESPACE
