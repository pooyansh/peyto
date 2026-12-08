"""evaluate handler: matured cells are scored once, as monitor_role, through the sink."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from psycopg.rows import dict_row
from test_worker_handlers import (
    DATASET,
    HORIZON,
    N_SERIES,
    ORIGIN,
    Db,
    Env,
    _history,
    _make_env,
    _predict,
    _trained,
)
from testcontainers.community.postgres import PostgresContainer

from peyto.features import InMemoryFeatureSource, observation_table
from peyto.monitor import PostgresSink
from peyto.worker.loop import run_once

pytestmark = pytest.mark.integration

STEP = timedelta(minutes=10)
ORIGIN_1 = ORIGIN - HORIZON * STEP  # targets ORIGIN-90m .. ORIGIN
ORIGIN_2 = ORIGIN  # targets ORIGIN+10m .. ORIGIN+100m
AS_OF_A = ORIGIN + timedelta(minutes=90)  # matures period ends <= ORIGIN+30m
AS_OF_B = ORIGIN + timedelta(minutes=150)  # matures period ends <= ORIGIN+90m
LOAD_A = AS_OF_A - timedelta(minutes=1)
LOAD_B = AS_OF_B - timedelta(minutes=1)
LAST_ACTUAL_A = ORIGIN + timedelta(minutes=30)
AS_OF_C = ORIGIN + timedelta(minutes=180)  # matures period ends <= ORIGIN+120m: all of origin 2
N_A = (10 + 2) * N_SERIES  # all of origin 1 and the first two targets of origin 2
N_B = 6 * N_SERIES  # origin 2's targets ORIGIN+30m .. ORIGIN+80m


def _y(series: str, ds: datetime) -> float:
    minutes = (ds - ORIGIN).total_seconds() / 60
    return 100.0 + 0.5 * minutes + (7.0 if series == "s1" else 0.0) + (minutes % 20) / 3


def _actuals(start: datetime, end: datetime) -> Any:
    series, ds = [], []
    t = start
    while t <= end:
        for s in (f"s{i}" for i in range(N_SERIES)):
            series.append(s)
            ds.append(t)
        t += STEP
    return observation_table(series, ds, [_y(s, d) for s, d in zip(series, ds, strict=True)])


@pytest.fixture
def env(
    db: Db,
    postgres_container: PostgresContainer,
    tmp_path: Path,
    insert_job: Callable[..., UUID],
) -> Env:
    env = _make_env(db, postgres_container, tmp_path, insert_job)
    _trained(env)
    full = env.features
    older = InMemoryFeatureSource()
    old = _history()
    keep = [d <= ORIGIN_1 for d in old["ds"].to_pylist()]
    older.add(DATASET, old.filter(keep), datetime(2020, 1, 1, tzinfo=ORIGIN.tzinfo))
    env.features = older
    assert env.row(_predict(env, origin=ORIGIN_1))["state"] == "SUCCEEDED"
    env.features = full
    assert env.row(_predict(env, origin=ORIGIN_2))["state"] == "SUCCEEDED"
    # Observations: history up to the newest origin, then actuals as they arrive.
    source = InMemoryFeatureSource()
    source.add(DATASET, _history(), datetime(2020, 1, 1, tzinfo=ORIGIN.tzinfo))
    first_new = ORIGIN + STEP
    source.add(DATASET, _actuals(first_new, LAST_ACTUAL_A), LOAD_A)
    source.add(DATASET, _actuals(LAST_ACTUAL_A + STEP, ORIGIN + HORIZON * STEP), LOAD_B)
    env.features = source
    return env


def _evaluate(env: Env, as_of: datetime, user: str = "monitor_role") -> UUID:
    job_id = env.job(
        kind="evaluate", queue="monitoring", pin_as_of=True, as_of=as_of, model_version=None
    )
    ctx = env.ctx(user)
    ctx = dataclasses.replace(ctx, sink=PostgresSink(ctx.connect))
    assert run_once(ctx, "monitoring")
    return job_id


def _accuracy(env: Env) -> list[dict[str, Any]]:
    with env.db["super"].cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT * FROM monitoring.accuracy WHERE spec = %s"
            " ORDER BY as_of, origin, series_id, ds",
            (env.spec,),
        )
        return cur.fetchall()


def _published(env: Env) -> dict[tuple[str, datetime, datetime], float]:
    cur = env.db["super"].execute(
        "SELECT series_id, origin, ds, yhat FROM forecast.forecasts WHERE spec = %s", (env.spec,)
    )
    return {(s, o, d): yhat for s, o, d, yhat in cur.fetchall()}


def test_evaluate_scores_exactly_the_matured_cells_as_monitor_role(env: Env) -> None:
    job_id = _evaluate(env, AS_OF_A)
    assert env.row(job_id)["state"] == "SUCCEEDED", env.row(job_id)["error"]
    rows = _accuracy(env)
    assert len(rows) == N_A
    forecasts = _published(env)
    truth = env.features.history(DATASET, start=None, end=AS_OF_B, as_of=AS_OF_B)
    cols = [truth[c].to_pylist() for c in ("series_id", "ds", "y")]
    actual = {(s, d): y for s, d, y in zip(*cols, strict=True)}
    for r in rows:
        assert r["ds"] <= ORIGIN + 2 * STEP  # ORIGIN+30m has an actual but is not yet mature
        assert r["as_of"] == AS_OF_A and r["job_id"] == job_id
        yhat = forecasts[(r["series_id"], r["origin"], r["ds"])]
        assert r["yhat"] == pytest.approx(yhat, rel=1e-6)  # published values are float4
        assert r["y"] == pytest.approx(actual[(r["series_id"], r["ds"])], abs=1e-9)
        assert r["abs_err"] == pytest.approx(abs(r["y"] - yhat), rel=1e-6)
    per_origin = {o: sum(1 for r in rows if r["origin"] == o) for o in (ORIGIN_1, ORIGIN_2)}
    assert per_origin == {ORIGIN_1: 10 * N_SERIES, ORIGIN_2: 2 * N_SERIES}


def test_evaluate_manifest_records_cells_origins_and_skill(env: Env) -> None:
    job_id = _evaluate(env, AS_OF_A)
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", job_id)
    assert manifest["scored_cells"] == N_A
    assert manifest["as_of"] == AS_OF_A.isoformat()
    assert manifest["origins"] == [ORIGIN_1.isoformat(), ORIGIN_2.isoformat()]
    assert set(manifest["skill_vs_snaive_by_origin"]) == set(manifest["origins"])
    skills = manifest["skill_vs_snaive_by_origin"]
    assert all(isinstance(v, float) for v in skills.values()), skills


def test_evaluate_rerun_at_the_same_as_of_adds_nothing(env: Env) -> None:
    _evaluate(env, AS_OF_A)
    second = _evaluate(env, AS_OF_A)
    assert len(_accuracy(env)) == N_A
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", second)
    assert manifest["scored_cells"] == 0


def test_evaluate_at_a_later_as_of_adds_only_the_newly_matured_cells(env: Env) -> None:
    _evaluate(env, AS_OF_A)
    job_id = _evaluate(env, AS_OF_B)
    rows = _accuracy(env)
    assert len(rows) == N_A + N_B
    new = [r for r in rows if r["as_of"] == AS_OF_B]
    assert len(new) == N_B
    assert all(r["origin"] == ORIGIN_2 and r["ds"] > ORIGIN + 2 * STEP for r in new)
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", job_id)
    assert manifest["scored_cells"] == N_B


def test_evaluate_with_nothing_matured_succeeds_with_zero_cells(env: Env) -> None:
    job_id = _evaluate(env, ORIGIN - timedelta(days=30))
    assert env.row(job_id)["state"] == "SUCCEEDED"
    manifest = env.scalar("SELECT manifest FROM core.runs WHERE job_id = %s", job_id)
    assert manifest["scored_cells"] == 0
    assert _accuracy(env) == []


def test_evaluate_ignores_origins_after_the_jobs_origin(env: Env) -> None:
    job_id = env.job(
        kind="evaluate", queue="monitoring", pin_as_of=True, as_of=AS_OF_B, origin=ORIGIN_1
    )
    ctx = env.ctx("monitor_role")
    assert run_once(dataclasses.replace(ctx, sink=PostgresSink(ctx.connect)), "monitoring")
    assert env.row(job_id)["state"] == "SUCCEEDED"
    assert {r["origin"] for r in _accuracy(env)} == {ORIGIN_1}


def test_evaluate_without_a_sink_fails_with_a_message(env: Env) -> None:
    job_id = env.job(kind="evaluate", queue="monitoring", pin_as_of=True, as_of=AS_OF_A)
    assert env.run("monitoring", "monitor_role")
    row = env.row(job_id)
    assert row["state"] == "FAILED"
    assert "sink" in row["error"]


def _origin_skill(env: Env) -> dict[tuple[datetime, datetime], dict[str, Any]]:
    """Rows of monitoring.origin_skill by (origin, as_of)."""
    with env.db["super"].cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM monitoring.origin_skill WHERE spec = %s", (env.spec,))
        return {(r["origin"], r["as_of"]): r for r in cur.fetchall()}


def test_evaluate_records_per_origin_skill_and_how_much_of_the_origin_has_matured(env: Env) -> None:
    job_id = _evaluate(env, AS_OF_A)
    rows = _origin_skill(env)
    first, second = rows[(ORIGIN_1, AS_OF_A)], rows[(ORIGIN_2, AS_OF_A)]
    assert (first["matured_cells"], first["total_cells"]) == (10 * N_SERIES, 10 * N_SERIES)
    assert first["fully_matured"] and first["model_version"] == 1 and first["job_id"] == job_id
    assert isinstance(first["skill"], float)
    assert (second["matured_cells"], second["total_cells"]) == (2 * N_SERIES, 10 * N_SERIES)
    assert not second["fully_matured"]

    _evaluate(env, AS_OF_C)
    later = _origin_skill(env)[(ORIGIN_2, AS_OF_C)]
    assert later["fully_matured"] and later["matured_cells"] == 10 * N_SERIES


def test_evaluate_only_scores_and_benchmarks_origins_that_are_not_fully_scored(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from peyto.worker.handlers import evaluate

    benchmarked: list[list[datetime]] = []
    real = evaluate._benchmark_table

    def spy(spec: Any, grid: Any, ctx: Any, history: Any, origins: Any, as_of: Any) -> Any:
        benchmarked.append(list(origins))
        return real(spec, grid, ctx, history, origins, as_of)

    monkeypatch.setattr(evaluate, "_benchmark_table", spy)
    _evaluate(env, AS_OF_A)
    _evaluate(env, AS_OF_B)
    assert benchmarked == [[ORIGIN_1, ORIGIN_2], [ORIGIN_2]]  # origin 1 matured fully at A
    _evaluate(env, AS_OF_C)
    _evaluate(env, AS_OF_C + timedelta(hours=1))  # everything is fully scored by now
    assert benchmarked == [[ORIGIN_1, ORIGIN_2], [ORIGIN_2], [ORIGIN_2]]
