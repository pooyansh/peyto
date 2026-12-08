"""Online freshness (core.runs manifests) and skew (Feast online vs offline), as monitor_role."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from api_job_support import spec_content
from feast import FeatureStore

from peyto.features.feast import FeastFeatureSource
from peyto.features.online import FeastOnlineSource
from peyto.features.port import observation_table
from peyto.features.postgres import load_feast_observations
from peyto.monitor import PostgresSink
from peyto.monitor.alerts import InMemoryAlertStore, WebhookNotifier
from peyto.monitor.checks.base import LoadedSpec, Observation
from peyto.monitor.checks.freshness import online_freshness
from peyto.monitor.checks.skew import online_skew
from peyto.monitor.rules import MonitoringConfig, RuleEngine
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, build_grid

pytestmark = pytest.mark.integration

Conns = dict[str, psycopg.Connection[Any]]
DATASET = "target_values"
WINDOW = 6
NOW = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)


def _spec(name: str = "fresh_spec", staleness: str | None = None) -> ForecastSpec:
    content = spec_content(name)
    content["data"]["target"]["feature_view"] = DATASET
    content["data"]["features"]["history_window"] = WINDOW
    if staleness:
        content["monitoring"]["online_staleness"] = staleness
    return ForecastSpec.model_validate(content)


def _grid() -> TimeGrid:
    return build_grid({"kind": "fixed", "every": "10m"}, "UTC")


def _ls(spec: ForecastSpec) -> LoadedSpec:
    return LoadedSpec(spec, _grid(), 1)


def _record(sink: PostgresSink, obs: Observation, as_of: datetime) -> None:
    """Write ``obs`` to monitoring.data_checks the way the monitor does: through the engine."""
    engine = RuleEngine(
        MonitoringConfig(), InMemoryAlertStore(), WebhookNotifier(), sink, lambda: as_of
    )
    engine.evaluate([obs])


def _connect(container: Any) -> Callable[[], psycopg.Connection[Any]]:
    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=container.get_container_host_ip(),
            port=int(container.get_exposed_port(5432)),
            user="monitor_role",
            dbname="forecast_app",
            autocommit=True,
        )

    return connect


@pytest.fixture
def monitor(db: Conns, postgres_container: Any) -> Iterator[psycopg.Connection[Any]]:
    db["super"].execute("TRUNCATE monitoring.data_checks")
    conn = _connect(postgres_container)()
    yield conn
    conn.close()


@pytest.fixture
def sink(monitor: psycopg.Connection[Any], postgres_container: Any) -> PostgresSink:
    return PostgresSink(_connect(postgres_container))


def _materialize_run(
    db: Conns,
    insert_job: Callable[..., Any],
    materialized_to: datetime | None,
    *,
    state: str = "SUCCEEDED",
    outcome: str = "SUCCEEDED",
) -> None:
    job = insert_job(db["api"], kind="materialize", queue="monitoring", spec_name=None, state=state)
    manifest = {} if materialized_to is None else {"materialized_to": materialized_to.isoformat()}
    db["super"].execute(
        "INSERT INTO core.runs (job_id, attempt, worker_id, as_of, outcome, manifest)"
        " VALUES (%s, 1, 'w', %s, %s, %s)",
        (job, materialized_to or NOW, outcome, json.dumps(manifest)),
    )


def test_never_materialized_is_breached(db: Conns, monitor: psycopg.Connection[Any]) -> None:
    (obs,) = online_freshness(monitor, [_ls(_spec())], NOW)
    assert (obs.check, obs.key, obs.value, obs.breached) == (
        "online_freshness",
        "fresh_spec",
        None,
        True,
    )
    assert obs.details["never"] is True


def test_a_fresh_materialize_is_not_breached_and_a_stale_one_is(
    db: Conns,
    insert_job: Callable[..., Any],
    monitor: psycopg.Connection[Any],
    sink: PostgresSink,
) -> None:
    _materialize_run(db, insert_job, NOW - timedelta(minutes=15))  # limit: 2 x 10m grid
    (fresh,) = online_freshness(monitor, [_ls(_spec())], NOW)
    assert fresh.value == 15 * 60
    assert not fresh.breached

    (stale,) = online_freshness(monitor, [_ls(_spec())], NOW + timedelta(minutes=10))
    assert stale.value == 25 * 60
    assert stale.breached
    _record(sink, stale, NOW)
    row = (
        db["super"]
        .execute("SELECT spec, check_name, key, value, details FROM monitoring.data_checks")
        .fetchone()
    )
    assert row is not None
    assert row[:4] == ("fresh_spec", "online_freshness", "fresh_spec", 25 * 60)
    assert row[4]["limit_s"] == 20 * 60


def test_the_newest_succeeded_materialize_counts_and_failures_are_ignored(
    db: Conns, insert_job: Callable[..., Any], monitor: psycopg.Connection[Any]
) -> None:
    _materialize_run(db, insert_job, NOW - timedelta(hours=3))
    _materialize_run(db, insert_job, NOW - timedelta(minutes=5))
    _materialize_run(db, insert_job, NOW - timedelta(minutes=1), state="FAILED", outcome="FAILED")
    (obs,) = online_freshness(monitor, [_ls(_spec())], NOW)
    assert obs.value == 5 * 60


def test_an_explicit_limit_overrides_the_period_default(
    db: Conns, insert_job: Callable[..., Any], monitor: psycopg.Connection[Any]
) -> None:
    _materialize_run(db, insert_job, NOW - timedelta(hours=2))
    default, wide = online_freshness(monitor, [_ls(_spec("a")), _ls(_spec("b", "3h"))], NOW)
    assert default.breached
    assert not wide.breached
    assert wide.details["limit_s"] == 3 * 3600


# --- skew ---------------------------------------------------------------------------------

SERIES = ("a", "b", "c")
COUNT = 10


@pytest.fixture(autouse=True)
def _clean(features_conns: Conns, feast_store: FeatureStore) -> None:
    features_conns["super"].execute(
        "TRUNCATE features.target_values, features.target_recent, online.peyto_target_recent"
    )


def _loaded(
    features_conns: Conns, feast_source_for: Callable[..., FeastFeatureSource]
) -> tuple[FeastFeatureSource, datetime, datetime]:
    first = datetime(2026, 3, 2, tzinfo=UTC)
    starts = [first + timedelta(minutes=10 * i) for i in range(COUNT)]
    for k, sid in enumerate(SERIES):
        ys = [100.0 * k + i for i in range(COUNT)]
        ys[COUNT - 3] = math.nan if k == 0 else ys[COUNT - 3]
        load_feast_observations(
            features_conns["loader"],
            observation_table([sid] * COUNT, starts, ys),
            datetime.now(UTC) - timedelta(minutes=30),
        )
    source = feast_source_for("feast_worker")
    as_of = datetime.now(UTC)
    source.materialize(as_of, windows={DATASET: WINDOW})
    return source, starts[-1], as_of


def test_skew_is_absent_right_after_materialize_even_with_a_nan(
    features_conns: Conns,
    feast_source_for: Callable[..., FeastFeatureSource],
    feast_store: FeatureStore,
    sink: PostgresSink,
    db: Conns,
) -> None:
    offline, _, as_of = _loaded(features_conns, feast_source_for)
    obs = online_skew(
        FeastOnlineSource(feast_store), offline, _spec(), _grid(), as_of, 10, random.Random(1)
    )
    assert obs.details["sampled"] == len(SERIES)
    assert (obs.value, obs.breached) == (0.0, False)
    _record(sink, obs, as_of)
    row = db["super"].execute("SELECT check_name, value FROM monitoring.data_checks").fetchone()
    assert row == ("online_skew", 0.0)


def test_an_offline_correction_loaded_after_the_window_shows_as_skew_at_a_newer_as_of(
    features_conns: Conns,
    feast_source_for: Callable[..., FeastFeatureSource],
    feast_store: FeatureStore,
) -> None:
    offline, origin, as_of = _loaded(features_conns, feast_source_for)
    load_feast_observations(
        features_conns["loader"],
        observation_table(["b"], [origin - timedelta(minutes=10)], [-5.0]),
        datetime.now(UTC),
    )
    online = FeastOnlineSource(feast_store)
    spec, grid = _spec(), _grid()
    newer = datetime.now(UTC) + timedelta(minutes=1)

    assert not online_skew(online, offline, spec, grid, as_of, 10, random.Random(1)).breached
    later = online_skew(online, offline, spec, grid, newer, 10, random.Random(1))
    assert later.breached
    assert later.details["mismatches"] == [
        {"series": "b", "ds": (origin - timedelta(minutes=10)).isoformat()}
    ]
