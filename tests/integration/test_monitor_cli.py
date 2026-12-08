"""The monitor process: one checks cycle writes the heartbeat; stop and bad config behave."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import psycopg
import pytest

from peyto.monitor import PostgresSink
from peyto.monitor.alerts import PostgresAlertStore, WebhookNotifier
from peyto.monitor.checks.jobs import HeartbeatAgeCheck, QueueAgeCheck
from peyto.monitor.cli import HEARTBEAT_COMPONENT, MonitorLoop, main
from peyto.monitor.rules import RuleEngine, load_monitoring_config

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]


@pytest.fixture
def loop(db: Db, postgres_container: Any) -> MonitorLoop:
    db["super"].execute("TRUNCATE monitoring.heartbeats, monitoring.alerts, monitoring.data_checks")

    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=postgres_container.get_container_host_ip(),
            port=int(postgres_container.get_exposed_port(5432)),
            user="monitor_role",
            dbname="forecast_app",
            autocommit=True,
        )

    config = load_monitoring_config("rules: [{name: queue, check: queue_oldest_pending_s}]")
    sink = PostgresSink(connect)
    engine = RuleEngine(config, PostgresAlertStore(db["monitor"]), WebhookNotifier(), sink)
    return MonitorLoop(connect, engine, [HeartbeatAgeCheck(), QueueAgeCheck()], None, sink)


def _beat(db: Db) -> Any:
    row = (
        db["super"]
        .execute(
            "SELECT at FROM monitoring.heartbeats WHERE component = %s", (HEARTBEAT_COMPONENT,)
        )
        .fetchone()
    )
    return None if row is None else row[0]


def test_a_cycle_records_observations_and_the_monitor_heartbeat(loop: MonitorLoop, db: Db) -> None:
    assert _beat(db) is None
    loop.cycle()
    first = _beat(db)
    assert first is not None
    checks = (
        db["super"]
        .execute("SELECT DISTINCT check_name FROM monitoring.data_checks ORDER BY 1")
        .fetchall()
    )
    assert [c for (c,) in checks] == ["heartbeat_age_s", "queue_oldest_pending_s"]
    loop.cycle()
    assert _beat(db) > first  # upserted, not duplicated


def test_run_cycles_until_stopped(loop: MonitorLoop, db: Db) -> None:
    stop = threading.Event()
    cycles: list[int] = []
    original = loop.cycle

    def counting() -> None:
        original()
        cycles.append(1)
        if len(cycles) == 2:
            stop.set()

    loop.cycle = counting  # type: ignore[method-assign]
    worker = threading.Thread(target=loop.run, args=(stop, 0.01))
    worker.start()
    worker.join(timeout=30)
    assert not worker.is_alive()
    assert len(cycles) == 2
    assert _beat(db) is not None


def test_run_stops_without_a_cycle_when_already_stopped(loop: MonitorLoop, db: Db) -> None:
    stop = threading.Event()
    stop.set()
    loop.run(stop, 60)
    assert _beat(db) is None


def test_bad_config_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("PEYTO_MONITOR_DSN", raising=False)
    config = tmp_path / "monitoring.yaml"
    config.write_text("rules: []\n")
    assert main(["--config", str(config), "--once"]) == 2
    assert "PEYTO_MONITOR_DSN" in capsys.readouterr().err
    assert main(["--config", str(tmp_path / "missing.yaml"), "--once"]) == 2


def test_once_runs_one_cycle_with_the_real_wiring(
    db: Db,
    postgres_container: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    features_conns: Any,
) -> None:
    dsn = (
        f"postgresql://monitor_role@{postgres_container.get_container_host_ip()}:"
        f"{postgres_container.get_exposed_port(5432)}/forecast_app"
    )
    features = (
        f"postgresql://postgres@{postgres_container.get_container_host_ip()}:"
        f"{postgres_container.get_exposed_port(5432)}/peyto_features"
    )
    for key, value in {
        "PEYTO_MONITOR_DSN": dsn,
        "PEYTO_FEATURE_SOURCE": "postgres",
        "PEYTO_FEATURES_DSN": features,
        "PEYTO_REGISTRY": "filesystem",
        "PEYTO_REGISTRY_ROOT": str(tmp_path / "reg"),
        "PEYTO_WORKDIR": str(tmp_path / "work"),
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("PEYTO_MONITOR_API_DSN", raising=False)
    db["super"].execute("TRUNCATE monitoring.heartbeats, monitoring.alerts")
    config = tmp_path / "monitoring.yaml"
    config.write_text(Path("deploy/monitoring.yaml").read_text())
    assert main(["--config", str(config), "--once"]) == 0
    assert _beat(db) is not None
