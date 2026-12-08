"""monitoring schema: grants, PostgresSink, accuracy_summary."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pyarrow as pa
import pytest
from psycopg import errors

from peyto.metrics import mae, wape
from peyto.monitor import ACCURACY_COLUMNS, DataCheck, PostgresSink

pytestmark = pytest.mark.integration

ORIGIN = datetime(2026, 1, 5, tzinfo=UTC)
AS_OF = datetime(2026, 1, 8, tzinfo=UTC)
JOB = uuid.uuid4()
Conns = dict[str, psycopg.Connection[Any]]


def _rows(as_of: datetime = AS_OF, *, spec: str = "s", version: int = 1) -> pa.Table:
    ys = [10.0, 20.0, 30.0, 40.0]
    yhats = [12.0, 18.0, 33.0, 30.0]
    return pa.table(
        {
            "spec": [spec] * 4,
            "origin": [ORIGIN] * 4,
            "model_version": [version] * 4,
            "series_id": ["a", "a", "b", "b"],
            "ds": [ORIGIN + timedelta(days=1 + i % 2) for i in range(4)],
            "h": [1, 2, 1, 2],
            "y": ys,
            "yhat": yhats,
            "abs_err": [abs(y - p) for y, p in zip(ys, yhats, strict=True)],
            "as_of": [as_of] * 4,
            "job_id": [str(JOB)] * 4,
        }
    ).select(list(ACCURACY_COLUMNS))


def _monitor_connect(container: Any) -> Callable[[], psycopg.Connection[Any]]:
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
def sink(db: Conns, postgres_container: Any) -> PostgresSink:
    db["super"].execute(
        "TRUNCATE monitoring.accuracy, monitoring.data_checks,"
        " monitoring.alerts, monitoring.heartbeats"
    )
    return PostgresSink(_monitor_connect(postgres_container))


def _count(conn: psycopg.Connection[Any]) -> int:
    row = conn.execute("SELECT count(*) FROM monitoring.accuracy").fetchone()
    assert row is not None
    return int(row[0])


def test_write_accuracy_is_idempotent_at_same_as_of(sink: PostgresSink, db: Conns) -> None:
    assert sink.write_accuracy(_rows()) == 4
    assert sink.write_accuracy(_rows()) == 0
    assert _count(db["super"]) == 4


def test_later_as_of_adds_rows(sink: PostgresSink, db: Conns) -> None:
    sink.write_accuracy(_rows())
    assert sink.write_accuracy(_rows(AS_OF + timedelta(days=1))) == 4
    assert _count(db["super"]) == 8


def test_small_batches_write_everything(
    db: Conns, postgres_container: Any, sink: PostgresSink
) -> None:
    small = PostgresSink(_monitor_connect(postgres_container), batch_rows=3)
    assert small.write_accuracy(_rows()) == 4
    assert _count(db["super"]) == 4


def test_missing_column_raises(sink: PostgresSink) -> None:
    with pytest.raises(ValueError, match="job_id"):
        sink.write_accuracy(_rows().drop_columns(["job_id"]))


def test_heartbeat_upserts(sink: PostgresSink, db: Conns) -> None:
    sink.heartbeat("monitor", {"cycle": 1})
    sink.heartbeat("monitor", {"cycle": 2})
    rows = db["super"].execute("SELECT component, details FROM monitoring.heartbeats").fetchall()
    assert rows == [("monitor", {"cycle": 2})]


def test_data_check_written(sink: PostgresSink, db: Conns) -> None:
    sink.write_data_checks(
        [
            DataCheck("s", "freshness", AS_OF, key="a", value=1.5, details={"x": 1}),
            DataCheck("s", "freshness", AS_OF, key="b"),
        ]
    )
    rows = (
        db["super"]
        .execute("SELECT spec, check_name, key, value, details FROM monitoring.data_checks")
        .fetchall()
    )
    assert rows == [("s", "freshness", "a", 1.5, {"x": 1}), ("s", "freshness", "b", None, {})]


def test_a_reusing_sink_writes_checks_and_heartbeat_on_one_connection(
    sink: PostgresSink, db: Conns, postgres_container: Any
) -> None:
    opened: list[psycopg.Connection[Any]] = []
    connect = _monitor_connect(postgres_container)

    def counting() -> psycopg.Connection[Any]:
        opened.append(connect())
        return opened[-1]

    reusing = PostgresSink(counting, reuse_connection=True)
    try:
        for cycle in range(3):
            reusing.write_data_checks([DataCheck("s", "c", AS_OF, key=str(cycle))])
            reusing.heartbeat("monitor", {"cycle": cycle})
    finally:
        reusing.close()
    assert len(opened) == 1
    count = db["super"].execute("SELECT count(*) FROM monitoring.data_checks").fetchone()
    assert count == (3,)


def test_accuracy_summary_matches_metrics(sink: PostgresSink, db: Conns) -> None:
    table = _rows()
    sink.write_accuracy(table)
    sink.write_accuracy(_rows(AS_OF + timedelta(days=1)))  # re-score must not double count
    y = table["y"].to_pylist()
    p = table["yhat"].to_pylist()
    rows = (
        db["super"]
        .execute(
            "SELECT grain, h, n, wape, mae, bias FROM monitoring.accuracy_summary ORDER BY grain, h"
        )
        .fetchall()
    )
    by_origin = next(r for r in rows if r[0] == "origin")
    assert by_origin[2] == 4
    assert by_origin[3] == pytest.approx(wape(y, p), abs=1e-9)
    assert by_origin[4] == pytest.approx(mae(y, p), abs=1e-9)
    assert by_origin[5] == pytest.approx(
        sum(b - a for a, b in zip(y, p, strict=True)) / 4, abs=1e-9
    )
    h1 = next(r for r in rows if r[0] == "h" and r[1] == 1)
    assert h1[2] == 2
    assert h1[3] == pytest.approx(wape([10.0, 30.0], [12.0, 33.0]), abs=1e-9)


def test_monitor_role_grants(sink: PostgresSink, db: Conns) -> None:
    sink.write_accuracy(_rows())
    mon = db["monitor"]
    with pytest.raises(errors.InsufficientPrivilege):
        mon.execute("UPDATE monitoring.accuracy SET y = 0")
    with pytest.raises(errors.InsufficientPrivilege):
        mon.execute("DELETE FROM monitoring.accuracy")
    with pytest.raises(errors.InsufficientPrivilege):
        mon.execute("UPDATE monitoring.data_checks SET value = 0")
    with pytest.raises(errors.InsufficientPrivilege):
        mon.execute("DELETE FROM core.runs")
    with pytest.raises(errors.InsufficientPrivilege):
        mon.execute("UPDATE core.jobs SET attempts = attempts")
    for table in ("forecast.forecasts", "forecast.published", "core.specs", "core.calendars"):
        mon.execute(f"SELECT count(*) FROM {table}")
    now = datetime.now(UTC)
    mon.execute(
        "INSERT INTO monitoring.alerts (rule, key, state, first_seen, last_seen)"
        " VALUES ('r', 'k', 'open', %s, %s)",
        (now, now),
    )
    mon.execute("UPDATE monitoring.alerts SET state='resolved', resolved_at=%s", (now,))
    with pytest.raises(errors.UniqueViolation):
        for _ in range(2):
            mon.execute(
                "INSERT INTO monitoring.alerts (rule, key, state, first_seen, last_seen)"
                " VALUES ('r', 'k', 'open', %s, %s)",
                (now, now),
            )


@pytest.mark.parametrize("role", ["api", "console"])
def test_readers_are_read_only(sink: PostgresSink, db: Conns, role: str) -> None:
    sink.write_accuracy(_rows())
    conn = db[role]
    assert conn.execute("SELECT count(*) FROM monitoring.accuracy_summary").fetchone() is not None
    conn.execute("SELECT count(*) FROM monitoring.alerts")
    with pytest.raises(errors.InsufficientPrivilege):
        conn.execute("DELETE FROM monitoring.accuracy")
    with pytest.raises(errors.InsufficientPrivilege):
        conn.execute("INSERT INTO monitoring.heartbeats (component, at) VALUES ('x', now())")
