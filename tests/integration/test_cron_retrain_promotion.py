"""I-27: a cron retrain goes through the same safe auto-promotion path as a decay retrain."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from api_fixtures import ApiClientFactory, api_client, api_dsn, api_settings  # noqa: F401
from api_job_support import AT, spec_content
from test_monitor_decay import (  # noqa: F401
    _cycle,
    _decay,
    _finish_retrain,
    _promotions,
    _retrains,
    _stub_gate,
    api_connect,
)
from test_promotion import FakeRegistry

from peyto.monitor.decay import AUTO_APPROVER

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
INSTANT = datetime(2026, 12, 7, 2, 0, tzinfo=UTC)


@pytest.fixture
def cron_retrain(api_client: ApiClientFactory, db: Db) -> Any:
    db["super"].execute("TRUNCATE monitoring.retrains, core.promotions")

    def make(promotion: str | None) -> tuple[str, dict[str, Any]]:
        name = f"cron_{uuid4().hex[:8]}"
        rule: dict[str, Any] = {"name": "nightly", "strategy": "full", "cron": "0 2 * * *"}
        if promotion is not None:
            rule["promotion"] = promotion
        content = spec_content(name)
        content["retrain"] = [rule]
        assert api_client(("modeler",)).post("/v1/specs", json=content).status_code == 201
        body = {
            "spec": name,
            "steps": ["backtest", "train"],
            "scheduled_at": INSTANT.isoformat(),
            "retrain": {"rule": "nightly", "strategy": "full", "promotion": promotion or "auto"},
        }
        resp = api_client(("service",)).post("/v1/chains", json=body)
        assert resp.status_code == 201, resp.text
        return name, body

    return make


def _promote_cycle(db: Db, connect: Any, registry: FakeRegistry) -> None:
    from peyto.monitor.checks.base import stored_specs

    _finish_retrain(db, 7)
    decay = _decay(connect, registry)
    decay.run_cycle(db["monitor"], AT, [s for s in stored_specs(db["monitor"])])


def test_a_cron_retrain_chain_records_a_triggered_cron_ledger_row(
    cron_retrain: Any, db: Db
) -> None:
    spec, _ = cron_retrain(None)
    [row] = (
        db["super"]
        .execute(
            "SELECT spec, rule, last_origin, state, trigger, chain_id IS NOT NULL, strategy"
            " FROM monitoring.retrains"
        )
        .fetchall()
    )
    assert row == (spec, "nightly", INSTANT, "triggered", "cron", True, "full")


def test_a_repeated_post_does_not_add_a_second_row(
    cron_retrain: Any,
    db: Db,
    api_client: ApiClientFactory,
) -> None:
    _, body = cron_retrain(None)
    again = api_client(("service",)).post("/v1/chains", json=body)
    assert again.status_code == 200
    [(count,)] = db["super"].execute("SELECT count(*) FROM monitoring.retrains").fetchall()
    assert count == 1


def test_a_cron_retrain_with_promotion_auto_is_promoted_by_the_monitor_as_system_auto(
    cron_retrain: Any,
    db: Db,
    api_connect: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    approvers = _stub_gate(monkeypatch, passes=True)
    cron_retrain("auto")
    registry = FakeRegistry(versions=7)
    registry.aliases["champion"] = 1
    _promote_cycle(db, api_connect, registry)

    assert registry.aliases == {"champion": 7, "previous_champion": 1}
    assert _promotions(db) == [(AUTO_APPROVER, 7, "promote", "DONE", AUTO_APPROVER)]
    assert approvers == [AUTO_APPROVER]
    assert [(r["rule"], r["state"]) for r in _retrains(db)] == [("nightly", "promoted")]


def test_a_cron_retrain_whose_gate_fails_stays_a_challenger(
    cron_retrain: Any,
    db: Db,
    api_connect: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_gate(monkeypatch, passes=False)
    cron_retrain("auto")
    registry = FakeRegistry(versions=7)
    registry.aliases["champion"] = 1
    _promote_cycle(db, api_connect, registry)
    assert registry.aliases == {"champion": 1} and _promotions(db) == []
    assert [r["state"] for r in _retrains(db)] == ["gate_failed"]


def test_a_cron_retrain_with_promotion_approve_is_not_promoted(
    cron_retrain: Any,
    db: Db,
    api_connect: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    approvers = _stub_gate(monkeypatch, passes=True)
    cron_retrain("approve")
    registry = FakeRegistry(versions=7)
    registry.aliases["champion"] = 1
    _promote_cycle(db, api_connect, registry)
    assert registry.aliases == {"champion": 1} and _promotions(db) == [] and approvers == []
    assert [r["state"] for r in _retrains(db)] == ["skipped_disabled"]


def test_the_audit_reason_of_a_cron_retrain_promotion_says_cron(
    cron_retrain: Any, db: Db, api_connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_gate(monkeypatch, passes=True)
    cron_retrain("auto")
    registry = FakeRegistry(versions=7)
    registry.aliases["champion"] = 1
    _promote_cycle(db, api_connect, registry)
    reason = db["super"].execute("SELECT reason FROM core.promotions").fetchone()
    assert reason == ("auto-promotion after cron retrain nightly",)


def test_a_superseded_cron_row_is_never_auto_promoted(
    api_client: ApiClientFactory,
    db: Db,
    api_connect: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_gate(monkeypatch, passes=True)
    db["super"].execute("TRUNCATE monitoring.retrains, core.promotions")
    name = f"cron_{uuid4().hex[:8]}"
    content = spec_content(name)
    content["retrain"] = [
        {"name": "nightly", "strategy": "full", "cron": "0 2 * * *"},
        {"name": "weekly", "strategy": "full", "cron": "0 3 * * 1"},
    ]
    assert api_client(("modeler",)).post("/v1/specs", json=content).status_code == 201
    service = api_client(("service",))
    for rule, hour in (("nightly", 2), ("weekly", 3)):
        at = INSTANT.replace(hour=hour)
        body = {
            "spec": name,
            "steps": ["backtest", "train"],
            "scheduled_at": at.isoformat(),
            "retrain": {"rule": rule},
        }
        service.post("/v1/chains", json=body)  # the second is 409: superseded in flight
    registry = FakeRegistry(versions=7)
    registry.aliases["champion"] = 1
    _promote_cycle(db, api_connect, registry)
    states = {r["rule"]: r["state"] for r in _retrains(db)}
    assert states == {"nightly": "promoted", "weekly": "superseded"}
