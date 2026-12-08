"""Decay-triggered retrain (RET-1, RET-5) and auto-promotion, against real Postgres."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from typing import Any

import psycopg
import pytest
from api_job_support import AT, spec_content
from test_promotion import FakeRegistry

from peyto.monitor import decay as decay_module
from peyto.monitor.decay import (
    AUTO_APPROVER,
    MAX_ATTEMPTS,
    DecayRetrain,
    auto_promotion_enabled,
)
from peyto.plugins.discovery import discover_plugins
from peyto.promotion import service
from peyto.promotion.evidence import GateSetupError
from peyto.promotion.gate import Check, GateResult
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
STEP = timedelta(minutes=10)
FIRST = AT - timedelta(hours=3)
SPEC = "decay_spec"
FULL = {"name": "full-on-decay", "strategy": "full", "on": {"skill_below": 0.0, "for_origins": 3}}
INC = {
    "name": "inc-on-decay",
    "strategy": "incremental",
    "on": {"skill_below": 0.0, "for_origins": 3},
    "budget": {"epochs": 2},
    "promotion": "approve",
}


def _origin(i: int) -> datetime:
    return FIRST + i * STEP


@pytest.fixture
def clean(db: Db) -> Iterator[Db]:
    db["super"].execute(
        "TRUNCATE core.spec_versions, core.specs, core.calendars, core.promotions,"
        " monitoring.data_checks, monitoring.origin_skill, monitoring.retrains CASCADE"
    )
    yield db


def _register(db: Db, *rules: dict[str, Any]) -> None:
    content = spec_content(SPEC)
    content["retrain"] = list(rules)
    SpecStore().register(
        db["api"],
        ForecastSpec.model_validate(content),
        submitted_by="alice",
        plugins=discover_plugins(),
        at=AT,
    )


def _evaluated(
    db: Db,
    skills: dict[int, float | None],
    *,
    as_of: datetime = AT,
    version: int = 1,
    matured: bool = True,
) -> None:
    """What an evaluate run at ``as_of`` records for origins ``_origin(i)`` of ``version``."""
    for i, skill in skills.items():
        db["super"].execute(
            "INSERT INTO monitoring.origin_skill (spec, origin, model_version, as_of, skill,"
            " matured_cells, total_cells, fully_matured, job_id)"
            " VALUES (%s, %s, %s, %s, %s, %s, 10, %s, gen_random_uuid())",
            (SPEC, _origin(i), version, as_of, skill, 10 if matured else 4, matured),
        )


@pytest.fixture
def api_connect(postgres_container: Any) -> Iterator[Callable[[], psycopg.Connection[Any]]]:
    opened: list[psycopg.Connection[Any]] = []

    def connect() -> psycopg.Connection[Any]:
        conn = psycopg.connect(
            host=postgres_container.get_container_host_ip(),
            port=int(postgres_container.get_exposed_port(5432)),
            user="api_role",
            dbname="forecast_app",
            autocommit=True,
        )
        opened.append(conn)
        return conn

    yield connect
    for conn in opened:
        conn.close()


def _decay(
    connect: Callable[[], psycopg.Connection[Any]],
    registry: FakeRegistry | None = None,
    *,
    auto: bool = True,
) -> DecayRetrain:
    if registry is None:
        registry = FakeRegistry(versions=1)
        registry.aliases["champion"] = 1
    return DecayRetrain(connect, registry, auto_promotion=auto)


def _retrains(db: Db) -> list[dict[str, Any]]:
    cur = db["super"].execute(
        "SELECT rule, last_origin, state, attempts, last_error, reason, chain_id IS NOT NULL,"
        " promotion_audit_id FROM monitoring.retrains ORDER BY created_at, rule, last_origin"
    )
    return [
        {
            "rule": r,
            "last_origin": o,
            "state": st,
            "attempts": a,
            "error": e,
            "reason": rs,
            "chain": c,
            "audit": au,
        }
        for r, o, st, a, e, rs, c, au in cur.fetchall()
    ]


def _states(db: Db) -> list[tuple[str, str]]:
    return [(r["rule"], r["state"]) for r in _retrains(db)]


def _chains(db: Db) -> list[tuple[Any, ...]]:
    return (
        db["super"]
        .execute(
            "SELECT idempotency_key, steps, purpose, submitted_by FROM core.chains"
            " ORDER BY created_at"
        )
        .fetchall()
    )


def _jobs(db: Db, kind: str) -> list[dict[str, Any]]:
    rows = (
        db["super"]
        .execute(
            "SELECT payload, spec_version, purpose, queue, model_version FROM core.jobs"
            " WHERE kind = %s AND idempotency_key LIKE 'retrain:%%' ORDER BY created_at",
            (kind,),
        )
        .fetchall()
    )
    return [
        {"payload": p, "spec_version": v, "purpose": pu, "queue": q, "model_version": m}
        for p, v, pu, q, m in rows
    ]


def test_decay_fires_only_after_n_consecutive_bad_origins(clean: Db, api_connect: Any) -> None:
    _register(clean, FULL)
    decay = _decay(api_connect)
    _evaluated(clean, {0: -0.2, 1: -0.1})
    decay.run_cycle(clean["monitor"], AT)
    assert _chains(clean) == []  # only two evaluated origins

    _evaluated(clean, {2: 0.3})  # the newest origin is fine
    decay.run_cycle(clean["monitor"], AT)
    assert _chains(clean) == []

    # A later run re-scores origin 2 as bad; origin 3 has no skill, which never counts as bad.
    _evaluated(clean, {2: -0.5, 3: None}, as_of=AT + timedelta(seconds=30))
    decay.run_cycle(clean["monitor"], AT)
    assert _chains(clean) == []

    _evaluated(clean, {3: -0.4}, as_of=AT + timedelta(minutes=1))
    decay.run_cycle(clean["monitor"], AT)
    [(key, steps, purpose, submitted_by)] = _chains(clean)
    assert key == f"retrain:{SPEC}:full-on-decay:{_origin(3).isoformat()}"
    assert (steps, purpose, submitted_by) == (["backtest", "train"], "adhoc", "system:decay")


def test_origins_forecast_by_a_replaced_champion_do_not_count(clean: Db, api_connect: Any) -> None:
    _register(clean, FULL)
    registry = FakeRegistry(versions=2)
    registry.aliases["champion"] = 2  # v1 was promoted over since its origins were scored
    decay = _decay(api_connect, registry)
    _evaluated(clean, {0: -0.2, 1: -0.1, 2: -0.3}, version=1)
    decay.run_cycle(clean["monitor"], AT)
    assert _chains(clean) == []

    _evaluated(clean, {3: -0.4, 4: -0.4}, version=2)  # two origins of the new champion: not enough
    decay.run_cycle(clean["monitor"], AT)
    assert _chains(clean) == []

    _evaluated(clean, {5: -0.4}, version=2)
    decay.run_cycle(clean["monitor"], AT)
    assert len(_chains(clean)) == 1


def test_partially_matured_origins_do_not_count(clean: Db, api_connect: Any) -> None:
    _register(clean, FULL)
    decay = _decay(api_connect)
    _evaluated(clean, {0: -0.2, 1: -0.1})
    _evaluated(clean, {2: -0.3}, matured=False)  # only some horizons of origin 2 have actuals
    decay.run_cycle(clean["monitor"], AT)
    assert _chains(clean) == []

    _evaluated(clean, {2: -0.3}, as_of=AT + timedelta(hours=1))  # now every horizon has matured
    decay.run_cycle(clean["monitor"], AT)
    assert len(_chains(clean)) == 1


def test_the_chain_carries_the_rule_payload_and_the_train_waits_on_the_backtest(
    clean: Db, api_connect: Any
) -> None:
    window_rule = {**FULL, "window": "90d", "promotion": "approve"}
    _register(clean, window_rule)
    _evaluated(clean, {0: -0.2, 1: -0.1, 2: -0.3})
    _decay(api_connect).run_cycle(clean["monitor"], AT)

    [backtest] = _jobs(clean, "backtest")
    [train] = _jobs(clean, "train")
    assert train["payload"] == {
        "retrain": True,
        "trigger": "decay",
        "rule": "full-on-decay",
        "last_origin": _origin(2).isoformat(),
        "strategy": "full",
        "promotion": "approve",
        "window": "90d",
    }
    assert backtest["payload"] == train["payload"]  # the evidence describes the trained model
    assert (train["queue"], train["purpose"], train["model_version"]) == (
        "experiment",
        "adhoc",
        None,
    )
    assert train["spec_version"] == 1
    [(deps_ok,)] = (
        clean["super"]
        .execute(
            "SELECT t.depends_on = ARRAY[b.id] FROM core.jobs t, core.jobs b"
            " WHERE t.kind = 'train' AND b.kind = 'backtest'"
        )
        .fetchall()
    )
    assert deps_ok
    [row] = _retrains(clean)
    assert (row["rule"], row["state"], row["chain"]) == ("full-on-decay", "triggered", True)
    assert row["last_origin"] == _origin(2)


def test_incremental_rule_payload_has_its_budget(clean: Db, api_connect: Any) -> None:
    _register(clean, INC)
    _evaluated(clean, {0: -0.2, 1: -0.1, 2: -0.3})
    _decay(api_connect).run_cycle(clean["monitor"], AT)
    [train] = _jobs(clean, "train")
    assert train["payload"]["strategy"] == "incremental"
    assert train["payload"]["budget"] == {"epochs": 2}
    assert "window" not in train["payload"]


def test_a_rule_fires_once_per_last_origin(clean: Db, api_connect: Any) -> None:
    _register(clean, FULL)
    decay = _decay(api_connect)
    _evaluated(clean, {0: -0.2, 1: -0.1, 2: -0.3})
    for _ in range(3):
        decay.run_cycle(clean["monitor"], AT)
    assert len(_chains(clean)) == 1

    clean["super"].execute("UPDATE core.jobs SET state = 'SUCCEEDED' WHERE kind <> 'evaluate'")
    decay.run_cycle(clean["monitor"], AT)
    assert len(_chains(clean)) == 1  # same last origin: still the same chain

    _evaluated(clean, {3: -0.2})
    decay.run_cycle(clean["monitor"], AT)
    assert len(_chains(clean)) == 2  # a new last origin fires again


def test_only_one_retrain_per_spec_at_a_time(clean: Db, api_connect: Any) -> None:
    _register(clean, FULL)
    decay = _decay(api_connect)
    _evaluated(clean, {0: -0.2, 1: -0.1, 2: -0.3})
    decay.run_cycle(clean["monitor"], AT)
    _evaluated(clean, {3: -0.2})
    for _ in range(2):
        decay.run_cycle(clean["monitor"], AT)  # the first retrain is still PENDING
    assert len(_chains(clean)) == 1
    skipped = [r for r in _retrains(clean) if r["state"] == "superseded"]
    assert len(skipped) == 1  # recorded once, not every cycle
    assert skipped[0]["reason"] == "in_flight"
    assert skipped[0]["last_origin"] == _origin(3)

    clean["super"].execute("UPDATE core.jobs SET state = 'RUNNING' WHERE kind = 'backtest'")
    decay.run_cycle(clean["monitor"], AT)
    assert len(_chains(clean)) == 1

    clean["super"].execute("UPDATE core.jobs SET state = 'SUCCEEDED' WHERE kind <> 'evaluate'")
    decay.run_cycle(clean["monitor"], AT)
    assert len(_chains(clean)) == 2  # free again: the pending trigger now runs
    assert [r["state"] for r in _retrains(clean)] == ["triggered", "triggered"]


def test_full_wins_over_incremental_and_the_skipped_rule_is_recorded(
    clean: Db, api_connect: Any
) -> None:
    _register(clean, INC, FULL)  # the incremental rule is listed first
    decay = _decay(api_connect)
    _evaluated(clean, {0: -0.2, 1: -0.1, 2: -0.3})
    for _ in range(2):
        decay.run_cycle(clean["monitor"], AT)
    [(key, *_)] = _chains(clean)
    assert key.startswith(f"retrain:{SPEC}:full-on-decay:")
    superseded = [r for r in _retrains(clean) if r["state"] == "superseded"]
    assert len(superseded) == 1
    assert (superseded[0]["rule"], superseded[0]["last_origin"]) == ("inc-on-decay", _origin(2))
    assert (superseded[0]["reason"], superseded[0]["chain"]) == ("full_wins", False)


def test_rules_without_a_decay_trigger_never_fire(clean: Db, api_connect: Any) -> None:
    _register(clean, {"name": "weekly", "strategy": "full", "cron": "0 6 * * 1"})
    _evaluated(clean, {0: -0.2, 1: -0.1, 2: -0.3})
    _decay(api_connect).run_cycle(clean["monitor"], AT)
    assert _chains(clean) == []


# --- auto-promotion ---


def _finish_retrain(db: Db, version: int) -> None:
    """The chain's jobs ran; the train registered ``version``."""
    db["super"].execute(
        "UPDATE core.jobs SET state = 'SUCCEEDED', attempts = 1, finished_at = %s"
        " WHERE kind IN ('backtest', 'train')",
        (AT,),
    )
    db["super"].execute(
        "INSERT INTO core.runs (job_id, attempt, worker_id, as_of, outcome, manifest)"
        " SELECT id, 1, 'w', %s, 'SUCCEEDED', %s FROM core.jobs WHERE kind = 'train'",
        (AT, json.dumps({"train": {"model_version": version}})),
    )


def _stub_gate(monkeypatch: pytest.MonkeyPatch, *, passes: bool) -> list[str | None]:
    approvers: list[str | None] = []

    def evidence(*_a: Any) -> tuple[None, None]:
        return None, None

    def gate(_config: Any, _evidence: Any, *, approver: str | None) -> GateResult:
        approvers.append(approver)
        status = "passed" if passes else "failed"
        return GateResult(
            checks=(Check("beats_champion", status, "stubbed"),),
            candidate_version=7,
            approver=approver,
        )

    monkeypatch.setattr(decay_module, "assemble_evidence", evidence)
    monkeypatch.setattr(decay_module, "evaluate_gate", gate)
    return approvers


def _promotions(db: Db) -> list[tuple[Any, ...]]:
    return (
        db["super"]
        .execute("SELECT actor, to_version, kind, state, gate -> 'approver' FROM core.promotions")
        .fetchall()
    )


def _retrain_once(db: Db, connect: Any, registry: FakeRegistry, **kw: Any) -> DecayRetrain:
    decay = _decay(connect, registry, **kw)
    champion = registry.aliases.setdefault("champion", 1)
    _evaluated(db, {0: -0.2, 1: -0.1, 2: -0.3}, version=champion)
    decay.run_cycle(db["monitor"], AT)
    _finish_retrain(db, 7)
    return decay


def test_auto_rule_promotes_when_the_gate_passes_and_audits_system_auto(
    clean: Db, api_connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvers = _stub_gate(monkeypatch, passes=True)
    _register(clean, FULL)  # promotion defaults to auto
    registry = FakeRegistry(versions=7)
    decay = _retrain_once(clean, api_connect, registry)

    decay.run_cycle(clean["monitor"], AT)
    assert registry.aliases == {"champion": 7, "previous_champion": 1}
    assert _promotions(clean) == [(AUTO_APPROVER, 7, "promote", "DONE", AUTO_APPROVER)]
    assert approvers == [AUTO_APPROVER]
    [done] = _retrains(clean)
    assert done["state"] == "promoted"
    [(audit_id,)] = clean["super"].execute("SELECT id FROM core.promotions").fetchall()
    assert done["audit"] == audit_id
    # Looked at once: the next cycles do not promote again.
    decay.run_cycle(clean["monitor"], AT)
    assert len(_promotions(clean)) == 1


def test_auto_rule_does_not_promote_when_the_gate_fails(
    clean: Db, api_connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_gate(monkeypatch, passes=False)
    _register(clean, FULL)
    registry = FakeRegistry(versions=7)
    decay = _retrain_once(clean, api_connect, registry)

    decay.run_cycle(clean["monitor"], AT)
    assert registry.aliases == {"champion": 1}
    assert _promotions(clean) == []
    [row] = _retrains(clean)
    assert row["state"] == "gate_failed" and "stubbed" in row["error"]


def test_flag_off_behaves_like_approve(
    clean: Db, api_connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvers = _stub_gate(monkeypatch, passes=True)
    _register(clean, FULL)
    registry = FakeRegistry(versions=7)
    decay = _retrain_once(clean, api_connect, registry, auto=False)

    decay.run_cycle(clean["monitor"], AT)
    assert registry.aliases == {"champion": 1} and _promotions(clean) == [] and approvers == []
    assert _states(clean) == [("full-on-decay", "skipped_disabled")]


def test_approve_rule_never_auto_promotes(
    clean: Db, api_connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvers = _stub_gate(monkeypatch, passes=True)
    _register(clean, {**FULL, "promotion": "approve"})
    registry = FakeRegistry(versions=7)
    decay = _retrain_once(clean, api_connect, registry)

    decay.run_cycle(clean["monitor"], AT)
    assert registry.aliases == {"champion": 1} and _promotions(clean) == [] and approvers == []
    assert _states(clean) == [("full-on-decay", "skipped_disabled")]


def test_turning_the_flag_on_later_never_promotes_what_finished_while_it_was_off(
    clean: Db, api_connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvers = _stub_gate(monkeypatch, passes=True)
    _register(clean, FULL)
    registry = FakeRegistry(versions=7)
    off = _retrain_once(clean, api_connect, registry, auto=False)
    off.run_cycle(clean["monitor"], AT)
    assert _states(clean) == [("full-on-decay", "skipped_disabled")]

    on = _decay(api_connect, registry, auto=True)  # e.g. the monitor restarted with it on
    for _ in range(2):
        on.run_cycle(clean["monitor"], AT + timedelta(hours=1))
    assert registry.aliases == {"champion": 1} and _promotions(clean) == [] and approvers == []
    assert _states(clean) == [("full-on-decay", "skipped_disabled")]


def test_a_rule_no_longer_saying_auto_does_not_promote_what_it_trained(
    clean: Db, api_connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvers = _stub_gate(monkeypatch, passes=True)
    _register(clean, FULL)
    registry = FakeRegistry(versions=7)
    decay = _retrain_once(clean, api_connect, registry)
    _register(clean, {**FULL, "promotion": "approve"})  # edited while the retrain ran

    decay.run_cycle(clean["monitor"], AT)
    assert approvers == [] and registry.aliases == {"champion": 1}
    assert _states(clean) == [("full-on-decay", "skipped_disabled")]


def _flaky_evidence(monkeypatch: pytest.MonkeyPatch, failures: int) -> list[int]:
    calls: list[int] = []

    def evidence(*_a: Any) -> tuple[None, None]:
        calls.append(1)
        if len(calls) <= failures:
            raise GateSetupError("spec registry unreachable")
        return None, None

    monkeypatch.setattr(decay_module, "assemble_evidence", evidence)
    return calls


def test_a_transient_error_is_retried_with_backoff_until_it_succeeds(
    clean: Db, api_connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvers = _stub_gate(monkeypatch, passes=True)
    calls = _flaky_evidence(monkeypatch, failures=2)
    _register(clean, FULL)
    registry = FakeRegistry(versions=7)
    decay = _retrain_once(clean, api_connect, registry)

    decay.run_cycle(clean["monitor"], AT)
    [row] = _retrains(clean)
    assert (row["state"], row["attempts"]) == ("error", 1)
    assert "unreachable" in row["error"]

    decay.run_cycle(clean["monitor"], AT + timedelta(seconds=5))  # inside the backoff
    assert len(calls) == 1

    decay.run_cycle(clean["monitor"], AT + timedelta(minutes=5))
    assert [(r["state"], r["attempts"]) for r in _retrains(clean)] == [("error", 2)]

    decay.run_cycle(clean["monitor"], AT + timedelta(hours=1))
    [done] = _retrains(clean)
    assert done["state"] == "promoted" and done["audit"] is not None
    assert registry.aliases["champion"] == 7 and approvers == [AUTO_APPROVER]
    decay.run_cycle(clean["monitor"], AT + timedelta(hours=2))
    assert len(_promotions(clean)) == 1


def test_a_failing_promotion_stops_after_the_attempt_cap(
    clean: Db, api_connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_gate(monkeypatch, passes=True)
    calls = _flaky_evidence(monkeypatch, failures=100)
    _register(clean, FULL)
    decay = _retrain_once(clean, api_connect, FakeRegistry(versions=7))
    for hour in range(12):
        decay.run_cycle(clean["monitor"], AT + timedelta(hours=hour))
    [row] = _retrains(clean)
    assert (row["state"], row["attempts"]) == ("error", MAX_ATTEMPTS)
    assert len(calls) == MAX_ATTEMPTS


def test_a_version_that_is_already_champion_is_recorded_promoted_without_promoting(
    clean: Db, api_connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvers = _stub_gate(monkeypatch, passes=True)
    _register(clean, FULL)
    registry = FakeRegistry(versions=7)
    decay = _retrain_once(clean, api_connect, registry)
    registry.aliases["champion"] = 7  # a human promoted it while the monitor was looking away

    decay.run_cycle(clean["monitor"], AT)
    assert approvers == [] and _promotions(clean) == []
    [row] = _retrains(clean)
    assert (row["state"], row["audit"]) == ("promoted", None)


def test_a_system_auto_promotion_can_be_rolled_back_with_the_usual_call(
    clean: Db, api_connect: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_gate(monkeypatch, passes=True)
    _register(clean, FULL)
    registry = FakeRegistry(versions=7)
    registry.aliases["champion"] = 3  # the incumbent
    decay = _retrain_once(clean, api_connect, registry)
    decay.run_cycle(clean["monitor"], AT)
    assert registry.aliases["champion"] == 7
    record = service.rollback(clean["api"], registry, SPEC, actor="bob", reason="bad")  # type: ignore[arg-type]
    assert record.to_version == 3


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, True), ("1", True), ("true", True), ("0", False), ("false", False), ("off", False)],
)
def test_auto_promotion_flag_defaults_on(value: str | None, expected: bool) -> None:
    env = {} if value is None else {"PEYTO_AUTO_PROMOTION": value}
    assert auto_promotion_enabled(env) is expected
