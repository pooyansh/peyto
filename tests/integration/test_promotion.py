"""Promotion service: audit trail, serialisation, rollback walk, reconcile, role fences."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from contract import make_manifest, save_model
from testcontainers.community.postgres import PostgresContainer

from peyto.promotion import service
from peyto.promotion.gate import Check, GateResult
from peyto.promotion.service import GateFailed, PromotionError
from peyto.registry import FilesystemRegistry, VersionNotFound

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]
NAME = "m1"
PASS = GateResult(checks=(Check("a", "passed", ""),), candidate_version=1)
FAIL = GateResult(checks=(Check("a", "failed", "too weak"),), candidate_version=1)


def _gate(version: int, approver: str | None = None) -> GateResult:
    return GateResult(
        checks=(Check("a", "passed", ""),), candidate_version=version, approver=approver
    )


def _api_connection(container: PostgresContainer) -> psycopg.Connection[Any]:
    return psycopg.connect(
        host=container.get_container_host_ip(),
        port=int(container.get_exposed_port(5432)),
        user="api_role",
        dbname="forecast_app",
        autocommit=True,
    )


class FakeRegistry:
    """In-memory registry with failure injection on set_alias."""

    def __init__(self, versions: int = 3) -> None:
        self.versions = set(range(1, versions + 1))
        self.aliases: dict[str, int] = {}
        self.fail_alias: str | None = None
        self.calls: list[tuple[str, int]] = []
        self.fail_on: set[int] = set()  # 0-based indices of set/delete_alias attempts to fail
        self.attempts = 0

    def _maybe_fail(self) -> None:
        index = self.attempts
        self.attempts += 1
        if index in self.fail_on:
            raise RuntimeError(f"alias write #{index} failed")

    def get_version(self, name: str, version: int) -> object:
        if version not in self.versions:
            raise VersionNotFound(f"{name} v{version}")
        return object()

    def resolve(self, name: str, alias: str) -> int | None:
        return self.aliases.get(alias)

    def set_alias(self, name: str, alias: str, version: int) -> None:
        if alias == self.fail_alias:
            raise RuntimeError("registry down")
        self._maybe_fail()
        self.calls.append((alias, version))
        self.aliases[alias] = version

    def delete_alias(self, name: str, alias: str) -> None:
        self._maybe_fail()
        self.aliases.pop(alias, None)


@pytest.fixture
def pdb(db: Db) -> Db:
    db["super"].execute("TRUNCATE core.promotions")
    return db


def _rows(db: Db, name: str = NAME) -> list[tuple[Any, ...]]:
    return (
        db["super"]
        .execute(
            "SELECT kind, from_version, to_version, state FROM core.promotions "
            "WHERE model_name = %s ORDER BY created_at, finished_at",
            (name,),
        )
        .fetchall()
    )


def _promote(db: Db, reg: FakeRegistry, version: int, **kw: Any) -> service.PromotionRecord:
    return service.promote(
        db["api"],
        reg,
        NAME,
        version,
        actor="alice",
        reason="r",
        gate=kw.pop("gate", _gate(version)),
        **kw,
    )


def test_promote_sets_aliases_and_writes_done_row_with_gate(pdb: Db) -> None:
    reg = FakeRegistry()
    seen: list[tuple[str, int | None, int]] = []
    first = _promote(pdb, reg, 1, on_promoted=lambda n, p, v: seen.append((n, p, v)))
    second = _promote(pdb, reg, 2, on_promoted=lambda n, p, v: seen.append((n, p, v)))
    assert reg.aliases == {"champion": 2, "previous_champion": 1}
    assert (first.state, first.from_version, first.finished_at is not None) == ("DONE", None, True)
    assert second.from_version == 1 and second.kind == "promote"
    assert second.gate is not None and second.gate["passed"] is True
    assert seen == [(NAME, None, 1), (NAME, 1, 2)]
    assert [r.to_version for r in service.history(pdb["api"], NAME)] == [2, 1]


def test_failed_gate_raises_without_row_or_alias_change(pdb: Db) -> None:
    reg = FakeRegistry()
    with pytest.raises(GateFailed) as exc:
        _promote(pdb, reg, 1, gate=FAIL)
    assert "too weak" in exc.value.reasons
    assert _rows(pdb) == [] and reg.aliases == {}


def test_unknown_version_raises_without_row(pdb: Db) -> None:
    reg = FakeRegistry()
    with pytest.raises(VersionNotFound):
        _promote(pdb, reg, 99)
    assert _rows(pdb) == [] and reg.aliases == {}


def test_concurrent_promotions_serialise(pdb: Db, postgres_container: PostgresContainer) -> None:
    reg = FakeRegistry()
    conns = [_api_connection(postgres_container) for _ in range(2)]
    errors: list[BaseException] = []

    def run(conn: psycopg.Connection[Any], version: int) -> None:
        try:
            service.promote(conn, reg, NAME, version, actor="a", reason="", gate=_gate(version))
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=(c, v)) for c, v in zip(conns, (1, 2), strict=True)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for c in conns:
        c.close()
    assert errors == []
    rows = service.history(pdb["api"], NAME)[::-1]
    assert [r.state for r in rows] == ["DONE", "DONE"]
    assert rows[1].from_version == rows[0].to_version
    assert reg.aliases["champion"] == rows[1].to_version
    assert reg.aliases["previous_champion"] == rows[0].to_version


def test_repeated_rollbacks_walk_back_one_promotion_at_a_time(pdb: Db) -> None:
    reg = FakeRegistry()
    for v in (1, 2, 3):
        _promote(pdb, reg, v)
    rb1 = service.rollback(pdb["api"], reg, NAME, actor="bob", reason="bad")
    assert (rb1.kind, rb1.from_version, rb1.to_version, rb1.gate) == ("rollback", 3, 2, None)
    assert reg.aliases == {"champion": 2, "previous_champion": 1}
    service.rollback(pdb["api"], reg, NAME, actor="bob", reason="worse")
    assert reg.aliases == {"champion": 1}
    with pytest.raises(PromotionError, match="no earlier champion"):
        service.rollback(pdb["api"], reg, NAME, actor="bob", reason="")
    assert reg.aliases == {"champion": 1}


def test_promote_after_rollback_then_rollback_returns_to_prior_champion(pdb: Db) -> None:
    reg = FakeRegistry()
    for v in (1, 2):
        _promote(pdb, reg, v)
    service.rollback(pdb["api"], reg, NAME, actor="b", reason="")
    _promote(pdb, reg, 3)
    assert reg.aliases == {"champion": 3, "previous_champion": 1}
    service.rollback(pdb["api"], reg, NAME, actor="b", reason="")
    assert reg.aliases["champion"] == 1


def test_rollback_to_explicit_earlier_version(pdb: Db) -> None:
    reg = FakeRegistry()
    for v in (1, 2, 3):
        _promote(pdb, reg, v)
    rec = service.rollback(pdb["api"], reg, NAME, actor="b", reason="", to_version=1)
    assert rec.to_version == 1
    assert reg.aliases == {"champion": 1}
    with pytest.raises(PromotionError, match="never been champion"):
        service.rollback(pdb["api"], reg, NAME, actor="b", reason="", to_version=7)


def test_registry_failure_marks_row_failed_and_propagates(pdb: Db) -> None:
    reg = FakeRegistry()
    reg.fail_alias = "champion"
    with pytest.raises(RuntimeError, match="registry down"):
        _promote(pdb, reg, 1)
    rec = service.history(pdb["api"], NAME)[0]
    assert rec.state == "FAILED" and "registry down" in rec.reason


def _pending(db: Db, to_version: int) -> None:
    db["super"].execute(
        "INSERT INTO core.promotions (model_name, to_version, kind, actor) "
        "VALUES (%s, %s, 'promote', 'x')",
        (NAME, to_version),
    )


def test_reconcile_marks_done_when_alias_moved_else_failed(pdb: Db) -> None:
    reg = FakeRegistry()
    reg.aliases["champion"] = 2
    _pending(pdb, 2)
    updated = service.reconcile_pending(pdb["api"], reg)
    assert [r.state for r in updated] == ["DONE"]
    pdb["super"].execute("TRUNCATE core.promotions")
    _pending(pdb, 3)
    updated = service.reconcile_pending(pdb["api"], reg)
    assert [r.state for r in updated] == ["FAILED"]
    assert "reconciled: alias did not move" in updated[0].reason
    assert service.reconcile_pending(pdb["api"], reg) == []


@pytest.fixture
def fs_registry(tmp_path: Path) -> Iterator[FilesystemRegistry]:
    reg = FilesystemRegistry(tmp_path / "reg")
    for i in range(2):
        model_dir = tmp_path / f"m{i}"
        model_dir.mkdir()
        _, artifact = save_model(model_dir)
        reg.register(NAME, str(model_dir), artifact, make_manifest(f"run-{i}"), {"m": 1.0})
    yield reg


def test_promote_and_rollback_with_filesystem_registry(
    pdb: Db, fs_registry: FilesystemRegistry
) -> None:
    service.promote(pdb["api"], fs_registry, NAME, 1, actor="a", reason="", gate=_gate(1))
    service.promote(pdb["api"], fs_registry, NAME, 2, actor="a", reason="", gate=_gate(2))
    assert fs_registry.resolve(NAME, "champion") == 2
    assert fs_registry.resolve(NAME, "previous_champion") == 1
    service.rollback(pdb["api"], fs_registry, NAME, actor="a", reason="")
    assert fs_registry.resolve(NAME, "champion") == 1
    assert fs_registry.resolve(NAME, "previous_champion") is None


def test_role_fences(pdb: Db) -> None:
    pdb["api"].execute(
        "INSERT INTO core.promotions (model_name, to_version, kind, actor) "
        "VALUES ('x', 1, 'promote', 'a')"
    )
    pdb["api"].execute("UPDATE core.promotions SET state = 'DONE' WHERE model_name = 'x'")
    assert pdb["monitor"].execute("SELECT count(*) FROM core.promotions").fetchone() == (1,)
    for role in ("exp", "inf"):
        # workers read the audit (the champion comes from it) but never write it
        assert pdb[role].execute("SELECT count(*) FROM core.promotions").fetchone() == (1,)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            pdb[role].execute(
                "INSERT INTO core.promotions (model_name, to_version, kind, actor) "
                "VALUES ('y', 1, 'promote', 'a')"
            )


def test_rollback_to_version_popped_by_earlier_rollback_and_to_current_rejected(pdb: Db) -> None:
    reg = FakeRegistry()
    for v in (1, 2, 3):
        _promote(pdb, reg, v)
    service.rollback(pdb["api"], reg, NAME, actor="b", reason="")  # champion 2, 3 popped
    service.rollback(pdb["api"], reg, NAME, actor="b", reason="", to_version=3)
    assert reg.aliases["champion"] == 3
    with pytest.raises(PromotionError, match="already the champion"):
        service.rollback(pdb["api"], reg, NAME, actor="b", reason="", to_version=3)


def test_rollback_to_repeated_champion_uses_last_occurrence(pdb: Db) -> None:
    reg = FakeRegistry()
    for v in (1, 2, 1, 3):
        _promote(pdb, reg, v)
    service.rollback(pdb["api"], reg, NAME, actor="b", reason="", to_version=1)
    assert reg.aliases == {"champion": 1, "previous_champion": 2}
    service.rollback(pdb["api"], reg, NAME, actor="b", reason="")
    assert reg.aliases["champion"] == 2


def test_partial_failure_restores_champion_and_marks_failed(pdb: Db) -> None:
    reg = FakeRegistry()
    _promote(pdb, reg, 1)
    reg.fail_on = {reg.attempts + 1}  # champion set ok, previous_champion set fails
    with pytest.raises(RuntimeError, match="failed"):
        _promote(pdb, reg, 2)
    assert reg.aliases["champion"] == 1
    assert service.history(pdb["api"], NAME)[0].state == "FAILED"
    _promote(pdb, reg, 3)
    service.rollback(pdb["api"], reg, NAME, actor="b", reason="")
    assert reg.aliases["champion"] == 1


def test_partial_failure_with_failed_restore_marks_done_with_note(pdb: Db) -> None:
    reg = FakeRegistry()
    _promote(pdb, reg, 1)
    reg.fail_on = {reg.attempts + 1, reg.attempts + 2}
    with pytest.raises(RuntimeError, match="failed"):
        _promote(pdb, reg, 2)
    assert reg.aliases["champion"] == 2
    rec = service.history(pdb["api"], NAME)[0]
    assert rec.state == "DONE"
    assert "champion moved; previous_champion update failed" in rec.reason
    rb = service.rollback(pdb["api"], reg, NAME, actor="b", reason="")
    assert rb.to_version == 1 and reg.aliases["champion"] == 1


def test_partial_failure_rollback_delete_failure_restores_champion(pdb: Db) -> None:
    reg = FakeRegistry()
    for v in (1, 2):
        _promote(pdb, reg, v)
    # rollback to 1: set champion ok, delete previous_champion fails, restore champion ok
    reg.fail_on = {reg.attempts + 1}
    with pytest.raises(RuntimeError, match="failed"):
        service.rollback(pdb["api"], reg, NAME, actor="b", reason="")
    assert reg.aliases["champion"] == 2
    service.rollback(pdb["api"], reg, NAME, actor="b", reason="")
    assert reg.aliases["champion"] == 1


def _hold_lock(conn: psycopg.Connection[Any], locked: bool) -> None:
    fn = "pg_advisory_lock" if locked else "pg_advisory_unlock"
    conn.execute(f"SELECT {fn}(hashtext(%s))", (f"promote:{NAME}",))


def test_reconcile_skips_rows_whose_model_lock_is_held(
    pdb: Db, postgres_container: PostgresContainer
) -> None:
    reg = FakeRegistry()
    reg.aliases["champion"] = 2
    _pending(pdb, 2)
    other = _api_connection(postgres_container)
    try:
        _hold_lock(other, True)
        assert service.reconcile_pending(pdb["api"], reg) == []
        assert _rows(pdb) == [("promote", None, 2, "PENDING")]
        _hold_lock(other, False)
    finally:
        other.close()
    assert [r.state for r in service.reconcile_pending(pdb["api"], reg)] == ["DONE"]


def test_finish_does_not_overwrite_terminal_state(pdb: Db) -> None:
    reg = FakeRegistry()
    rec = _promote(pdb, reg, 1)
    with pytest.raises(PromotionError):
        service._finish(pdb["api"], rec.id, "FAILED", "late")
    assert _rows(pdb) == [("promote", None, 1, "DONE")]


def test_raising_hook_does_not_fail_committed_promotion(
    pdb: Db, caplog: pytest.LogCaptureFixture
) -> None:
    reg = FakeRegistry()

    def boom(name: str, previous: int | None, version: int) -> None:
        raise ValueError("hook exploded")

    with caplog.at_level(logging.ERROR, logger="peyto.promotion.service"):
        rec = _promote(pdb, reg, 1, on_promoted=boom)
    assert rec.state == "DONE" and reg.aliases["champion"] == 1
    assert "hook exploded" in caplog.text


def test_promote_rejects_gate_for_another_version(pdb: Db) -> None:
    reg = FakeRegistry()
    with pytest.raises(GateFailed, match="candidate version"):
        _promote(pdb, reg, 2, gate=_gate(1))
    assert _rows(pdb) == [] and reg.aliases == {}


def test_promote_rejects_gate_approved_by_another_actor(pdb: Db) -> None:
    reg = FakeRegistry()
    with pytest.raises(GateFailed, match="approved by"):
        _promote(pdb, reg, 1, gate=_gate(1, approver="mallory"))
    assert _rows(pdb) == [] and reg.aliases == {}
    assert _promote(pdb, reg, 1, gate=_gate(1, approver="alice")).state == "DONE"


def test_db_champion_follows_latest_done_row_and_ignores_pending(pdb: Db, connect_as: Any) -> None:
    from peyto.promotion.champion import db_champion

    reg = FakeRegistry()
    serve = connect_as("serve_role")
    assert db_champion(serve, NAME) is None
    _promote(pdb, reg, 1)
    _promote(pdb, reg, 2)
    assert db_champion(serve, NAME) == 2
    service.rollback(pdb["api"], reg, NAME, actor="b", reason="")
    assert db_champion(serve, NAME) == 1
    pdb["api"].execute(
        "INSERT INTO core.promotions (model_name, from_version, to_version, kind, actor) "
        "VALUES (%s, 1, 3, 'promote', 'a')",
        (NAME,),
    )
    assert db_champion(serve, NAME) == 1  # PENDING does not count
    assert db_champion(serve, "other") is None


def test_reconcile_reads_the_raw_alias_through_the_audit_wrapper(pdb: Db) -> None:
    from peyto.promotion.champion import DbChampionRegistry, db_champion

    reg = FakeRegistry()
    wrapped = DbChampionRegistry(reg, lambda n: db_champion(pdb["api"], n))  # type: ignore[arg-type]
    pdb["api"].execute(
        "INSERT INTO core.promotions (model_name, from_version, to_version, kind, actor) "
        "VALUES (%s, NULL, 2, 'promote', 'a')",
        (NAME,),
    )
    reg.aliases["champion"] = 2  # the alias moved, the DONE never got written
    closed = service.reconcile_pending(pdb["api"], wrapped)  # type: ignore[arg-type]
    assert [r.state for r in closed] == ["DONE"]
    assert db_champion(pdb["api"], NAME) == 2


def test_backfill_gives_a_legacy_champion_a_done_row_once(pdb: Db) -> None:
    from peyto.promotion.champion import db_champion

    class ByName(FakeRegistry):
        def resolve(self, name: str, alias: str) -> int | None:
            return super().resolve(name, alias) if name == NAME else None

    reg = ByName()
    reg.aliases["champion"] = 3
    assert service.backfill_champions(pdb["api"], reg, [NAME, "no_alias"]) == {NAME: 3}
    assert db_champion(pdb["api"], NAME) == 3
    assert service.backfill_champions(pdb["api"], reg, [NAME]) == {}  # already audited
    assert [(r.actor, r.state) for r in service.history(pdb["api"], NAME)] == [("backfill", "DONE")]
    reg.aliases["champion"] = 9  # a tampered alias never overrides an audited champion
    assert service.backfill_champions(pdb["api"], reg, [NAME]) == {}
    assert db_champion(pdb["api"], NAME) == 3


def test_backfill_leaves_a_pending_model_to_reconcile(pdb: Db) -> None:
    reg = FakeRegistry()
    reg.aliases["champion"] = 1
    pdb["api"].execute(
        "INSERT INTO core.promotions (model_name, to_version, kind, actor) "
        "VALUES (%s, 1, 'promote', 'a')",
        (NAME,),
    )
    assert service.backfill_champions(pdb["api"], reg, [NAME]) == {}
