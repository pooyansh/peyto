"""Promotion and rollback with a Postgres audit trail (``core.promotions``).

Registry alias writes are not part of the Postgres transaction, so every operation is:
take a per-model advisory lock, insert a PENDING row and COMMIT, move the aliases, then mark
the row DONE (or FAILED). :func:`reconcile_pending` repairs rows left PENDING by a crash.

Rollback walk
-------------
The champions of a model form a *stack* rebuilt by replaying its DONE rows in order:

* ``promote`` to ``v``: push ``v`` (unless it is already on top). If the stack is empty and
  the row has a ``from_version`` (a champion set before the audit existed), seed it first.
* ``rollback`` to ``t``: if ``t`` is on the stack, pop everything above its last occurrence;
  otherwise push it.

The default rollback target is the element below the top, so repeated rollbacks pop one
promotion at a time and are never ambiguous. ``@previous_champion`` becomes the element below
the target (or is deleted when there is none). An explicit ``to_version`` must appear in the
history of this model as a champion.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from peyto.promotion.gate import GateResult
from peyto.registry.port import ALIAS_CHAMPION, ModelRegistry

__all__ = [
    "GateFailed",
    "OnPromoted",
    "PromotionError",
    "PromotionRecord",
    "backfill_champions",
    "history",
    "mirror_champion",
    "promote",
    "reconcile_pending",
    "rollback",
]

_LOG = logging.getLogger(__name__)
ALIAS_PREVIOUS = "previous_champion"
Kind = Literal["promote", "rollback"]
OnPromoted = Callable[[str, int | None, int], None]
_COLUMNS = (
    "id, model_name, from_version, to_version, kind, actor, reason, gate, state, "
    "created_at, finished_at"
)


class PromotionError(Exception):
    """A promotion or rollback cannot be carried out."""


class GateFailed(Exception):
    """The promotion gate did not pass."""

    def __init__(self, reasons: tuple[str, ...]) -> None:
        super().__init__("promotion gate failed: " + "; ".join(reasons))
        self.reasons = reasons


@dataclass(frozen=True)
class PromotionRecord:
    """One row of ``core.promotions``."""

    id: UUID
    model_name: str
    from_version: int | None
    to_version: int
    kind: str
    actor: str
    reason: str
    gate: dict[str, Any] | None
    state: str
    created_at: datetime
    finished_at: datetime | None


def _record(row: dict[str, Any]) -> PromotionRecord:
    return PromotionRecord(**row)


class _ModelLock:
    """Session-level advisory lock per model, held across the registry writes."""

    def __init__(self, conn: psycopg.Connection[Any], name: str) -> None:
        self._conn = conn
        self._key = f"promote:{name}"

    def __enter__(self) -> None:
        self._conn.execute("SELECT pg_advisory_lock(hashtext(%s))", (self._key,))
        self._conn.commit()

    def __exit__(self, *_exc: object) -> None:
        self.release()

    def try_acquire(self) -> bool:
        """Take the lock without waiting; return whether it was acquired."""
        row = self._conn.execute(
            "SELECT pg_try_advisory_lock(hashtext(%s))", (self._key,)
        ).fetchone()
        self._conn.commit()
        return bool(row and row[0])

    def release(self) -> None:
        """Release the lock."""
        self._conn.rollback()
        self._conn.execute("SELECT pg_advisory_unlock(hashtext(%s))", (self._key,))
        self._conn.commit()


def _fetch(conn: psycopg.Connection[Any], sql: str, params: tuple[Any, ...]) -> list[Any]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        rows = [_record(r) for r in cur.fetchall()]
    conn.commit()
    return rows


def history(conn: psycopg.Connection[Any], name: str) -> list[PromotionRecord]:
    """All audit rows of a model, newest first."""
    return _fetch(
        conn,
        f"SELECT {_COLUMNS} FROM core.promotions WHERE model_name = %s "
        "ORDER BY created_at DESC, finished_at DESC NULLS FIRST",
        (name,),
    )


def _done_rows(conn: psycopg.Connection[Any], name: str) -> list[PromotionRecord]:
    return _fetch(
        conn,
        f"SELECT {_COLUMNS} FROM core.promotions WHERE model_name = %s AND state = 'DONE' "
        "ORDER BY created_at, finished_at",
        (name,),
    )


def _champion_stack(rows: list[PromotionRecord]) -> list[int]:
    """Replay the DONE rows into the champion stack (see module docstring)."""
    stack: list[int] = []
    for r in rows:
        if r.kind == "promote":
            if not stack and r.from_version is not None:
                stack.append(r.from_version)
            if not stack or stack[-1] != r.to_version:
                stack.append(r.to_version)
        elif r.to_version in stack:
            del stack[len(stack) - stack[::-1].index(r.to_version) :]
        else:
            stack.append(r.to_version)
    return stack


def _below_last(stack: list[int], version: int) -> list[int]:
    """Stack elements under the LAST occurrence of ``version`` (all of it if absent)."""
    if version not in stack:
        return stack
    return stack[: len(stack) - 1 - stack[::-1].index(version)]


def _insert_pending(
    conn: psycopg.Connection[Any],
    name: str,
    kind: Kind,
    from_version: int | None,
    to_version: int,
    actor: str,
    reason: str,
    gate: GateResult | None,
) -> UUID:
    row = conn.execute(
        "INSERT INTO core.promotions (model_name, from_version, to_version, kind, actor, reason, "
        "gate) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb) RETURNING id",
        (
            name,
            from_version,
            to_version,
            kind,
            actor,
            reason,
            json.dumps(gate.to_dict()) if gate is not None else None,
        ),
    ).fetchone()
    conn.commit()
    assert row is not None
    row_id: UUID = row[0]
    return row_id


def _finish(
    conn: psycopg.Connection[Any], row_id: UUID, state: str, note: str = ""
) -> PromotionRecord:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "UPDATE core.promotions SET state = %s, finished_at = now(), "
            "reason = CASE WHEN %s = '' THEN reason WHEN reason = '' THEN %s "
            "ELSE reason || ' | ' || %s END "
            f"WHERE id = %s AND state = 'PENDING' RETURNING {_COLUMNS}",
            (state, note, note, note, row_id),
        )
        row = cur.fetchone()
    conn.commit()
    if row is None:
        raise PromotionError(f"promotion {row_id} is not PENDING; state left untouched")
    return _record(row)


def _restore_champion(registry: ModelRegistry, name: str, old: int | None) -> None:
    if old is None:
        registry.delete_alias(name, ALIAS_CHAMPION)
    else:
        registry.set_alias(name, ALIAS_CHAMPION, old)


def _apply(
    conn: psycopg.Connection[Any],
    registry: ModelRegistry,
    name: str,
    kind: Kind,
    to_version: int,
    previous: int | None,
    *,
    actor: str,
    reason: str,
    gate: GateResult | None,
    delete_previous_if_none: bool,
) -> PromotionRecord:
    """Audit PENDING, move the aliases, audit DONE; must run under the model lock.

    If ``@champion`` moved but a later alias write fails, ``@champion`` is restored and the row
    is FAILED; if the restore fails too, the row is DONE (matching the registry) with a note.
    """
    old = registry.resolve(name, ALIAS_CHAMPION)
    row_id = _insert_pending(conn, name, kind, old, to_version, actor, reason, gate)
    champion_moved = False
    try:
        registry.set_alias(name, ALIAS_CHAMPION, to_version)
        champion_moved = True
        if previous is not None:
            registry.set_alias(name, ALIAS_PREVIOUS, previous)
        elif delete_previous_if_none:
            registry.delete_alias(name, ALIAS_PREVIOUS)
    except Exception as exc:
        if not champion_moved:
            _finish(conn, row_id, "FAILED", f"failed: {exc}")
            raise
        try:
            _restore_champion(registry, name, old)
        except Exception as restore_exc:
            note = (
                f"champion moved; previous_champion update failed: {exc} "
                f"(restoring @champion also failed: {restore_exc})"
            )
            _finish(conn, row_id, "DONE", note)
        else:
            _finish(conn, row_id, "FAILED", f"failed: {exc}")
        raise
    return _finish(conn, row_id, "DONE")


def _notify(on_promoted: OnPromoted | None, name: str, record: PromotionRecord) -> None:
    """Call the best-effort hook; its failures are logged, never raised."""
    if on_promoted is None:
        return
    try:
        on_promoted(name, record.from_version, record.to_version)
    except Exception:
        _LOG.exception("on_promoted hook failed for %s v%s", name, record.to_version)


def promote(
    conn: psycopg.Connection[Any],
    registry: ModelRegistry,
    name: str,
    version: int,
    *,
    actor: str,
    reason: str,
    gate: GateResult,
    on_promoted: OnPromoted | None = None,
) -> PromotionRecord:
    """Make ``version`` the champion of ``name`` and audit it.

    Args:
        conn: Postgres connection (api_role).
        registry: Model registry.
        name: Model name.
        version: Version to promote.
        actor: Who promotes.
        reason: Free-text reason.
        gate: Gate result; must have passed and be bound to ``version`` and ``actor``.
        on_promoted: Best-effort hook called with ``(name, previous_champion, version)`` after
            DONE and after the lock is released; its exceptions are logged, not raised.

    Returns:
        The DONE audit row.

    Raises:
        GateFailed: If the gate did not pass or was evaluated for another version or approver
            (nothing is written).
        VersionNotFound: If the version does not exist.
    """
    if not gate.passed:
        raise GateFailed(gate.reasons)
    if gate.candidate_version != version:
        raise GateFailed(
            (f"gate was evaluated for candidate version {gate.candidate_version}, not {version}",)
        )
    if gate.approver is not None and gate.approver != actor:
        raise GateFailed((f"gate was approved by {gate.approver!r}, but the actor is {actor!r}",))
    with _ModelLock(conn, name):
        registry.get_version(name, version)
        old = registry.resolve(name, ALIAS_CHAMPION)
        record = _apply(
            conn,
            registry,
            name,
            "promote",
            version,
            old if old != version else None,
            actor=actor,
            reason=reason,
            gate=gate,
            delete_previous_if_none=False,
        )
    _notify(on_promoted, name, record)
    return record


def rollback(
    conn: psycopg.Connection[Any],
    registry: ModelRegistry,
    name: str,
    *,
    actor: str,
    reason: str,
    to_version: int | None = None,
    on_promoted: OnPromoted | None = None,
) -> PromotionRecord:
    """Walk the champion back one promotion, or to an explicit earlier champion.

    Raises:
        PromotionError: If there is no earlier champion, ``to_version`` was never a champion,
            or the audit history disagrees with the registry's current champion.
    """
    with _ModelLock(conn, name):
        rows = _done_rows(conn, name)
        stack = _champion_stack(rows)
        current = registry.resolve(name, ALIAS_CHAMPION)
        if current is None or not stack or stack[-1] != current:
            raise PromotionError(
                f"audit history of {name!r} does not match the current champion {current}"
            )
        if to_version is None:
            if len(stack) < 2:
                raise PromotionError(f"no earlier champion to roll back to for {name!r}")
            target, below = stack[-2], stack[:-2]
        else:
            ever = {r.to_version for r in rows} | {r.from_version for r in rows}
            if to_version not in ever:
                raise PromotionError(f"version {to_version} has never been champion of {name!r}")
            if to_version == current:
                raise PromotionError(f"version {to_version} is already the champion")
            target = to_version
            below = _below_last(stack, to_version)
        registry.get_version(name, target)
        record = _apply(
            conn,
            registry,
            name,
            "rollback",
            target,
            below[-1] if below else None,
            actor=actor,
            reason=reason,
            gate=None,
            delete_previous_if_none=True,
        )
    _notify(on_promoted, name, record)
    return record


def reconcile_pending(
    conn: psycopg.Connection[Any], registry: ModelRegistry
) -> list[PromotionRecord]:
    """Close PENDING rows against the registry's actual ``@champion`` (run at API startup)."""
    pending = _fetch(
        conn,
        f"SELECT {_COLUMNS} FROM core.promotions WHERE state = 'PENDING' ORDER BY created_at",
        (),
    )
    updated: list[PromotionRecord] = []
    for row in pending:
        lock = _ModelLock(conn, row.model_name)
        if not lock.try_acquire():
            continue  # a live promotion in another process owns this model
        try:
            done = _reconcile_row(conn, registry, row.id)
        finally:
            lock.release()
        if done is not None:
            updated.append(done)
    return updated


def mirror_champion(registry: ModelRegistry, name: str) -> int | None:
    """The registry's raw ``@champion`` alias, even through a wrapper that reads the audit."""
    raw = getattr(registry, "mirror_champion", None)
    if callable(raw):
        found = raw(name)
        return found if isinstance(found, int) else None
    return registry.resolve(name, ALIAS_CHAMPION)


def backfill_champions(
    conn: psycopg.Connection[Any], registry: ModelRegistry, names: Sequence[str]
) -> dict[str, int]:
    """Give each model that has a registry ``@champion`` but no audit row a DONE row for it.

    The champion now comes from ``core.promotions``, so a deployment that promoted before this
    change would otherwise have no champion. Models with any DONE or PENDING row are left alone
    (reconcile closes PENDING ones first). The row's actor is ``backfill``.

    This is an operator step (``peyto-api backfill-champions``), never automatic: it trusts the
    registry alias, which is exactly what the audit exists to avoid.

    Returns:
        The version recorded for each name that got a row.
    """
    added: dict[str, int] = {}
    for name in names:
        lock = _ModelLock(conn, name)
        if not lock.try_acquire():
            continue
        try:
            if _has_audit(conn, name):
                continue
            version = mirror_champion(registry, name)
            if version is None:
                continue
            conn.execute(
                "INSERT INTO core.promotions (model_name, from_version, to_version, kind, actor, "
                "reason, state, finished_at) VALUES (%s, NULL, %s, 'promote', 'backfill', %s, "
                "'DONE', now())",
                (name, version, "backfilled from the registry @champion alias"),
            )
            conn.commit()
            added[name] = version
        finally:
            lock.release()
    return added


def _has_audit(conn: psycopg.Connection[Any], name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM core.promotions WHERE model_name = %s "
        "AND state IN ('DONE', 'PENDING') LIMIT 1",
        (name,),
    ).fetchone()
    conn.commit()
    return row is not None


def _reconcile_row(
    conn: psycopg.Connection[Any], registry: ModelRegistry, row_id: UUID
) -> PromotionRecord | None:
    """Re-read the row under the model lock and close it if it is still PENDING."""
    current = _fetch(
        conn,
        f"SELECT {_COLUMNS} FROM core.promotions WHERE id = %s AND state = 'PENDING'",
        (row_id,),
    )
    if not current:
        return None
    row = current[0]
    if mirror_champion(registry, row.model_name) == row.to_version:
        return _finish(conn, row.id, "DONE")
    return _finish(conn, row.id, "FAILED", "reconciled: alias did not move")
