"""Alert state (``monitoring.alerts``) and the webhook notifier."""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
import psycopg
from psycopg.types.json import Jsonb
from pydantic import BaseModel

__all__ = [
    "AlertPayload",
    "AlertRecord",
    "AlertStore",
    "InMemoryAlertStore",
    "Notifier",
    "NotifyError",
    "PostgresAlertStore",
    "WebhookNotifier",
]

log = logging.getLogger(__name__)
DEFAULT_TIMEOUT_S = 5.0
_ATTEMPTS = 2  # one try plus one retry


class NotifyError(Exception):
    """A webhook post failed after its retry."""


class AlertPayload(BaseModel):
    """The JSON body posted to the webhook."""

    rule: str
    key: str
    state: Literal["open", "resolved"]
    severity: str
    first_seen: datetime
    last_seen: datetime
    details: dict[str, Any]


@runtime_checkable
class Notifier(Protocol):
    """Delivers an alert payload to a URL; raises ``NotifyError`` when delivery fails."""

    def send(self, url: str, payload: AlertPayload) -> None: ...


class WebhookNotifier:
    """POSTs the payload as JSON; retries once, then raises ``NotifyError``.

    Args:
        timeout_s: Per-request timeout.
        transport: Optional httpx transport (tests inject ``httpx.MockTransport``).
    """

    def __init__(
        self, timeout_s: float = DEFAULT_TIMEOUT_S, transport: httpx.BaseTransport | None = None
    ) -> None:
        self._client = httpx.Client(timeout=timeout_s, transport=transport)

    def send(self, url: str, payload: AlertPayload) -> None:
        """Post ``payload``; any non-2xx status or transport error counts as a failed attempt."""
        body = payload.model_dump(mode="json")
        error: Exception | None = None
        for _ in range(_ATTEMPTS):
            try:
                self._client.post(url, json=body).raise_for_status()
                return
            except httpx.HTTPError as exc:
                error = exc
        raise NotifyError(f"webhook post failed for {payload.rule}/{payload.key}: {error}")

    def close(self) -> None:
        """Release the HTTP client."""
        self._client.close()


@dataclass(frozen=True)
class AlertRecord:
    """One ``monitoring.alerts`` row.

    ``details`` holds ``severity``, ``webhook`` (the url, or None), ``value``, ``context`` (the
    observation's details) and the delivery flags ``open_posted`` / ``resolve_posted``.
    """

    rule: str
    key: str
    state: Literal["open", "resolved"]
    first_seen: datetime
    last_seen: datetime
    resolved_at: datetime | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def undelivered(self) -> bool:
        """True while a webhook post (open, or resolve of a resolved alert) is still owed."""
        if not self.details.get("open_posted", False):
            return True
        return self.state == "resolved" and not self.details.get("resolve_posted", False)


@runtime_checkable
class AlertStore(Protocol):
    """Alert state; the single source of truth, so a restart loses nothing."""

    def open_alerts(self) -> list[AlertRecord]: ...

    def undelivered(self) -> list[AlertRecord]: ...

    def open(self, record: AlertRecord) -> bool:
        """Insert an open alert; False if one is already open for (rule, key)."""
        ...

    def touch(self, rule: str, key: str, now: datetime, patch: dict[str, Any]) -> None:
        """Update last_seen and merge ``patch`` into details of the open alert."""
        ...

    def resolve(self, rule: str, key: str, now: datetime, patch: dict[str, Any]) -> None:
        """Mark the open alert resolved at ``now`` and merge ``patch`` into details."""
        ...

    def mark_posted(self, record: AlertRecord, what: Literal["open", "resolve"]) -> None:
        """Record that the ``what`` webhook post was delivered."""
        ...

    def streaks(self) -> dict[tuple[str, str], int]:
        """Consecutive breaching cycles per ``(rule, key)`` of rules waiting for ``for``."""
        ...

    def save_streaks(
        self,
        changed: Mapping[tuple[str, str], int],
        cleared: Collection[tuple[str, str]],
        now: datetime,
    ) -> None:
        """Upsert the ``changed`` counts and delete the ``cleared`` ones."""
        ...


_COLS = "rule, key, state, first_seen, last_seen, resolved_at, details"
_UNDELIVERED = (
    "(coalesce((details->>'open_posted')::boolean, false) = false"
    " OR (state = 'resolved' AND coalesce((details->>'resolve_posted')::boolean, false) = false))"
)


_STREAKS_SQL = "SELECT rule, key, breaches FROM monitoring.streaks"
_STREAK_UPSERT = (
    "INSERT INTO monitoring.streaks (rule, key, breaches, updated_at) VALUES (%s, %s, %s, %s)"
    " ON CONFLICT (rule, key) DO UPDATE SET breaches = EXCLUDED.breaches,"
    " updated_at = EXCLUDED.updated_at"
)
_STREAK_DELETE = "DELETE FROM monitoring.streaks WHERE rule = %s AND key = %s"


class PostgresAlertStore:
    """``AlertStore`` over ``monitoring.alerts`` (connect as ``monitor_role``, autocommit)."""

    def __init__(self, conn: psycopg.Connection[Any]) -> None:
        self._conn = conn

    @staticmethod
    def _record(row: tuple[Any, ...]) -> AlertRecord:
        return AlertRecord(*row)

    def open_alerts(self) -> list[AlertRecord]:
        rows = self._conn.execute(
            f"SELECT {_COLS} FROM monitoring.alerts WHERE state = 'open'"
        ).fetchall()
        return [self._record(r) for r in rows]

    def undelivered(self) -> list[AlertRecord]:
        rows = self._conn.execute(
            f"SELECT {_COLS} FROM monitoring.alerts WHERE {_UNDELIVERED} ORDER BY first_seen"
        ).fetchall()
        return [self._record(r) for r in rows]

    def open(self, record: AlertRecord) -> bool:
        cur = self._conn.execute(
            "INSERT INTO monitoring.alerts (rule, key, state, first_seen, last_seen, details)"
            " VALUES (%s, %s, 'open', %s, %s, %s) ON CONFLICT DO NOTHING",
            (record.rule, record.key, record.first_seen, record.last_seen, Jsonb(record.details)),
        )
        return cur.rowcount == 1

    def touch(self, rule: str, key: str, now: datetime, patch: dict[str, Any]) -> None:
        self._conn.execute(
            "UPDATE monitoring.alerts SET last_seen = %s, details = details || %s"
            " WHERE rule = %s AND key = %s AND state = 'open'",
            (now, Jsonb(patch), rule, key),
        )

    def resolve(self, rule: str, key: str, now: datetime, patch: dict[str, Any]) -> None:
        self._conn.execute(
            "UPDATE monitoring.alerts SET state = 'resolved', resolved_at = %s, last_seen = %s,"
            " details = details || %s WHERE rule = %s AND key = %s AND state = 'open'",
            (now, now, Jsonb(patch), rule, key),
        )

    def mark_posted(self, record: AlertRecord, what: Literal["open", "resolve"]) -> None:
        self._conn.execute(
            "UPDATE monitoring.alerts SET details = details || %s"
            " WHERE rule = %s AND key = %s AND first_seen = %s",
            (Jsonb({f"{what}_posted": True}), record.rule, record.key, record.first_seen),
        )

    def streaks(self) -> dict[tuple[str, str], int]:
        rows = self._conn.execute(_STREAKS_SQL).fetchall()
        return {(rule, key): breaches for rule, key, breaches in rows}

    def save_streaks(
        self,
        changed: Mapping[tuple[str, str], int],
        cleared: Collection[tuple[str, str]],
        now: datetime,
    ) -> None:
        with self._conn.cursor() as cur:
            if changed:
                cur.executemany(_STREAK_UPSERT, [(r, k, n, now) for (r, k), n in changed.items()])
            if cleared:
                cur.executemany(_STREAK_DELETE, list(cleared))


class InMemoryAlertStore:
    """Test double with the same semantics as ``PostgresAlertStore``."""

    def __init__(self) -> None:
        self.rows: list[AlertRecord] = []
        self._streaks: dict[tuple[str, str], int] = {}

    def _find(self, rule: str, key: str) -> int | None:
        for i, r in enumerate(self.rows):
            if r.rule == rule and r.key == key and r.state == "open":
                return i
        return None

    def open_alerts(self) -> list[AlertRecord]:
        return [r for r in self.rows if r.state == "open"]

    def undelivered(self) -> list[AlertRecord]:
        return [r for r in self.rows if r.undelivered]

    def open(self, record: AlertRecord) -> bool:
        if self._find(record.rule, record.key) is not None:
            return False
        self.rows.append(record)
        return True

    def touch(self, rule: str, key: str, now: datetime, patch: dict[str, Any]) -> None:
        i = self._find(rule, key)
        if i is not None:
            r = self.rows[i]
            self.rows[i] = replace(r, last_seen=now, details={**r.details, **patch})

    def resolve(self, rule: str, key: str, now: datetime, patch: dict[str, Any]) -> None:
        i = self._find(rule, key)
        if i is not None:
            r = self.rows[i]
            self.rows[i] = replace(
                r, state="resolved", resolved_at=now, last_seen=now, details={**r.details, **patch}
            )

    def mark_posted(self, record: AlertRecord, what: Literal["open", "resolve"]) -> None:
        for i, r in enumerate(self.rows):
            if (r.rule, r.key, r.first_seen) == (record.rule, record.key, record.first_seen):
                self.rows[i] = replace(r, details={**r.details, f"{what}_posted": True})

    def streaks(self) -> dict[tuple[str, str], int]:
        return dict(self._streaks)

    def save_streaks(
        self,
        changed: Mapping[tuple[str, str], int],
        cleared: Collection[tuple[str, str]],
        now: datetime,
    ) -> None:
        self._streaks.update(changed)
        for item in cleared:
            self._streaks.pop(item, None)
