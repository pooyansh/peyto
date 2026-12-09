"""What decay-fired and cron-fired retrains share: payload, chain keys, RET-5 and in-flight check.

One place builds the train/backtest payload from a spec's stored ``RetrainRule``, so a retrain
behaves the same however it was fired, and one place decides RET-5 (one retrain per spec: a
``full`` rule beats an ``incremental`` one, ties go to the first).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import psycopg

from peyto.specs.model import RetrainRule
from peyto.timegrid import format_duration

__all__ = [
    "KEY_PREFIX",
    "cron_chain_key",
    "decay_chain_key",
    "in_flight",
    "retrain_payload",
    "window_text",
    "winner",
]

KEY_PREFIX = "retrain"

_IN_FLIGHT_SQL = (
    "SELECT 1 FROM core.jobs WHERE spec_name = %s AND starts_with(idempotency_key, %s)"
    " AND state IN ('PENDING', 'RUNNING') LIMIT 1"
)


def window_text(window: Any) -> str | None:
    """A rule's window as ``'all'``, a duration such as ``'30d'``, or None when unset."""
    if window is None or isinstance(window, str):
        return window
    return format_duration(window)


def retrain_payload(
    rule: RetrainRule, trigger: Literal["decay", "cron"], last_origin: datetime | None = None
) -> dict[str, Any]:
    """The job payload (shared by backtest and train) of ``rule`` fired by ``trigger``."""
    payload: dict[str, Any] = {
        "retrain": True,
        "trigger": trigger,
        "rule": rule.name,
        "strategy": rule.strategy,
        "promotion": rule.promotion,
    }
    if last_origin is not None:
        payload["last_origin"] = last_origin.isoformat()
    if rule.budget is not None:
        payload["budget"] = rule.budget
    if rule.replay is not None:
        payload["replay"] = rule.replay
    window = window_text(rule.window)
    if window is not None:
        payload["window"] = window
    return payload


def decay_chain_key(spec: str, rule: str, last_origin: datetime) -> str:
    """``retrain:<spec>:<rule>:<last evaluated origin>``."""
    return f"{KEY_PREFIX}:{spec}:{rule}:{last_origin.isoformat()}"


def cron_chain_key(spec: str, rule: str, instant: datetime) -> str:
    """``retrain:<spec>:cron:<rule>:<scheduled instant>``."""
    return f"{KEY_PREFIX}:{spec}:cron:{rule}:{instant.astimezone(UTC).isoformat()}"


def winner[T](contenders: Sequence[T], strategy: Callable[[T], str | None]) -> T:
    """RET-5: a ``full`` contender wins over an ``incremental`` one; ties go to the first."""
    return next((c for c in contenders if strategy(c) == "full"), contenders[0])


def in_flight(conn: psycopg.Connection[Any], spec: str) -> bool:
    """Whether a retrain job of ``spec`` (any trigger) is PENDING or RUNNING."""
    return conn.execute(_IN_FLIGHT_SQL, (spec, f"{KEY_PREFIX}:{spec}:")).fetchone() is not None
