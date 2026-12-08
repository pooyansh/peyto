"""The ``Check`` protocol and the ``Observation`` every check returns."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

import psycopg
from pydantic import ValidationError

from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore

__all__ = ["Check", "Observation", "stored_specs"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Observation:
    """One measured value of a check.

    Attributes:
        check: The check's metric name (rules match on it).
        key: What was measured (``spec/kind``, ``spec/origin``, a queue); alerts are per key.
        value: The measured value, or None when there is nothing to measure (e.g. never
            materialized); rules with a threshold then fall back to ``breached``.
        breached: Whether the check's own default threshold is crossed. A rule with an
            explicit ``threshold`` overrides this.
        details: JSON-serialisable context for the alert and ``monitoring.data_checks``.
        spec: Owning spec, or ``""`` for cross-spec observations (recorded in ``data_checks``).
    """

    check: str
    key: str
    value: float | None
    breached: bool
    details: dict[str, Any] = field(default_factory=dict)
    spec: str = ""


@runtime_checkable
class Check(Protocol):
    """A monitoring check: pure SQL reads (connect as ``monitor_role``), no writes."""

    #: Metric names this check can emit; absent keys of these metrics count as recovered.
    names: tuple[str, ...]

    def run(self, conn: psycopg.Connection[Any], now: datetime) -> list[Observation]:
        """Measure at ``now``; only keys worth reporting need to be returned."""
        ...


def stored_specs(conn: psycopg.Connection[Any]) -> list[ForecastSpec]:
    """The latest version of every stored spec; one whose content no longer validates is
    logged and skipped."""
    out: list[ForecastSpec] = []
    for version in SpecStore().list(conn):
        try:
            out.append(version.to_spec())
        except ValidationError:
            log.warning("skipping spec %s: stored content is invalid", version.name)
    return out
