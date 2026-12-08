"""The ``Check`` protocol, the ``Observation`` every check returns, and the per-cycle specs."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

import psycopg
from pydantic import ValidationError

from peyto.specs.loading import spec_grid
from peyto.specs.model import ForecastSpec
from peyto.specs.store import SpecStore
from peyto.timegrid import GridError, TimeGrid

__all__ = ["Check", "LoadedSpec", "Observation", "stored_specs"]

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


@dataclass(frozen=True)
class LoadedSpec:
    """A stored spec (its latest version) with its time grid, loaded once per monitor cycle."""

    spec: ForecastSpec
    grid: TimeGrid
    version: int

    @property
    def name(self) -> str:
        return self.spec.metadata.name


@runtime_checkable
class Check(Protocol):
    """A monitoring check: pure SQL reads (connect as ``monitor_role``), no writes."""

    #: Metric names this check can emit; absent keys of these metrics count as recovered.
    names: tuple[str, ...]

    def run(
        self, conn: psycopg.Connection[Any], now: datetime, specs: Sequence[LoadedSpec]
    ) -> list[Observation]:
        """Measure at ``now`` over this cycle's ``specs``; only keys worth reporting need to be
        returned."""
        ...


def stored_specs(conn: psycopg.Connection[Any]) -> list[LoadedSpec]:
    """The latest version of every stored spec with its grid. A spec whose content no longer
    validates, or whose grid cannot be built, is logged and skipped."""
    out: list[LoadedSpec] = []
    for stored in SpecStore().list(conn):
        try:
            spec = stored.to_spec()
            out.append(LoadedSpec(spec, spec_grid(conn, spec), stored.version))
        except (ValidationError, ValueError, LookupError, GridError) as exc:
            log.warning("skipping spec %s: %s", stored.name, exc)
    return out
