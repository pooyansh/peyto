"""The specs this process serves: latest stored version and its time grid, refreshed on a TTL."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import psycopg

from peyto.specs.loading import load_spec_with_grid
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid

__all__ = ["ServedSpec", "SpecCatalog", "SpecLoader", "UnknownSpec", "postgres_loader"]

CONNECT_TIMEOUT_S = 3


class UnknownSpec(LookupError):
    """The spec is not one of the served specs (the API answers 404)."""


@dataclass(frozen=True)
class ServedSpec:
    """A stored spec version with its grid.

    Attributes:
        version: Spec version number.
        spec: The validated spec.
        grid: The spec's time grid (named calendars read from Postgres).
    """

    version: int
    spec: ForecastSpec
    grid: TimeGrid


SpecLoader = Callable[[str], ServedSpec]


def postgres_loader(dsn: str) -> SpecLoader:
    """Loader that reads the latest stored version of a spec through ``dsn`` (serve_role)."""

    def load(name: str) -> ServedSpec:
        with psycopg.connect(dsn, connect_timeout=CONNECT_TIMEOUT_S) as conn:
            stored, spec, grid = load_spec_with_grid(conn, name)
            conn.rollback()
        return ServedSpec(stored.version, spec, grid)

    return load


class SpecCatalog:
    """Served specs, loaded on first use and reloaded when older than ``ttl`` seconds.

    A failed reload keeps serving the previous entry, so a database blip does not take the
    endpoint down; a spec that never loaded raises the loader's error.

    Args:
        names: Names of the served specs.
        loader: Loads one spec by name.
        ttl: Seconds an entry is reused.
        monotonic: Time source in seconds (injectable for tests).
    """

    def __init__(
        self,
        names: Sequence[str],
        loader: SpecLoader,
        *,
        ttl: float,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._names = tuple(names)
        self._loader = loader
        self._ttl = ttl
        self._monotonic = monotonic
        self._entries: dict[str, tuple[float, ServedSpec]] = {}
        self._lock = threading.Lock()

    @property
    def names(self) -> tuple[str, ...]:
        """The served spec names."""
        return self._names

    def get(self, name: str) -> ServedSpec:
        """The served spec ``name``.

        Raises:
            UnknownSpec: If ``name`` is not served.
            Exception: Whatever the loader raises when nothing was ever loaded for ``name``.
        """
        if name not in self._names:
            raise UnknownSpec(f"spec {name!r} is not served; served: {list(self._names)}")
        with self._lock:
            now = self._monotonic()
            held = self._entries.get(name)
            if held is not None and now - held[0] < self._ttl:
                return held[1]
            try:
                served = self._loader(name)
            except (psycopg.Error, OSError, LookupError):
                if held is None:
                    raise
                return held[1]
            self._entries[name] = (now, served)
            return served
