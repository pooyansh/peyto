"""The champion comes from ``core.promotions``, not from the registry's ``@champion`` alias.

The MLflow alias can be written by anything that reaches MLflow, so it is only a mirror. The
source of truth is the ``to_version`` of the latest DONE promotion or rollback row, which only
the approver-guarded API writes. :class:`DbChampionRegistry` wraps a registry so that
``resolve(name, "champion")`` answers from the database; every other call goes to the wrapped
registry. When the alias disagrees with the database a warning is logged and the database wins.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from contextlib import closing
from typing import TYPE_CHECKING, Any

import psycopg

from peyto.contracts import ArtifactManifest
from peyto.registry.port import (
    ALIAS_CHAMPION,
    FetchedArtifact,
    ModelRegistry,
    ModelVersion,
    RegistrationManifest,
)

if TYPE_CHECKING:
    from peyto.registry.loader import LoadedModel

__all__ = [
    "DbChampionRegistry",
    "champion_lookup_from_pool",
    "db_champion",
    "postgres_champion_lookup",
]

logger = logging.getLogger(__name__)
COMPARE_EVERY_SECONDS = 60.0

_LATEST_DONE_SQL = (
    "SELECT to_version FROM core.promotions WHERE model_name = %s AND state = 'DONE' "
    "ORDER BY created_at DESC, finished_at DESC NULLS FIRST LIMIT 1"
)


def db_champion(conn: psycopg.Connection[Any], name: str) -> int | None:
    """The champion of ``name`` per the audit trail: the latest DONE row's ``to_version``."""
    with conn.cursor() as cur:
        cur.execute(_LATEST_DONE_SQL, (name,))
        row = cur.fetchone()
    conn.commit()
    return int(row[0]) if row is not None else None


def postgres_champion_lookup(
    connect: Callable[[], psycopg.Connection[Any]],
) -> Callable[[str], int | None]:
    """A champion lookup that opens a short-lived connection per call."""

    def lookup(name: str) -> int | None:
        with closing(connect()) as conn:
            return db_champion(conn, name)

    return lookup


class DbChampionRegistry:
    """A registry whose ``@champion`` is the database's champion; everything else is delegated."""

    def __init__(
        self,
        inner: ModelRegistry,
        lookup: Callable[[str], int | None],
        *,
        compare_every: float = COMPARE_EVERY_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self._lookup = lookup
        self._compare_every = compare_every
        self._clock = clock
        self._warned: set[tuple[str, int | None, int | None]] = set()
        self._compared: dict[str, float] = {}
        self._unreadable: set[str] = set()

    def mirror_champion(self, name: str) -> int | None:
        """The registry's own ``@champion`` alias (a mirror; the audit decides)."""
        return self._inner.resolve(name, ALIAS_CHAMPION)

    def resolve(self, name: str, alias: str) -> int | None:
        """The DB champion for ``@champion``; the wrapped registry's answer for other aliases."""
        if alias != ALIAS_CHAMPION:
            return self._inner.resolve(name, alias)
        champion = self._lookup(name)
        self._compare(name, champion)
        return champion

    def _compare(self, name: str, champion: int | None) -> None:
        """Warn when the alias differs; at most once per ``compare_every`` seconds per model."""
        now = self._clock()
        last = self._compared.get(name)
        if last is not None and now - last < self._compare_every:
            return
        self._compared[name] = now
        try:
            mirrored = self.mirror_champion(name)
        except Exception:
            if name not in self._unreadable:  # once per outage, not once per call
                self._unreadable.add(name)
                logger.warning("cannot read @%s of %r from the registry", ALIAS_CHAMPION, name)
            return
        self._unreadable.discard(name)
        key = (name, champion, mirrored)
        if mirrored != champion and key not in self._warned:
            self._warned.add(key)
            logger.warning(
                "registry @%s of %r is %s but the promotion audit says %s; using the audit "
                "(someone may have moved the alias outside the promotion workflow)",
                ALIAS_CHAMPION,
                name,
                mirrored,
                champion,
            )

    def register(
        self,
        name: str,
        model_dir: str,
        artifact: ArtifactManifest,
        manifest: RegistrationManifest,
        metrics: Mapping[str, float],
    ) -> int:
        """See :meth:`ModelRegistry.register`."""
        return self._inner.register(name, model_dir, artifact, manifest, metrics)

    def set_alias(self, name: str, alias: str, version: int) -> None:
        """See :meth:`ModelRegistry.set_alias`."""
        self._inner.set_alias(name, alias, version)

    def delete_alias(self, name: str, alias: str) -> None:
        """See :meth:`ModelRegistry.delete_alias`."""
        self._inner.delete_alias(name, alias)

    def get_version(self, name: str, version: int) -> ModelVersion:
        """See :meth:`ModelRegistry.get_version`."""
        return self._inner.get_version(name, version)

    def metrics(self, name: str, version: int) -> Mapping[str, float]:
        """See :meth:`ModelRegistry.metrics`."""
        return self._inner.metrics(name, version)

    def requirements(self, name: str, version: int) -> tuple[str, ...]:
        """See :meth:`ModelRegistry.requirements`."""
        return self._inner.requirements(name, version)

    def list_versions(self, name: str) -> tuple[ModelVersion, ...]:
        """See :meth:`ModelRegistry.list_versions`."""
        return self._inner.list_versions(name)

    def set_tag(self, name: str, version: int, key: str, value: str) -> None:
        """See :meth:`ModelRegistry.set_tag`."""
        self._inner.set_tag(name, version, key, value)

    def fetch_artifact(self, name: str, version: int) -> FetchedArtifact:
        """See :meth:`ModelRegistry.fetch_artifact`."""
        return self._inner.fetch_artifact(name, version)

    def load(
        self, name: str, version: int, *, plugins: Mapping[str, type[Any]] | None = None
    ) -> LoadedModel:
        """See :meth:`ModelRegistry.load`."""
        return self._inner.load(name, version, plugins=plugins)


def champion_lookup_from_pool(pool: Any) -> Callable[[str], int | None]:
    """A champion lookup that borrows a connection from a ``psycopg_pool`` pool."""

    def lookup(name: str) -> int | None:
        with pool.connection() as conn:
            return db_champion(conn, name)

    return lookup
