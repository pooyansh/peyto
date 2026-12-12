"""In-memory spec and model cache for online serving.

Per spec the cache serves the latest stored spec version with its grid and at most three model
versions: the champion, the previous champion and one optional preload. Specs and models are
loaded in :meth:`ModelCache.refresh` (never on the request path) and published together by
replacing one immutable mapping, so a reader sees one spec version paired with its models,
never a mix.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from psycopg_pool import ConnectionPool

from peyto.contracts import Forecaster
from peyto.promotion.service import ALIAS_PREVIOUS
from peyto.registry import (
    DependencyCheckFailed,
    DependencyMismatch,
    DepsPolicy,
    PluginNotInstalled,
    load_checked,
)
from peyto.registry.port import ALIAS_CHAMPION, MODEL_IMAGE_TAG, ModelRegistry
from peyto.specs.loading import load_spec_with_grid
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid

__all__ = [
    "MAX_VERSIONS_PER_SPEC",
    "ImageOnlyModel",
    "LoadedModel",
    "ModelCache",
    "ModelLoader",
    "ServedSpec",
    "SpecLoader",
    "UnknownSpec",
    "VersionNotServed",
    "postgres_spec_loader",
    "registry_loader",
]

logger = logging.getLogger(__name__)

MAX_VERSIONS_PER_SPEC = 3


@dataclass(frozen=True)
class LoadedModel:
    """A served model version.

    Attributes:
        version: Registry version number.
        model: The restored forecaster.
        plugin: Plugin name.
        params: Plugin parameters recorded in the artifact.
    """

    version: int
    model: Forecaster
    plugin: str
    params: Mapping[str, Any]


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
"""Loads the latest stored version of a spec; called only from :meth:`ModelCache.refresh`."""


def postgres_spec_loader(pool: ConnectionPool[Any]) -> SpecLoader:
    """Loader that reads the latest stored version of a spec through the pool (serve_role)."""

    def load(name: str) -> ServedSpec:
        with pool.connection() as conn:
            stored, spec, grid = load_spec_with_grid(conn, name)
        return ServedSpec(stored.version, spec, grid)

    return load


SpecLister = Callable[[], Sequence[str]]
"""Names of every stored spec; used when the served specs are not listed explicitly."""


def postgres_spec_lister(pool: ConnectionPool[Any]) -> SpecLister:
    """Lister of every stored spec name through the pool (serve_role)."""

    def names() -> Sequence[str]:
        with pool.connection() as conn:
            return [r[0] for r in conn.execute("SELECT name FROM core.specs ORDER BY name")]

    return names


class UnknownSpec(LookupError):
    """The spec is not one of the served specs (the API answers 404)."""


ModelLoader = Callable[[str, int], LoadedModel]
"""Loads ``(spec, version)``; called only from :meth:`ModelCache.refresh`."""


class ImageOnlyModel(Exception):
    """The version was trained in a model image and its plugin is not installed here.

    Online serving runs models in-process in v1, so such a version cannot be served.
    """

    def __init__(self, image: str) -> None:
        self.image = image
        super().__init__(f"needs model image {image}; online serving runs in-process (I-23)")


class VersionNotServed(LookupError):
    """The requested version is not loaded for the spec (the API answers 409)."""

    def __init__(self, spec: str, version: int | None, allowed: tuple[int, ...]) -> None:
        self.spec = spec
        self.version = version
        self.allowed = allowed
        what = "no champion" if version is None else f"version {version} is not served"
        super().__init__(f"spec {spec!r}: {what}; allowed versions: {list(allowed)}")


def registry_loader(registry: ModelRegistry, deps_policy: DepsPolicy = "warn") -> ModelLoader:
    """Loader that restores a version through the registry (model name = spec name).

    Under ``deps_policy="refuse"`` a version whose plugin dependencies drifted from the
    registered ones raises ``DependencyMismatch``, so it is not served. A version trained in a
    model image whose plugin is not installed raises ``ImageOnlyModel``.
    """

    def load(spec: str, version: int) -> LoadedModel:
        try:
            loaded = load_checked(registry, spec, version, deps_policy)
        except PluginNotInstalled as exc:
            image = registry.get_version(spec, version).tags.get(MODEL_IMAGE_TAG)
            if image:
                raise ImageOnlyModel(image) from exc
            raise
        return LoadedModel(
            version=version,
            model=loaded.forecaster,
            plugin=loaded.artifact.plugin,
            params=loaded.artifact.params,
        )

    return load


@dataclass(frozen=True)
class _SpecState:
    served: ServedSpec
    champion: int | None
    models: Mapping[int, LoadedModel]


_Snapshot = Mapping[str, _SpecState]


class ModelCache:
    """Champion, previous champion and optional preload per served spec.

    The champion is required and loaded on its own: when it cannot be loaded the spec keeps its
    previous state. The previous champion (the registry's ``@previous_champion`` alias) and the
    preload are best effort: one that cannot be loaded is logged and skipped.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        specs: tuple[str, ...],
        spec_loader: SpecLoader,
        *,
        loader: ModelLoader | None = None,
        preload: Mapping[str, int] | None = None,
        spec_lister: SpecLister | None = None,
    ) -> None:
        self._registry = registry
        self._specs = specs
        self._spec_lister = spec_lister
        self._spec_loader = spec_loader
        self._loader = loader if loader is not None else registry_loader(registry)
        self._preload = dict(preload or {})
        self._snapshot: _Snapshot = MappingProxyType({})
        self._refreshed = False
        self._refused: set[tuple[str, str]] = set()
        self._refusals: Mapping[str, str] = MappingProxyType({})
        self._listed = False
        self._refresh_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def serves(self, spec: str) -> bool:
        """True when ``spec`` is among the served specs (with a lister: as of the last refresh)."""
        return spec in self._specs

    def get(self, spec: str, version: int | None = None) -> LoadedModel:
        """The loaded model for ``spec``; ``version=None`` means the champion.

        Raises:
            VersionNotServed: If the version (or a champion) is not loaded.
        """
        state = self._snapshot.get(spec)
        if state is None:
            raise VersionNotServed(spec, version, ())
        return self._model(spec, state, version)

    def get_served(self, spec: str, version: int | None = None) -> tuple[ServedSpec, LoadedModel]:
        """The served spec and one of its models, from the same snapshot.

        Raises:
            UnknownSpec: If ``spec`` is not served by this process.
            VersionNotServed: If the version (or a champion) is not loaded.
        """
        if not self.serves(spec):
            raise UnknownSpec(f"spec {spec!r} is not served; served: {list(self._specs)}")
        state = self._snapshot.get(spec)
        if state is None:
            raise VersionNotServed(spec, version, ())
        return state.served, self._model(spec, state, version)

    @staticmethod
    def _model(spec: str, state: _SpecState, version: int | None) -> LoadedModel:
        wanted = state.champion if version is None else version
        model = state.models.get(wanted) if wanted is not None else None
        if model is None:
            raise VersionNotServed(spec, version, tuple(sorted(state.models)))
        return model

    def refusals(self) -> Mapping[str, str]:
        """Why a spec's champion is not served, for the specs whose last refresh refused it."""
        return self._refusals

    def versions(self, spec: str) -> tuple[int, ...]:
        """Loaded versions of ``spec``, ascending (empty if unknown)."""
        state = self._snapshot.get(spec)
        return tuple(sorted(state.models)) if state else ()

    def ready(self) -> bool:
        """True when every served spec has a champion loaded.

        With a spec lister, a stored spec without a champion yet does not block readiness (its
        requests answer 503); the cache is ready once a refresh has listed the specs successfully
        at least once.
        """
        if self._spec_lister is not None:
            return self._refreshed and self._listed
        snapshot = self._snapshot
        return all(
            (state := snapshot.get(spec)) is not None
            and state.champion is not None
            and state.champion in state.models
            for spec in self._specs
        )

    def refresh(self) -> None:
        """Reload specs, resolve aliases, load new versions and atomically publish the result.

        A spec whose refresh fails (its spec, or its champion) keeps its previously served state.
        """
        with self._refresh_lock:
            self._discover()
            old = self._snapshot
            new: dict[str, _SpecState] = {}
            refusals: dict[str, str] = {}
            for spec in self._specs:
                state = self._refresh_spec(spec, old.get(spec), refusals)
                if state is not None:
                    new[spec] = state
            self._snapshot = MappingProxyType(new)
            self._refusals = MappingProxyType(refusals)
            self._refreshed = True

    def _discover(self) -> None:
        """With a lister, the served specs are the stored ones; on failure keep the last list."""
        if self._spec_lister is None:
            return
        try:
            self._specs = tuple(self._spec_lister())
            self._listed = True
        except Exception:
            logger.exception("cannot list the stored specs; keeping the previous list")

    def _refresh_spec(
        self, spec: str, old: _SpecState | None, refusals: dict[str, str]
    ) -> _SpecState | None:
        loaded = old.models if old is not None else {}
        try:
            served = self._spec_loader(spec)
            champion = self._registry.resolve(spec, ALIAS_CHAMPION)
            if champion is None:
                raise LookupError(f"spec {spec!r} has no @{ALIAS_CHAMPION}")
            models = {champion: self._load(spec, champion, loaded)}
        except (DependencyMismatch, DependencyCheckFailed, ImageOnlyModel) as exc:
            self._log_refused(spec, exc)
            refusals[spec] = str(exc)
            return old
        except Exception:
            logger.exception("refresh of spec %r failed; keeping previous state", spec)
            return old
        for version in self._extras(spec):
            if version in models or len(models) >= MAX_VERSIONS_PER_SPEC:
                continue
            try:
                models[version] = self._load(spec, version, loaded)
            except (DependencyMismatch, DependencyCheckFailed, ImageOnlyModel) as exc:
                self._log_refused(spec, exc)
            except Exception:
                logger.exception("cannot load version %s of spec %r; skipping it", version, spec)
        return _SpecState(served, champion, MappingProxyType(models))

    def _log_refused(self, spec: str, exc: Exception) -> None:
        """One warning (no traceback) per refused version, not one per refresh tick."""
        key = (spec, str(exc))
        if key not in self._refused:
            self._refused.add(key)
            logger.warning("spec %r: %s; not served", spec, exc)

    def _load(self, spec: str, version: int, loaded: Mapping[int, LoadedModel]) -> LoadedModel:
        held = loaded.get(version)
        return held if held is not None else self._loader(spec, version)

    def _extras(self, spec: str) -> list[int]:
        """The versions to serve besides the champion: ``@previous_champion``, then the preload."""
        extras: list[int] = []
        try:
            previous = self._registry.resolve(spec, ALIAS_PREVIOUS)
        except Exception:
            logger.exception("cannot resolve @%s of spec %r; skipping it", ALIAS_PREVIOUS, spec)
            previous = None
        for version in (previous, self._preload.get(spec)):
            if version is not None:
                extras.append(version)
        return extras

    def start(self, interval: float) -> None:
        """Refresh once now, then every ``interval`` seconds on a background thread."""
        if self._thread is not None:
            raise RuntimeError("cache already started")
        self.refresh()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(interval,), name="model-cache-refresh", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the background thread (no-op if not started)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def _run(self, interval: float) -> None:
        while not self._stop.wait(interval):
            try:
                self.refresh()
            except Exception:
                logger.exception("model cache refresh failed; keeping previous mapping")
