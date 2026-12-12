"""The plugins a deployment can run: installed ones and ones that live in model images.

A plugin installed in this image is described by its class. A plugin that only exists in a model
image is described by its ``core.model_images`` row, which the build recorded from the image's own
``describe``. Both are exposed as :class:`PluginInfo`, so validation, handlers and the promotion
gate never need the plugin class unless they run the model in-process.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import psycopg
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from peyto.contracts import Capabilities, Forecaster
from peyto.executor.port import ImageRef
from peyto.plugins.discovery import discover_plugins
from peyto.retrain import supports_incremental
from peyto.runner.contract import ContractError, check_contract

__all__ = ["CACHE_TTL_SECONDS", "PluginCatalog", "PluginInfo"]

CACHE_TTL_SECONDS = 60.0
_COLUMNS = (
    "ref, plugin, plugin_version, capabilities, params_schema, retrain_strategies, contract,"
    " conformance"
)
_ACTIVE = "FROM core.model_images WHERE retired_at IS NULL"
_ANY = "FROM core.model_images WHERE true"


@dataclass(frozen=True)
class PluginInfo:
    """What the platform needs to know about a plugin, wherever it lives.

    Attributes:
        name: Plugin name.
        version: Plugin version.
        capabilities: What the model can do.
        params_schema: JSON schema of the plugin's params.
        incremental: Whether the plugin can continue training from a parent version.
        conformance: ``passed`` or ``failed`` for an image (recorded at build time); None for an
            installed plugin, whose conformance is computed lazily where needed.
        image: The model image providing the plugin; None for an installed plugin.
        contract: The runner contract version of the image; None for an installed plugin.
        cls: The plugin class; set for an installed plugin only.
    """

    name: str
    version: str
    capabilities: Capabilities
    params_schema: Mapping[str, Any]
    incremental: bool
    conformance: Literal["passed", "failed"] | None = None
    image: ImageRef | None = None
    contract: str | None = None
    cls: type[Forecaster] | None = None

    @classmethod
    def from_class(cls, plugin: type[Forecaster]) -> PluginInfo:
        """The info of an installed plugin class."""
        return cls(
            name=plugin.name,
            version=plugin.version,
            capabilities=plugin.capabilities,
            params_schema=plugin.params_schema.model_json_schema(),
            incremental=supports_incremental(plugin),
            cls=plugin,
        )


def _from_row(row: Sequence[Any]) -> PluginInfo | None:
    """The info of one catalog row; None when its contract major is not supported here."""
    ref, name, version, capabilities, schema, strategies, contract, conformance = row
    try:
        check_contract(contract)
    except ContractError:
        return None
    return PluginInfo(
        name=name,
        version=version,
        capabilities=Capabilities.from_json(capabilities),
        params_schema=schema,
        incremental="incremental" in strategies,
        conformance=conformance,
        image=ImageRef.parse(ref),
        contract=contract,
    )


def _discover_installed() -> Mapping[str, type[Forecaster]]:
    return discover_plugins()  # looked up at call time, so tests can replace it


class PluginCatalog:
    """Installed plugins plus the active rows of ``core.model_images``.

    Args:
        connect: Opens a connection on the app DSN.
        discover: Lists the installed plugins by name.
        ttl: Seconds a read of the image list stays valid.
        clock: Monotonic seconds, replaceable in tests.
    """

    def __init__(
        self,
        connect: Callable[[], psycopg.Connection[Any]],
        *,
        discover: Callable[[], Mapping[str, type[Forecaster]]] | None = None,
        ttl: float = CACHE_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._connect = connect
        self._discover = discover or _discover_installed
        self._ttl = ttl
        self._clock = clock
        self._cached: list[PluginInfo] | None = None
        self._read_at = 0.0

    def classes(self) -> dict[str, type[Forecaster]]:
        """Every installed plugin class by name."""
        return dict(self._discover())

    def installed(self) -> dict[str, PluginInfo]:
        """Every installed plugin by name."""
        return {name: PluginInfo.from_class(cls) for name, cls in self._discover().items()}

    def installed_info(self, name: str, version: str | None = None) -> PluginInfo | None:
        """The installed plugin ``name`` (at exactly ``version`` when given), else None."""
        cls = self._discover().get(name)
        if cls is None or (version is not None and cls.version != version):
            return None
        return PluginInfo.from_class(cls)

    def images(self, plugin: str | None = None) -> list[PluginInfo]:
        """Active image-provided plugins, newest first, optionally of one plugin.

        Retired rows and rows of an unsupported contract major are skipped. The list is cached
        for the TTL.
        """
        now = self._clock()
        if self._cached is None or now - self._read_at >= self._ttl:
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT {_COLUMNS} {_ACTIVE} ORDER BY created_at DESC, ref"
                ).fetchall()
            infos = (_from_row(row) for row in rows)
            self._cached = [info for info in infos if info is not None]
            self._read_at = now
        return [i for i in self._cached if plugin is None or i.name == plugin]

    def newest_image(self, name: str, version_spec: str = "") -> PluginInfo | None:
        """The newest active image of ``name`` whose plugin version satisfies ``version_spec``."""
        try:
            specifier = SpecifierSet(version_spec)
        except InvalidSpecifier:
            return None
        for info in self.images(name):
            try:
                if Version(info.version) in specifier:
                    return info
            except InvalidVersion:
                continue
        return None

    def image(self, ref: ImageRef | str, *, include_retired: bool = False) -> PluginInfo | None:
        """The plugin in image ``ref`` (read fresh, not cached).

        None unless the row is active; with ``include_retired`` a retired image is found too,
        for a job that was pinned to it before it was retired.
        """
        scope = _ANY if include_retired else _ACTIVE
        with self._connect() as conn:
            row = conn.execute(f"SELECT {_COLUMNS} {scope} AND ref = %s", (str(ref),)).fetchone()
        return None if row is None else _from_row(row)
