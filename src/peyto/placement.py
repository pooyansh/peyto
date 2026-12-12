"""Where a model runs (D4): in the worker's process, or in a model image.

**A fit** (a train, and the candidate of a backtest) runs in a container only when it needs one:
its plugin (at a version the spec accepts) is not installed here, the spec pins ``model.image``,
or its ``model.compute`` profile is isolated. Otherwise it runs in-process and the version
records no image. The image is chosen once, when the job is created, and travels in the job
payload.

**A registered version** runs where it was trained: in its recorded ``model_image`` when it has
one, in-process otherwise. The spec can never move an existing version between the two.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet

from peyto.executor.port import ImageRef, ResourceProfile
from peyto.plugins.catalog import PluginCatalog, PluginInfo
from peyto.registry.loader import PluginNotInstalled
from peyto.registry.port import MODEL_IMAGE_TAG, ModelVersion
from peyto.specs.model import ForecastSpec

__all__ = [
    "Placement",
    "PlacementError",
    "needs_container",
    "pin_fit_image",
    "resolve_version",
]

BUILD_HINT = "build one with `peyto-model image build` and record it in the catalog"


class PlacementError(Exception):
    """No valid place to run the spec's model (the API answers 422)."""


@dataclass(frozen=True)
class Placement:
    """Where a registered version runs.

    Attributes:
        plugin: Plugin name.
        plugin_version: Exact plugin version.
        image: The model image to run in; ``None`` runs in this deployment's environment.
    """

    plugin: str
    plugin_version: str
    image: ImageRef | None = None


def _installed_fits(spec: ForecastSpec, catalog: PluginCatalog) -> bool:
    """Whether the plugin is installed here at a version the spec accepts."""
    info = catalog.installed_info(spec.model.plugin)
    if info is None:
        return False
    try:
        return info.version in SpecifierSet(spec.model.plugin_version)
    except InvalidSpecifier:
        return False


def _profile(spec: ForecastSpec, profiles: Mapping[str, ResourceProfile]) -> ResourceProfile:
    profile = profiles.get(spec.model.compute)
    if profile is None:
        raise PlacementError(
            f"unknown compute profile {spec.model.compute!r}; known: {sorted(profiles)}"
        )
    return profile


def needs_container(
    spec: ForecastSpec, catalog: PluginCatalog, profiles: Mapping[str, ResourceProfile]
) -> bool:
    """Whether the spec's fit must run in a model image.

    That is so when the spec pins an image, its compute profile is isolated, or its plugin is
    not installed here at an accepted version.

    Raises:
        PlacementError: If ``model.compute`` names no profile.
    """
    if spec.model.image is not None:
        return True
    if _profile(spec, profiles).isolated:
        return True
    return not _installed_fits(spec, catalog)


def _pinned(spec: ForecastSpec, catalog: PluginCatalog) -> ImageRef:
    pin = spec.model.image
    assert pin is not None
    info = catalog.image(pin)
    if info is None or info.image is None:
        raise PlacementError(f"pinned model image {pin} is not an active catalog image")
    if info.name != spec.model.plugin:
        raise PlacementError(
            f"pinned model image {pin} provides plugin {info.name!r}, "
            f"the spec asks for {spec.model.plugin!r}"
        )
    return info.image


def _newest(spec: ForecastSpec, catalog: PluginCatalog) -> ImageRef:
    info: PluginInfo | None = catalog.newest_image(spec.model.plugin, spec.model.plugin_version)
    if info is None or info.image is None:
        raise PlacementError(
            f"no model image provides plugin {spec.model.plugin!r} "
            f"{spec.model.plugin_version!r}; {BUILD_HINT}"
        )
    return info.image


def pin_fit_image(
    spec: ForecastSpec,
    catalog: PluginCatalog,
    profiles: Mapping[str, ResourceProfile],
    *,
    container_backend: bool,
) -> ImageRef | None:
    """The image the spec's fit runs in, or ``None`` for in-process.

    The pin when the spec has one (it must be an active catalog image of the plugin), else the
    newest active catalog image whose plugin version the spec accepts.

    Raises:
        PlacementError: If a container is needed but no image fits, or the deployment has no
            container executor, or ``model.compute`` names no profile.
    """
    if not needs_container(spec, catalog, profiles):
        return None
    image = _pinned(spec, catalog) if spec.model.image is not None else _newest(spec, catalog)
    if not container_backend:
        raise PlacementError(
            f"needs model image {image}; this deployment has no container executor "
            "(PEYTO_EXECUTOR_BACKEND)"
        )
    return image


def resolve_version(version: ModelVersion, installed: Mapping[str, type[Any]]) -> Placement:
    """Where a registered version runs: its recorded image, else here.

    Args:
        version: The registered version.
        installed: The plugin classes installed here, by name.

    Raises:
        PluginNotInstalled: If the version has no image and its plugin (at its exact version)
            is not installed here.
    """
    plugin = version.tags.get("plugin", "")
    plugin_version = version.tags.get("plugin_version", "")
    recorded = version.tags.get(MODEL_IMAGE_TAG)
    if recorded:
        return Placement(plugin, plugin_version, ImageRef.parse(recorded))
    cls = installed.get(plugin)
    if cls is not None and cls.version == plugin_version:
        return Placement(plugin, plugin_version)
    raise PluginNotInstalled(plugin, plugin_version, version.tags.get("image_tag"))
