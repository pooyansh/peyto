"""Load a forecaster from a saved artifact, checking the plugin is installed."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from peyto.contracts import ArtifactManifest, Forecaster
from peyto.plugins.discovery import discover_plugins
from peyto.registry.port import ModelVersion, RegistryError

__all__ = ["LoadedModel", "PluginNotInstalled", "load_forecaster", "runnable"]


class PluginNotInstalled(RegistryError):
    """The plugin (at the exact version) needed by an artifact is not installed."""

    def __init__(self, plugin: str, plugin_version: str, image_tag: str | None) -> None:
        self.plugin = plugin
        self.plugin_version = plugin_version
        self.image_tag = image_tag
        super().__init__(_needs(plugin, plugin_version, image_tag))


@dataclass(frozen=True)
class LoadedModel:
    """A registered version together with its restored forecaster."""

    name: str
    version: int
    artifact: ArtifactManifest
    forecaster: Forecaster


def _needs(plugin: str, plugin_version: str, image_tag: str | None) -> str:
    image = f"needs image {image_tag}" if image_tag else "image unknown"
    return f"plugin {plugin}=={plugin_version} not installed; {image}"


def load_forecaster(
    model_dir: str,
    artifact: ArtifactManifest,
    *,
    image_tag: str | None = None,
    plugins: Mapping[str, type[Any]] | None = None,
) -> Forecaster:
    """Restore the forecaster saved in ``model_dir``.

    Args:
        model_dir: Directory written by the plugin's ``save``.
        artifact: Manifest returned by ``save``.
        image_tag: Image that has the right plugin, for error messages.
        plugins: Installed plugins by name; defaults to :func:`discover_plugins`.

    Raises:
        PluginNotInstalled: If the plugin is missing or its version differs.
    """
    installed = discover_plugins() if plugins is None else plugins
    cls = installed.get(artifact.plugin)
    if cls is None or cls.version != artifact.plugin_version:
        raise PluginNotInstalled(artifact.plugin, artifact.plugin_version, image_tag)
    loaded: Forecaster = cls.load(model_dir, artifact)
    return loaded


def runnable(
    version: ModelVersion,
    artifact: ArtifactManifest,
    *,
    installed: Mapping[str, type[Any]],
    horizon_requested: int,
    features_exist: Callable[[ModelVersion], bool] | None = None,
) -> list[str]:
    """Reasons ``version`` cannot serve a request; empty when it can.

    Args:
        version: The candidate version.
        artifact: Its artifact manifest.
        installed: Installed plugin classes by name.
        horizon_requested: Number of steps the caller wants.
        features_exist: Optional check that the version's feature service still exists.
    """
    problems: list[str] = []
    cls = installed.get(artifact.plugin)
    if cls is None or cls.version != artifact.plugin_version:
        problems.append(
            _needs(artifact.plugin, artifact.plugin_version, version.tags.get("image_tag"))
        )
    else:
        max_horizon = cls.capabilities.max_horizon
        if max_horizon is not None and horizon_requested > max_horizon:
            problems.append(f"horizon {horizon_requested} exceeds model max_horizon {max_horizon}")
    if features_exist is not None and not features_exist(version):
        problems.append("feature service missing")
    return problems
