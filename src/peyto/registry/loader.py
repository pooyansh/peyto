"""Load a forecaster from a saved artifact, checking the plugin is installed."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from peyto.contracts import ArtifactManifest, Forecaster
from peyto.plugins.discovery import discover_plugins
from peyto.registry.port import MODEL_IMAGE_TAG, ModelVersion, RegistryError

if TYPE_CHECKING:
    from peyto.plugins.catalog import PluginCatalog

__all__ = ["LoadedModel", "PluginNotInstalled", "load_forecaster", "runnable", "tag_artifact"]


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
    catalog: PluginCatalog | None = None,
    container_backend: bool = False,
) -> list[str]:
    """Reasons ``version`` cannot serve a request; empty when it can.

    A version trained in a model image (``model_image`` tag) runs in that image, so it is
    runnable when the catalog has the image active and the deployment has a container
    executor, whatever is installed here.

    Args:
        version: The candidate version.
        artifact: Its artifact manifest.
        installed: Installed plugin classes by name.
        horizon_requested: Number of steps the caller wants.
        features_exist: Optional check that the version's feature service still exists.
        catalog: The plugin catalog, to look model images up in.
        container_backend: Whether the deployment's workers can run model containers.
    """
    problems: list[str] = []
    cls = installed.get(artifact.plugin)
    image = version.tags.get(MODEL_IMAGE_TAG)
    if image:
        problems.extend(_image_problems(image, horizon_requested, catalog, container_backend))
    elif cls is None or cls.version != artifact.plugin_version:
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


def _image_problems(
    image: str, horizon_requested: int, catalog: PluginCatalog | None, container_backend: bool
) -> list[str]:
    if not container_backend:
        return [f"needs model image {image}; this deployment has no container executor"]
    # A retired image still runs the versions trained in it: only new placements avoid it.
    info = catalog.image(image, include_retired=True) if catalog is not None else None
    if info is None:
        return [f"model image {image} is not in the catalog"]
    max_horizon = info.capabilities.max_horizon
    if max_horizon is not None and horizon_requested > max_horizon:
        return [f"horizon {horizon_requested} exceeds model max_horizon {max_horizon}"]
    return []


def tag_artifact(version: ModelVersion) -> ArtifactManifest:
    """An artifact manifest with only the plugin identity a version's tags record.

    Enough for :func:`runnable`, which looks at the plugin name and version alone.
    """
    return ArtifactManifest(
        files={},
        plugin=version.tags.get("plugin", ""),
        plugin_version=version.tags.get("plugin_version", ""),
        params={},
    )
