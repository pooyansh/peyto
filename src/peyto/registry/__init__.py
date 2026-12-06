"""Model registry: port, loader and adapters."""

from peyto.registry.filesystem import FilesystemRegistry
from peyto.registry.loader import LoadedModel, PluginNotInstalled, load_forecaster, runnable
from peyto.registry.port import (
    ALIAS_CHALLENGER,
    ModelRegistry,
    ModelVersion,
    ReadOnlyRegistry,
    ReadOnlyRegistryError,
    RegistrationManifest,
    RegistryError,
    VersionNotFound,
    validate_alias,
    validate_model_name,
)

__all__ = [
    "ALIAS_CHALLENGER",
    "FilesystemRegistry",
    "LoadedModel",
    "ModelRegistry",
    "ModelVersion",
    "PluginNotInstalled",
    "ReadOnlyRegistry",
    "ReadOnlyRegistryError",
    "RegistrationManifest",
    "RegistryError",
    "VersionNotFound",
    "load_forecaster",
    "runnable",
    "validate_alias",
    "validate_model_name",
]
