"""Model registry: port, loader and adapters.

``MlflowRegistry`` is exported lazily so mlflow stays an optional dependency.
"""

from typing import TYPE_CHECKING, Any

from peyto.registry.depcheck import (
    DependencyCheckFailed,
    DependencyMismatch,
    DepsPolicy,
    check_dependencies,
    deps_policy_from_env,
    load_checked,
)
from peyto.registry.filesystem import FilesystemRegistry
from peyto.registry.loader import LoadedModel, PluginNotInstalled, load_forecaster, runnable
from peyto.registry.port import (
    ALIAS_CHALLENGER,
    ALIAS_CHAMPION,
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
from peyto.registry.settings import RegistrySettings, build_registry, check_registry_settings

if TYPE_CHECKING:
    from peyto.registry.mlflow import MlflowRegistry

__all__ = [
    "ALIAS_CHALLENGER",
    "ALIAS_CHAMPION",
    "DependencyCheckFailed",
    "DependencyMismatch",
    "DepsPolicy",
    "FilesystemRegistry",
    "LoadedModel",
    "MlflowRegistry",
    "ModelRegistry",
    "ModelVersion",
    "PluginNotInstalled",
    "ReadOnlyRegistry",
    "ReadOnlyRegistryError",
    "RegistrationManifest",
    "RegistryError",
    "RegistrySettings",
    "VersionNotFound",
    "build_registry",
    "check_dependencies",
    "check_registry_settings",
    "deps_policy_from_env",
    "load_checked",
    "load_forecaster",
    "runnable",
    "validate_alias",
    "validate_model_name",
]


def __getattr__(attr: str) -> Any:
    if attr == "MlflowRegistry":
        from peyto.registry.mlflow import MlflowRegistry

        return MlflowRegistry
    raise AttributeError(f"module {__name__!r} has no attribute {attr!r}")
