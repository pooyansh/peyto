"""Registry location settings shared by every component that opens the model registry."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict

from peyto.registry.depcheck import DepsPolicy, deps_policy_from_env
from peyto.registry.filesystem import FilesystemRegistry
from peyto.registry.port import ModelRegistry

__all__ = ["RegistrySettings", "build_registry", "check_registry_settings"]

FALSE_VALUES = frozenset({"0", "false", "no", "off"})


class RegistrySettings(BaseModel):
    """Which registry to use and where it lives.

    Read from ``PEYTO_REGISTRY`` (``filesystem`` or ``mlflow``), ``PEYTO_REGISTRY_ROOT``,
    ``MLFLOW_TRACKING_URI``, ``MLFLOW_REGISTRY_URI``, ``PEYTO_MLFLOW_ARTIFACT_ROOT`` and
    ``PEYTO_DEPS_CHECK``.
    """

    model_config = ConfigDict(frozen=True)

    registry: Literal["filesystem", "mlflow"] = "filesystem"
    registry_root: str | None = None
    mlflow_tracking_uri: str | None = None
    mlflow_registry_uri: str | None = None
    mlflow_artifact_root: str | None = None
    deps_check: DepsPolicy = "warn"

    @classmethod
    def env_values(cls, env: Mapping[str, str] | None = None) -> dict[str, str | None]:
        """Registry fields read from the environment (empty values become ``None``)."""
        source = os.environ if env is None else env
        return {
            "registry": source.get("PEYTO_REGISTRY", "filesystem"),
            "registry_root": source.get("PEYTO_REGISTRY_ROOT") or None,
            "mlflow_tracking_uri": source.get("MLFLOW_TRACKING_URI") or None,
            "mlflow_registry_uri": source.get("MLFLOW_REGISTRY_URI") or None,
            "mlflow_artifact_root": source.get("PEYTO_MLFLOW_ARTIFACT_ROOT") or None,
            "deps_check": deps_policy_from_env(source),
        }

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> RegistrySettings:
        """Read the registry settings from ``env`` (default ``os.environ``).

        Raises:
            ValueError: If ``PEYTO_REGISTRY`` names an unknown registry or
                ``PEYTO_DEPS_CHECK`` holds an unknown policy.
        """
        return cls.model_validate(cls.env_values(env))


def check_registry_settings(settings: RegistrySettings) -> None:
    """Check that the settings for the chosen registry are complete.

    Raises:
        ValueError: If a required registry setting is missing.
    """
    if settings.registry == "filesystem":
        if not settings.registry_root:
            raise ValueError("PEYTO_REGISTRY_ROOT is required for the filesystem registry")
    elif not settings.mlflow_tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI is required for the mlflow registry")


def build_registry(settings: RegistrySettings) -> ModelRegistry:
    """Build the read-write registry named by the settings.

    Raises:
        ValueError: If the settings for the chosen registry are incomplete.
    """
    check_registry_settings(settings)
    if settings.registry == "filesystem":
        return FilesystemRegistry(settings.registry_root or "")
    from peyto.registry.mlflow import MlflowRegistry

    assert settings.mlflow_tracking_uri is not None
    return MlflowRegistry(
        settings.mlflow_tracking_uri,
        settings.mlflow_registry_uri,
        settings.mlflow_artifact_root,
    )
