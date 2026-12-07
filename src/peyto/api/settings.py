"""API settings: one connection string per component (platform DSN, registry location)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict

__all__ = ["ApiSettings"]


class ApiSettings(BaseModel):
    """Configuration of the API process.

    The platform Postgres (connected to as ``api_role``) and the model registry location are
    independent settings; nothing assumes they share a connection.
    """

    model_config = ConfigDict(frozen=True)

    dsn: str
    registry: Literal["filesystem", "mlflow"] = "filesystem"
    registry_root: str | None = None
    mlflow_tracking_uri: str | None = None
    mlflow_registry_uri: str | None = None
    mlflow_artifact_root: str | None = None
    reconcile_on_startup: bool = True

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ApiSettings:
        """Read settings from ``PEYTO_API_DSN``, ``PEYTO_REGISTRY``, ``PEYTO_REGISTRY_ROOT``,
        ``MLFLOW_TRACKING_URI``, ``MLFLOW_REGISTRY_URI``, ``PEYTO_MLFLOW_ARTIFACT_ROOT`` and
        ``PEYTO_RECONCILE_ON_STARTUP`` (default on).

        Raises:
            ValueError: If ``PEYTO_API_DSN`` is not set or a value is invalid.
        """
        source = os.environ if env is None else env
        dsn = source.get("PEYTO_API_DSN")
        if not dsn:
            raise ValueError("PEYTO_API_DSN is not set")
        reconcile = source.get("PEYTO_RECONCILE_ON_STARTUP", "1").strip().lower()
        return cls.model_validate(
            {
                "dsn": dsn,
                "registry": source.get("PEYTO_REGISTRY", "filesystem"),
                "registry_root": source.get("PEYTO_REGISTRY_ROOT") or None,
                "mlflow_tracking_uri": source.get("MLFLOW_TRACKING_URI") or None,
                "mlflow_registry_uri": source.get("MLFLOW_REGISTRY_URI") or None,
                "mlflow_artifact_root": source.get("PEYTO_MLFLOW_ARTIFACT_ROOT") or None,
                "reconcile_on_startup": reconcile not in {"0", "false", "no", "off"},
            }
        )
