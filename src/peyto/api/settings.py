"""API settings: one connection string per component (platform DSN, registry location)."""

from __future__ import annotations

import os
from collections.abc import Mapping

from peyto.registry.settings import FALSE_VALUES, RegistrySettings

__all__ = ["ApiSettings"]


class ApiSettings(RegistrySettings):
    """Configuration of the API process.

    The platform Postgres (connected to as ``api_role``) and the model registry location are
    independent settings; nothing assumes they share a connection.
    """

    dsn: str
    reconcile_on_startup: bool = True

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ApiSettings:
        """Read settings from ``PEYTO_API_DSN``, ``PEYTO_RECONCILE_ON_STARTUP`` (default on) and
        the shared registry variables (see ``RegistrySettings``).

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
                **cls.env_values(source),
                "reconcile_on_startup": reconcile not in FALSE_VALUES,
            }
        )
