"""API settings: one connection string per component (platform DSN, registry location)."""

from __future__ import annotations

import os
from collections.abc import Mapping

from peyto.executor import container_backend
from peyto.executor.profiles import ENV_VAR as PROFILES_ENV_VAR
from peyto.executor.profiles import parse as parse_profiles
from peyto.registry.settings import FALSE_VALUES, RegistrySettings

__all__ = ["DEFAULT_MAX_BODY_BYTES", "ApiSettings"]

DEFAULT_MAX_BODY_BYTES = 1024 * 1024


MAX_BODY_ENV = "PEYTO_API_MAX_BODY_BYTES"
DOCS_ENV = "PEYTO_API_DOCS"


def _positive_int(text: str, name: str, default: int) -> int:
    if not text.strip():
        return default
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {text!r}") from None
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _on_off(text: str, name: str, default: bool) -> bool:
    value = text.strip().lower()
    if not value:
        return default
    if value not in ("on", "off"):
        raise ValueError(f"{name} must be on or off, got {text!r}")
    return value == "on"


class ApiSettings(RegistrySettings):
    """Configuration of the API process.

    The platform Postgres (connected to as ``api_role``) and the model registry location are
    independent settings; nothing assumes they share a connection.
    """

    dsn: str
    reconcile_on_startup: bool = True
    container_backend: bool = False
    executor_profiles: str = ""
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    docs: bool = True

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ApiSettings:
        """Read settings from ``PEYTO_API_DSN``, ``PEYTO_RECONCILE_ON_STARTUP`` (default on),
        ``PEYTO_EXECUTOR_BACKEND`` (what the workers run models with), ``PEYTO_EXECUTOR_PROFILES``,
        ``PEYTO_API_MAX_BODY_BYTES`` (request body limit, default 1 MiB),
        ``PEYTO_API_DOCS`` (``on`` by default; ``off`` hides /docs, /redoc and /openapi.json)
        and the shared registry variables (see ``RegistrySettings``).

        Raises:
            ValueError: If ``PEYTO_API_DSN`` is not set or a value is invalid.
        """
        source = os.environ if env is None else env
        dsn = source.get("PEYTO_API_DSN")
        if not dsn:
            raise ValueError("PEYTO_API_DSN is not set")
        profiles = source.get(PROFILES_ENV_VAR, "")
        parse_profiles(profiles)  # fail at start, not on the first spec
        max_body = _positive_int(source.get(MAX_BODY_ENV, ""), MAX_BODY_ENV, DEFAULT_MAX_BODY_BYTES)
        reconcile = source.get("PEYTO_RECONCILE_ON_STARTUP", "1").strip().lower()
        return cls.model_validate(
            {
                "dsn": dsn,
                **cls.env_values(source),
                "reconcile_on_startup": reconcile not in FALSE_VALUES,
                "container_backend": container_backend(source),
                "executor_profiles": profiles,
                "max_body_bytes": max_body,
                "docs": _on_off(source.get(DOCS_ENV, ""), DOCS_ENV, True),
            }
        )
