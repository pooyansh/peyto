"""AWS, Azure and GCP secret providers.

Each provider wraps an injected client (a fake in tests) and caches values in-process for
``PEYTO_SECRETS_TTL`` seconds (default 300), so a rotated secret is seen after the TTL or on the
next process start. A reference may be ``name#key``: the secret is then parsed as JSON and the
value of ``key`` is returned (for example an RDS-style JSON secret). SDKs are imported only inside
the ``build_*`` functions; install them with the ``secrets-aws``, ``secrets-azure`` or
``secrets-gcp`` extra.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from typing import Any

from peyto.config.secrets import SecretError, SecretProvider

__all__ = [
    "AwsSecretsProvider",
    "AzureKeyVaultProvider",
    "GcpSecretProvider",
    "build_cloud_provider",
]

DEFAULT_TTL_SECONDS = 300.0
NOT_FOUND_NAMES = frozenset({"ResourceNotFoundException", "ResourceNotFoundError", "NotFound"})


def _is_not_found(exc: Exception) -> bool:
    if type(exc).__name__ in NOT_FOUND_NAMES:
        return True
    response = getattr(exc, "response", None)
    code = response.get("Error", {}).get("Code") if isinstance(response, dict) else None
    return code in NOT_FOUND_NAMES


class _CachedProvider:
    """Shared TTL cache, ``ref#key`` handling and error mapping."""

    def __init__(
        self, ttl: float = DEFAULT_TTL_SECONDS, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._ttl = ttl
        self._clock = clock
        self._cache: dict[str, tuple[float, str]] = {}

    def _fetch(self, name: str) -> str:
        raise NotImplementedError

    def get(self, ref: str) -> str:
        """Return the secret for ``ref`` (``name`` or ``name#json_key``)."""
        now = self._clock()
        hit = self._cache.get(ref)
        if hit is not None and now - hit[0] < self._ttl:
            return hit[1]
        name, _, key = ref.partition("#")
        try:
            raw = self._fetch(name)
        except SecretError:
            raise
        except Exception as exc:
            if _is_not_found(exc):
                raise SecretError(f"secret {name!r} was not found") from None
            raise SecretError(f"cannot fetch secret {name!r}: {type(exc).__name__}") from None
        value = _select_key(raw, key, ref) if key else raw
        self._cache[ref] = (now, value)
        return value


def _select_key(raw: str, key: str, ref: str) -> str:
    try:
        data = json.loads(raw)
    except ValueError:
        raise SecretError(f"secret {ref!r} is not JSON, cannot select a key") from None
    if not isinstance(data, dict) or key not in data:
        raise SecretError(f"secret {ref!r} has no key {key!r}")
    return str(data[key])


class AwsSecretsProvider(_CachedProvider):
    """AWS Secrets Manager (``boto3.client("secretsmanager")``)."""

    def __init__(self, client: Any, **cache: Any) -> None:
        super().__init__(**cache)
        self._client = client

    def _fetch(self, name: str) -> str:
        return str(self._client.get_secret_value(SecretId=name)["SecretString"])


class AzureKeyVaultProvider(_CachedProvider):
    """Azure Key Vault (``azure.keyvault.secrets.SecretClient``)."""

    def __init__(self, client: Any, **cache: Any) -> None:
        super().__init__(**cache)
        self._client = client

    def _fetch(self, name: str) -> str:
        return str(self._client.get_secret(name).value)


class GcpSecretProvider(_CachedProvider):
    """GCP Secret Manager (``SecretManagerServiceClient``), latest version."""

    def __init__(self, client: Any, project: str, **cache: Any) -> None:
        super().__init__(**cache)
        self._client = client
        self._project = project

    def _fetch(self, name: str) -> str:
        path = f"projects/{self._project}/secrets/{name}/versions/latest"
        response = self._client.access_secret_version(name=path)
        return bytes(response.payload.data).decode()


def _ttl(env: Mapping[str, str]) -> float:
    raw = env.get("PEYTO_SECRETS_TTL")
    if raw is None:
        return DEFAULT_TTL_SECONDS
    try:
        ttl = float(raw)
    except ValueError:
        raise SecretError("PEYTO_SECRETS_TTL must be a number of seconds") from None
    if ttl < 0:
        raise SecretError("PEYTO_SECRETS_TTL must not be negative")
    return ttl


def _require(env: Mapping[str, str], name: str) -> str:
    value = env.get(name)
    if not value:
        raise SecretError(f"{name} is required for this PEYTO_SECRETS backend")
    return value


def _missing_sdk(backend: str) -> SecretError:
    return SecretError(f"install peyto[secrets-{backend}]")


def _build_aws(env: Mapping[str, str], ttl: float) -> SecretProvider:
    try:
        import boto3
    except ImportError:
        raise _missing_sdk("aws") from None
    region = env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION")
    return AwsSecretsProvider(boto3.client("secretsmanager", region_name=region), ttl=ttl)


def _build_azure(env: Mapping[str, str], ttl: float) -> SecretProvider:
    url = _require(env, "PEYTO_SECRETS_AZURE_VAULT_URL")
    try:
        from azure.identity import DefaultAzureCredential
        from azure.keyvault.secrets import SecretClient
    except ImportError:
        raise _missing_sdk("azure") from None
    return AzureKeyVaultProvider(SecretClient(url, DefaultAzureCredential()), ttl=ttl)


def _build_gcp(env: Mapping[str, str], ttl: float) -> SecretProvider:
    project = _require(env, "PEYTO_SECRETS_GCP_PROJECT")
    try:
        from google.cloud import secretmanager
    except ImportError:
        raise _missing_sdk("gcp") from None
    return GcpSecretProvider(secretmanager.SecretManagerServiceClient(), project, ttl=ttl)


def build_cloud_provider(backend: str, env: Mapping[str, str]) -> SecretProvider:
    """Build the provider for ``aws``, ``azure`` or ``gcp`` from environment settings.

    Raises:
        SecretError: Unknown backend, missing setting, or the SDK extra is not installed.
    """
    ttl = _ttl(env)
    builders = {"aws": _build_aws, "azure": _build_azure, "gcp": _build_gcp}
    if backend not in builders:
        raise SecretError(f"unknown cloud secrets backend {backend!r}")
    return builders[backend](env, ttl)
