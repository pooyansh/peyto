"""AWS, Azure and GCP secret providers.

Each provider wraps an injected client (a fake in tests). Secrets are resolved once, at process
start (``apply_secrets`` runs first in every command and the provider is dropped afterwards), so a
rotated secret takes effect when the process restarts; nothing caches values and there is no TTL.
A reference may be ``name#key``: the secret is then parsed as JSON and the
value of ``key`` is returned (for example an RDS-style JSON secret). SDKs are imported only inside
the ``build_*`` functions; install them with the ``secrets-aws``, ``secrets-azure`` or
``secrets-gcp`` extra.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from peyto.config.secrets import SecretError, SecretProvider

__all__ = [
    "AwsSecretsProvider",
    "AzureKeyVaultProvider",
    "GcpSecretProvider",
    "build_cloud_provider",
    "is_not_found",
]

NOT_FOUND_NAMES = frozenset({"ResourceNotFoundException", "ResourceNotFoundError", "NotFound"})


def is_not_found(exc: Exception) -> bool:
    """True for the "no such secret (or no value yet)" errors of the cloud SDKs."""
    if type(exc).__name__ in NOT_FOUND_NAMES:
        return True
    response = getattr(exc, "response", None)
    code = response.get("Error", {}).get("Code") if isinstance(response, dict) else None
    return code in NOT_FOUND_NAMES


class _Provider:
    """Shared ``ref#key`` handling and error mapping."""

    def _fetch(self, name: str) -> str:
        raise NotImplementedError

    def get(self, ref: str) -> str:
        """Return the secret for ``ref`` (``name`` or ``name#json_key``)."""
        name, _, key = ref.partition("#")
        try:
            raw = self._fetch(name)
        except SecretError:
            raise
        except Exception as exc:
            if is_not_found(exc):
                raise SecretError(f"secret {name!r} was not found") from None
            raise SecretError(f"cannot fetch secret {name!r}: {type(exc).__name__}") from None
        return _select_key(raw, key, ref) if key else raw


def _select_key(raw: str, key: str, ref: str) -> str:
    try:
        data = json.loads(raw)
    except ValueError:
        raise SecretError(f"secret {ref!r} is not JSON, cannot select a key") from None
    if not isinstance(data, dict) or key not in data:
        raise SecretError(f"secret {ref!r} has no key {key!r}")
    return str(data[key])


class AwsSecretsProvider(_Provider):
    """AWS Secrets Manager (``boto3.client("secretsmanager")``)."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def _fetch(self, name: str) -> str:
        return str(self._client.get_secret_value(SecretId=name)["SecretString"])


class AzureKeyVaultProvider(_Provider):
    """Azure Key Vault (``azure.keyvault.secrets.SecretClient``)."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def _fetch(self, name: str) -> str:
        return str(self._client.get_secret(name).value)


class GcpSecretProvider(_Provider):
    """GCP Secret Manager (``SecretManagerServiceClient``), latest version."""

    def __init__(self, client: Any, project: str) -> None:
        self._client = client
        self._project = project

    def _fetch(self, name: str) -> str:
        path = f"projects/{self._project}/secrets/{name}/versions/latest"
        response = self._client.access_secret_version(name=path)
        return bytes(response.payload.data).decode()


def _require(env: Mapping[str, str], name: str) -> str:
    value = env.get(name)
    if not value:
        raise SecretError(f"{name} is required for this PEYTO_SECRETS backend")
    return value


def _missing_sdk(backend: str) -> SecretError:
    return SecretError(f"install peyto[secrets-{backend}]")


def _build_aws(env: Mapping[str, str]) -> SecretProvider:
    try:
        import boto3
    except ImportError:
        raise _missing_sdk("aws") from None
    region = env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION")
    return AwsSecretsProvider(boto3.client("secretsmanager", region_name=region))


def _build_azure(env: Mapping[str, str]) -> SecretProvider:
    url = _require(env, "PEYTO_SECRETS_AZURE_VAULT_URL")
    try:
        from azure.identity import DefaultAzureCredential
        from azure.keyvault.secrets import SecretClient
    except ImportError:
        raise _missing_sdk("azure") from None
    return AzureKeyVaultProvider(SecretClient(url, DefaultAzureCredential()))


def _build_gcp(env: Mapping[str, str]) -> SecretProvider:
    project = _require(env, "PEYTO_SECRETS_GCP_PROJECT")
    try:
        from google.cloud import secretmanager
    except ImportError:
        raise _missing_sdk("gcp") from None
    return GcpSecretProvider(secretmanager.SecretManagerServiceClient(), project)


def build_cloud_provider(backend: str, env: Mapping[str, str]) -> SecretProvider:
    """Build the provider for ``aws``, ``azure`` or ``gcp`` from environment settings.

    Raises:
        SecretError: Unknown backend, missing setting, or the SDK extra is not installed.
    """
    builders = {"aws": _build_aws, "azure": _build_azure, "gcp": _build_gcp}
    if backend not in builders:
        raise SecretError(f"unknown cloud secrets backend {backend!r}")
    return builders[backend](env)
