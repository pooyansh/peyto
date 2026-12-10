"""Secrets from the OS keychain: ``PEYTO_SECRETS=keychain``, for processes on a developer machine.

macOS Keychain, Windows Credential Manager or the Linux Secret Service, through ``keyring`` (the
``secrets-keychain`` extra). One item per secret name under the service
``PEYTO_SECRETS_KEYCHAIN_SERVICE`` (default ``peyto/local``; ``peyto-secrets`` uses
``peyto/<deployment name>``). Containers never use this backend: Compose hands them files.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from peyto.config.secrets import SecretError

__all__ = ["DEFAULT_SERVICE", "SERVICE_ENV", "KeychainProvider", "build_keychain_provider"]

SERVICE_ENV = "PEYTO_SECRETS_KEYCHAIN_SERVICE"
DEFAULT_SERVICE = "peyto/local"


class KeyringLike(Protocol):
    """The read side of a ``keyring`` backend."""

    def get_password(self, service: str, username: str) -> str | None: ...


class KeychainProvider:
    """Reads ``ref`` as the item ``(service, ref)``."""

    def __init__(self, service: str, backend: KeyringLike) -> None:
        self._service = service
        self._backend = backend

    def get(self, ref: str) -> str:
        try:
            value = self._backend.get_password(self._service, ref)
        except Exception as exc:  # locked keychain, no backend, cancelled prompt
            raise SecretError(
                f"cannot read {ref!r} from keychain service {self._service!r}: {type(exc).__name__}"
            ) from None
        if value is None:
            raise SecretError(
                f"secret {ref!r} is not in keychain service {self._service!r} "
                "(run peyto-secrets init)"
            )
        return value


def _default_backend() -> KeyringLike:
    try:
        import keyring
    except ImportError:
        raise SecretError(
            "PEYTO_SECRETS=keychain needs keyring: install peyto[secrets-keychain]"
        ) from None
    backend: KeyringLike = keyring.get_keyring()
    return backend


def build_keychain_provider(env: Mapping[str, str]) -> KeychainProvider:
    """The provider for ``env`` (service from ``PEYTO_SECRETS_KEYCHAIN_SERVICE``)."""
    return KeychainProvider(env.get(SERVICE_ENV, DEFAULT_SERVICE), _default_backend())
