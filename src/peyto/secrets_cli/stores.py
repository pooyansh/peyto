"""Where ``peyto-secrets`` keeps secret values.

A store maps a secret name (``dsn_api``, ``ca.crt``) to its value. ``FileStore`` is the CI and
headless fallback (the phase 1 layout); ``KeychainStore`` is the OS keychain; ``AwsStore``
(Chunk 3) is Secrets Manager. Values are never logged or put in error messages.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

__all__ = ["INDEX_ITEM", "FileStore", "KeychainStore", "SecretStore", "StoreError", "open_keychain"]

INDEX_ITEM = "__peyto_index__"  # keyring cannot list items, so the store keeps their names
DIR_MODE = 0o700
FILE_MODE = 0o600
SHARED_MODE = 0o644
# Modes (the phase 1 rule). Compose bind-mounts a file secret with the host file's mode and owner,
# and the peyto services (uid 10001), Dex, oauth2-proxy and the database images run as other users
# than the host user, so on a Linux host the files they read must be world-readable. The folder
# itself is 0700, which keeps other host users out. Only files no container reads as a non-root
# user stay 0600: the CA key (never mounted), the demo passwords and hashes (only the finished
# dex_config is mounted) and the TLS private keys (read by root).
PRIVATE_PREFIXES = ("demo_password_", "demo_hash_")
PRIVATE_SUFFIXES = (".key",)


class StoreError(Exception):
    """A store cannot be opened, read or written. Never contains a value."""


class SecretStore(Protocol):
    """A place that holds secret values by name."""

    label: str

    def get(self, name: str) -> str | None: ...

    def put(self, name: str, value: str) -> None: ...

    def names(self) -> list[str]: ...


def _mode_of(name: str) -> int:
    """0600 for the files no non-root container reads, else 0644 (see the comment above)."""
    if name.startswith(PRIVATE_PREFIXES) or name.endswith(PRIVATE_SUFFIXES):
        return FILE_MODE
    return SHARED_MODE


class FileStore:
    """One file per secret in ``root`` (0700); the mode of each file follows ``_mode_of``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.label = f"files in {root}"
        root.mkdir(parents=True, exist_ok=True)
        root.chmod(DIR_MODE)

    def get(self, name: str) -> str | None:
        path = self.root / name
        if not path.is_file():
            return None
        path.chmod(_mode_of(name))  # files made before the mode rule keep their value
        return path.read_text()

    def put(self, name: str, value: str) -> None:
        path = self.root / name
        tmp = path.with_name(f".{name}.tmp")
        mode = _mode_of(name)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        with os.fdopen(fd, "w") as handle:
            handle.write(value)
        tmp.chmod(mode)
        os.replace(tmp, path)

    def names(self) -> list[str]:
        return sorted(
            p.name for p in self.root.iterdir() if p.is_file() and not p.name.startswith(".")
        )


class KeyringBackend(Protocol):
    """The ``keyring`` calls the store uses."""

    def get_password(self, service: str, username: str) -> str | None: ...

    def set_password(self, service: str, username: str, password: str) -> None: ...

    def delete_password(self, service: str, username: str) -> None: ...


class KeychainStore:
    """Items ``(service, name)`` in the OS keychain, plus an index item listing the names."""

    def __init__(self, service: str, backend: KeyringBackend) -> None:
        self.service = service
        self.label = f"keychain service {service}"
        self._backend = backend

    def _call(self, what: str, fn: Callable[..., object], *args: str) -> object:
        try:
            return fn(self.service, *args)
        except Exception as exc:  # the message may carry a value, so only the type is kept
            raise StoreError(
                f"keychain {what} failed for {self.service!r}: {type(exc).__name__}"
            ) from None

    def get(self, name: str) -> str | None:
        value = self._call("read", self._backend.get_password, name)
        return value if isinstance(value, str) else None

    def names(self) -> list[str]:
        raw = self.get(INDEX_ITEM)
        return sorted(json.loads(raw)) if raw else []

    def put(self, name: str, value: str) -> None:
        self._call("write", self._backend.set_password, name, value)
        names = set(self.names()) | {name}
        self._call("write", self._backend.set_password, INDEX_ITEM, json.dumps(sorted(names)))

    def clear(self) -> None:
        """Delete every item of this service (tests and throw-away checks only)."""
        for name in self.names():
            self._call("delete", self._backend.delete_password, name)
        if self.get(INDEX_ITEM) is not None:
            self._call("delete", self._backend.delete_password, INDEX_ITEM)


def open_keychain(service: str) -> KeychainStore:
    """The OS keychain, or a ``StoreError`` that suggests the file store."""
    try:
        import keyring
        from keyring.backends import fail
    except ImportError:
        raise StoreError(
            "the keychain store needs keyring: install peyto[secrets-keychain]"
        ) from None
    backend = keyring.get_keyring()
    if isinstance(backend, fail.Keyring):
        raise StoreError("no OS keychain is available here (headless?); use --store file")
    return KeychainStore(service, backend)
