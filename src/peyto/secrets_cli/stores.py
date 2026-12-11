"""Where ``peyto-secrets`` keeps secret values.

A store maps a secret name (``dsn_api``, ``ca.crt``) to its value. ``FileStore`` is the CI and
headless fallback (the phase 1 layout); ``KeychainStore`` is the OS keychain; ``AwsStore``
is Secrets Manager, written through the developer's SSO session. Values are never logged or put
in error messages.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from peyto.config.cloud_secrets import is_not_found

__all__ = [
    "INDEX_ITEM",
    "AwsStore",
    "FileStore",
    "KeychainStore",
    "SecretStore",
    "StoreError",
    "open_keychain",
]

INDEX_ITEM = "__peyto_index__"  # keyring cannot list items, so the store keeps their names
# The index is split into items of at most this many characters, well under a Windows item
# (about 1280 characters), however many secrets there are.
INDEX_CHUNK_CHARS = 600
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
        return path.read_bytes().decode("utf-8")

    def put(self, name: str, value: str) -> None:
        path = self.root / name
        tmp = path.with_name(f".{name}.tmp")
        mode = _mode_of(name)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        with os.fdopen(fd, "wb") as handle:
            handle.write(value.encode("utf-8"))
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

    def _index_items(self) -> list[str]:
        """Names of the index items that exist: the first, then ``<first>1``, ``<first>2``..."""
        found: list[str] = []
        while (
            self.get(item := INDEX_ITEM if not found else f"{INDEX_ITEM}{len(found)}") is not None
        ):
            found.append(item)
        return found

    def names(self) -> list[str]:
        names: set[str] = set()
        for item in self._index_items():
            try:
                names.update(json.loads(self.get(item) or "[]"))
            except (ValueError, TypeError):
                raise StoreError(f"keychain index of {self.service!r} is not valid JSON") from None
        return sorted(names)

    def _write_index(self, names: list[str]) -> None:
        chunks: list[list[str]] = [[]]
        for name in names:
            if len(_dump([*chunks[-1], name])) > INDEX_CHUNK_CHARS and chunks[-1]:
                chunks.append([])
            chunks[-1].append(name)
        for number, chunk in enumerate(chunks):
            item = INDEX_ITEM if number == 0 else f"{INDEX_ITEM}{number}"
            if self.get(item) != _dump(chunk):
                self._call("write", self._backend.set_password, item, _dump(chunk))

    def put(self, name: str, value: str) -> None:
        # The index first: an interrupted write leaves a name without a value (reported as
        # missing), never a value that no listing knows about.
        names = set(self.names())
        if name not in names:
            self._write_index(sorted(names | {name}))
        self._call("write", self._backend.set_password, name, value)

    def clear(self) -> None:
        """Delete every item of this service (tests and throw-away checks only)."""
        for name in self.names():
            if self.get(name) is not None:
                self._call("delete", self._backend.delete_password, name)
        for item in reversed(self._index_items()):
            self._call("delete", self._backend.delete_password, item)


class AwsStore:
    """Secrets Manager secrets ``<prefix><name>``, created empty by the OpenTofu module.

    The client is injected (boto3 ``secretsmanager`` in ``peyto-secrets``, a fake in tests). A
    secret without a value reads as ``None``; writing a slot the module did not create is an
    error that names it. Errors carry the exception type only, never its message.
    """

    def __init__(self, client: Any, prefix: str, known: Sequence[str] = ()) -> None:
        self._client = client
        self.prefix = prefix
        self.known = tuple(known)  # the slots this deployment has, for ``names``
        self.label = f"Secrets Manager {prefix}*"

    def get(self, name: str) -> str | None:
        try:
            response = self._client.get_secret_value(SecretId=f"{self.prefix}{name}")
        except Exception as exc:  # SDK errors have no common base class
            if is_not_found(exc):
                return None
            raise StoreError(
                f"Secrets Manager read of {self.prefix}{name} failed: {type(exc).__name__}"
            ) from None
        value = response.get("SecretString")
        if isinstance(value, str):
            return value
        if response.get("SecretBinary") is not None:
            raise StoreError(
                f"secret {self.prefix}{name} holds a binary value; peyto expects SecretString"
            )
        return None

    def put(self, name: str, value: str) -> None:
        try:
            self._client.put_secret_value(SecretId=f"{self.prefix}{name}", SecretString=value)
        except Exception as exc:  # SDK errors have no common base class
            if is_not_found(exc):
                raise StoreError(
                    f"secret slot {self.prefix}{name} does not exist; run tofu apply first"
                ) from None
            raise StoreError(
                f"Secrets Manager write of {self.prefix}{name} failed: {type(exc).__name__}"
            ) from None

    def names(self) -> list[str]:
        return [name for name in self.known if self.get(name) is not None]


def _dump(names: list[str]) -> str:
    return json.dumps(names, separators=(",", ":"))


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
