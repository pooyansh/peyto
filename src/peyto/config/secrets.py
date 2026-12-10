"""Resolve ``NAME_FILE`` and ``NAME_SECRET`` environment variables into ``NAME``.

Naming rule: only variables whose name starts with ``PEYTO_`` or ``FEAST_`` are considered, so
third-party variables that merely end in ``_FILE`` (``AWS_SHARED_CREDENTIALS_FILE``,
``AWS_WEB_IDENTITY_TOKEN_FILE``) keep their meaning. ``PEYTO_SECRETS_PREFIXES`` (comma
separated) adds more prefixes, for example ``MLFLOW_``. The repo had no existing
``PEYTO_*``/``FEAST_*`` variable ending in ``_FILE`` or ``_SECRET`` when this was written, except
the scheduler's key location, which was renamed ``PEYTO_SCHEDULER_KEY_PATH``: it is a path the
scheduler re-reads every tick (the key may appear later), not a secret to resolve at start.

* ``NAME_FILE=/path`` sets ``NAME`` to the file content minus one trailing newline.
* ``NAME_SECRET=ref`` sets ``NAME`` to ``provider.get(ref)``; the provider comes from
  ``PEYTO_SECRETS`` (``env`` default, ``file``, ``keychain``, ``aws``, ``azure``, ``gcp``) and is
  only built when some ``_SECRET`` variable is present.
* Variables starting with ``PEYTO_SECRET_`` are never references: ``peyto-secrets exec`` exports
  values under that prefix.
* Setting ``NAME`` together with ``NAME_FILE``/``NAME_SECRET``, or both suffixes, is an error.
  An EMPTY ``NAME`` counts as unset (compose interpolation such as ``${NAME:-}`` yields one).

Errors name the variable or reference, never a value. Values are never logged.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import MutableMapping
from pathlib import Path
from typing import Protocol, cast

__all__ = [
    "EnvProvider",
    "FileProvider",
    "SecretError",
    "SecretProvider",
    "apply_secrets",
    "build_provider",
    "resolve_or_exit",
]

DEFAULT_PREFIXES = ("PEYTO_", "FEAST_")
FILE_SUFFIX = "_FILE"
SECRET_SUFFIX = "_SECRET"
DEFAULT_SECRETS_ROOT = "/run/secrets"
CLOUD_BACKENDS = ("aws", "azure", "gcp")
# Variables `peyto-secrets exec` exports; their names may end in `_SECRET` but they are values,
# not references.
RESERVED_PREFIX = "PEYTO_SECRET_"


class SecretError(Exception):
    """A secret could not be resolved. The message never contains a secret value."""


class SecretProvider(Protocol):
    """A source of secret values addressed by reference."""

    def get(self, ref: str) -> str:
        """Return the secret stored under ``ref``."""
        ...


class EnvProvider:
    """Reads the secret from another environment variable."""

    def __init__(self, env: MutableMapping[str, str]) -> None:
        self._env = env

    def get(self, ref: str) -> str:
        try:
            return self._env[ref]
        except KeyError:
            raise SecretError(f"secret reference {ref!r} is not set in the environment") from None


class FileProvider:
    """Reads the secret from ``root/ref`` (one trailing newline stripped)."""

    def __init__(self, root: str | Path = DEFAULT_SECRETS_ROOT) -> None:
        self._root = Path(root)

    def get(self, ref: str) -> str:
        return _read_file(self._root / ref, ref)


def _read_file(path: Path, label: str) -> str:
    try:
        text = path.read_text()
    except OSError as exc:
        raise SecretError(f"cannot read secret file for {label}: {exc.strerror}") from None
    return text[:-1] if text.endswith("\n") else text


def build_provider(env: MutableMapping[str, str]) -> SecretProvider:
    """Build the provider selected by ``PEYTO_SECRETS``.

    Raises:
        SecretError: Unknown backend, or the optional SDK for a cloud backend is missing.
    """
    name = env.get("PEYTO_SECRETS", "env")
    if name == "env":
        return EnvProvider(env)
    if name == "file":
        return FileProvider(env.get("PEYTO_SECRETS_DIR", DEFAULT_SECRETS_ROOT))
    if name == "keychain":
        keychain = importlib.import_module("peyto.config.keychain")
        return cast(SecretProvider, keychain.build_keychain_provider(env))
    if name in CLOUD_BACKENDS:
        cloud = importlib.import_module("peyto.config.cloud_secrets")
        return cast(SecretProvider, cloud.build_cloud_provider(name, env))
    raise SecretError(f"PEYTO_SECRETS={name!r} is not one of env, file, keychain, aws, azure, gcp")


def _prefixes(env: MutableMapping[str, str]) -> tuple[str, ...]:
    extra = tuple(p.strip() for p in env.get("PEYTO_SECRETS_PREFIXES", "").split(",") if p.strip())
    return DEFAULT_PREFIXES + extra


def _target(key: str, prefixes: tuple[str, ...]) -> tuple[str, str] | None:
    if key.startswith(RESERVED_PREFIX):
        return None
    for suffix in (FILE_SUFFIX, SECRET_SUFFIX):
        name = key[: -len(suffix)]
        if key.endswith(suffix) and any(key.startswith(p) and len(name) > len(p) for p in prefixes):
            return name, suffix
    return None


def apply_secrets(env: MutableMapping[str, str] | None = None) -> MutableMapping[str, str]:
    """Resolve ``NAME_FILE`` / ``NAME_SECRET`` variables into ``NAME``.

    Args:
        env: Mapping to resolve in place. ``None`` means ``os.environ``.

    Returns:
        The same mapping, with the ``_FILE``/``_SECRET`` keys replaced by their targets.

    Raises:
        SecretError: A source is unreadable, ``NAME`` is also set, or both suffixes are given.
    """
    target = os.environ if env is None else env
    prefixes = _prefixes(target)
    refs: dict[str, dict[str, str]] = {}
    for key in list(target):
        found = _target(key, prefixes)
        if found is not None:
            refs.setdefault(found[0], {})[found[1]] = key
    for name, sources in refs.items():
        if target.get(name) or len(sources) > 1:
            raise SecretError(f"{name} is set more than once (plain value, _FILE or _SECRET)")
    provider: SecretProvider | None = None
    for name, sources in refs.items():
        if FILE_SUFFIX in sources:
            key = sources[FILE_SUFFIX]
            value = _read_file(Path(target[key]), key)
        else:
            key = sources[SECRET_SUFFIX]
            provider = provider or build_provider(target)
            value = provider.get(target[key])
        del target[key]
        target[name] = value
    return target


EXIT_BAD_CONFIG = 2


def resolve_or_exit() -> None:
    """Resolve secrets in ``os.environ``; on failure print the message and exit with code 2.

    Call this first in every ``main()``, before anything reads the environment or connects.
    """
    try:
        apply_secrets()
    except SecretError as exc:
        print(f"peyto: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_BAD_CONFIG) from None
