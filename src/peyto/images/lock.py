"""The lock of a plugin: its pinned dependency closure, and what an image is named after.

The lock is what ``plugin_distributions`` finds (the plugin's dependencies, transitively, as
installed here) plus the plugin's own distribution, pinned to the installed versions, minus
``peyto`` itself: the base image brings ``peyto``. Distributions that were installed from a local
directory or file (editable installs included) are listed in ``local_dists`` so the build can
turn them into wheels.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from peyto.registry.depcheck import PLATFORM_DIST

__all__ = [
    "LocalDist",
    "Lock",
    "LockError",
    "TargetEnv",
    "check_peyto_compat",
    "image_tag",
    "lock_hash",
    "plugin_lock",
    "plugin_owner",
]

_TAG_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")
_HASH_CHARS = 12
DEFAULT_PYTHON = "3.12.0"


class LockError(ValueError):
    """The plugin's environment cannot be turned into a reproducible image."""


@dataclass(frozen=True)
class LocalDist:
    """A distribution installed from a local directory or file.

    Attributes:
        name: Canonical distribution name.
        version: Installed version.
        source: The project directory, or the wheel or sdist file it was installed from.
        editable: Whether it is an editable install.
    """

    name: str
    version: str
    source: Path
    editable: bool


@dataclass(frozen=True)
class Lock:
    """The pinned dependency closure of a plugin.

    Attributes:
        lines: ``name==version`` lines, sorted, canonical names, without ``peyto``.
        local_dists: The subset of the lock that has to be built into wheels.
    """

    lines: tuple[str, ...]
    local_dists: tuple[LocalDist, ...]


@dataclass(frozen=True)
class TargetEnv:
    """The environment of the image a lock is for, used to judge requirement markers.

    Attributes:
        python_full_version: The base image's Python, for example ``3.12.8``.
        platform_machine: The image's CPU architecture as Python reports it on Linux.
    """

    python_full_version: str = DEFAULT_PYTHON
    platform_machine: str = "x86_64"

    def markers(self) -> dict[str, str]:
        """The marker environment of a Linux image."""
        major_minor = ".".join(self.python_full_version.split(".")[:2])
        return {
            "sys_platform": "linux",
            "platform_system": "Linux",
            "os_name": "posix",
            "platform_machine": self.platform_machine,
            "python_version": major_minor,
            "python_full_version": self.python_full_version,
            "implementation_name": "cpython",
            "platform_python_implementation": "CPython",
        }


def _applicable(dist_name: str, extras: frozenset[str], env: dict[str, str]) -> list[Requirement]:
    """Requirements of an installed distribution that apply in ``env`` with ``extras`` requested."""
    try:
        lines = importlib.metadata.requires(dist_name) or []
    except importlib.metadata.PackageNotFoundError:
        return []
    active = ("", *sorted(extras))
    found: list[Requirement] = []
    for line in lines:
        try:
            req = Requirement(line)
        except InvalidRequirement:
            continue
        if req.marker is None or any(req.marker.evaluate({**env, "extra": e}) for e in active):
            found.append(req)
    return found


def _closure(roots: list[Requirement], env: dict[str, str]) -> set[str]:
    """Canonical names of ``roots`` and what they require for the target.

    Raises:
        LockError: If something the target needs is not installed here, so it cannot be pinned.
    """
    found: set[str] = set()
    seen: set[tuple[str, frozenset[str]]] = set()
    pending = [(r.name, frozenset(canonicalize_name(e) for e in r.extras)) for r in roots]
    while pending:
        raw, extras = pending.pop()
        name = canonicalize_name(raw)
        if (name, extras) in seen:
            continue
        seen.add((name, extras))
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            raise LockError(
                f"{name} is needed in the image but is not installed here, so it cannot be "
                "pinned; install it in this environment"
            ) from None
        found.add(name)
        for req in _applicable(name, extras, env):
            pending.append((req.name, frozenset(canonicalize_name(e) for e in req.extras)))
    return found


def plugin_owner(plugin_cls: type[Any]) -> str | None:
    """The canonical name of the distribution that provides the plugin's module, if any."""
    top = plugin_cls.__module__.split(".")[0]
    owners = importlib.metadata.packages_distributions().get(top, [])
    names = sorted({canonicalize_name(o) for o in owners} - {PLATFORM_DIST})
    return names[0] if names else None


def _is_platform_module(plugin_cls: type[Any]) -> bool:
    top = plugin_cls.__module__.split(".")[0]
    owners = importlib.metadata.packages_distributions().get(top, [])
    return PLATFORM_DIST in {canonicalize_name(o) for o in owners}


def _local_source(name: str, dist: importlib.metadata.Distribution) -> LocalDist | None:
    """The local source of ``dist``, ``None`` for an index install.

    Raises:
        LockError: If it was installed from somewhere an image build cannot reproduce.
    """
    text = dist.read_text("direct_url.json")
    if text is None:
        return None
    try:
        data = json.loads(text)
        url = str(data["url"])
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise LockError(f"{name}: unreadable direct_url.json") from exc
    parsed = urlparse(url)
    if "vcs_info" in data or parsed.scheme != "file":
        raise LockError(f"{name} was installed from {url}; install it from an index or a path")
    editable = bool((data.get("dir_info") or {}).get("editable"))
    return LocalDist(name, dist.version, Path(unquote(parsed.path)), editable)


def plugin_lock(plugin_cls: type[Any], target: TargetEnv | None = None) -> Lock:
    """The lock of ``plugin_cls`` as installed in this environment, for the image ``target``.

    Requirement markers are judged for the Linux image (not this machine), so a dependency that
    only this operating system needs is left out.

    Raises:
        LockError: If a distribution was installed from a source the build cannot reproduce.
    """
    if _is_platform_module(plugin_cls):
        return Lock((), ())  # the base image already has it
    env = (target or TargetEnv()).markers()
    owner = plugin_owner(plugin_cls)
    seeds: list[Requirement] = []
    if owner is not None:
        seeds = _applicable(owner, frozenset(), env)
    names = _closure(seeds, env)
    if owner is not None:
        names.add(owner)
    lines: list[str] = []
    local: list[LocalDist] = []
    for name in sorted(names - {PLATFORM_DIST}):
        dist = importlib.metadata.distribution(name)
        lines.append(f"{name}=={dist.version}")
        source = _local_source(name, dist)
        if source is not None:
            local.append(source)
    return Lock(tuple(lines), tuple(local))


# Bump when the generated Dockerfile or the install steps change, so images built the old way are
# rebuilt (the tag carries the hash, so an unchanged hash would skip the build).
BUILD_FORMAT = 2


def lock_hash(lock: Lock, python: str, base_digest: str) -> str:
    """sha256 of the build format, the lock lines, the Python version and the base digest (hex)."""
    digest = hashlib.sha256()
    digest.update(f"format {BUILD_FORMAT}\n".encode())
    for line in sorted(lock.lines):
        digest.update(f"{line}\n".encode())
    digest.update(f"python {python}\nbase {base_digest}\n".encode())
    return digest.hexdigest()


def image_tag(plugin: str, version: str, hash_hex: str) -> str:
    """``<plugin>-<version>-<lockhash[:12]>``, with characters a tag cannot hold made ``-``."""
    return _TAG_UNSAFE.sub("-", f"{plugin}-{version}-{hash_hex[:_HASH_CHARS]}")


def check_peyto_compat(plugin_dist: str, base_peyto_version: str) -> None:
    """Fail when the plugin requires a ``peyto`` the base image does not have.

    Raises:
        LockError: If a ``Requires-Dist: peyto...`` of the distribution excludes the base's
            version.
    """
    try:
        base = Version(base_peyto_version)
        lines = importlib.metadata.requires(plugin_dist) or []
    except (InvalidVersion, importlib.metadata.PackageNotFoundError) as exc:
        raise LockError(f"cannot check {plugin_dist} against peyto {base_peyto_version}") from exc
    for line in lines:
        try:
            req = Requirement(line)
        except InvalidRequirement:
            continue
        if canonicalize_name(req.name) != PLATFORM_DIST:
            continue
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        if not req.specifier.contains(base, prereleases=True):
            raise LockError(
                f"{plugin_dist} requires {req.name}{req.specifier} but the base image has "
                f"peyto {base_peyto_version}"
            )
