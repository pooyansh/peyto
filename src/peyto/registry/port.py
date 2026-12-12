"""Model registry port: versions, registration manifest, errors and the read-only wrapper."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from peyto.contracts import ArtifactManifest
from peyto.registry.deps import capture_requirements, compute_deps_hash

if TYPE_CHECKING:
    from peyto.registry.loader import LoadedModel

__all__ = [
    "ALIAS_CHALLENGER",
    "ALIAS_CHAMPION",
    "MODEL_IMAGE_TAG",
    "FetchedArtifact",
    "ModelRegistry",
    "ModelVersion",
    "ReadOnlyRegistry",
    "ReadOnlyRegistryError",
    "RegistrationManifest",
    "RegistryError",
    "VersionNotFound",
    "artifact_id_for",
    "validate_alias",
    "validate_model_name",
]

MODEL_IMAGE_TAG = "model_image"  # the digest ref of the image a version was trained in
ALIAS_CHALLENGER = "challenger"
ALIAS_CHAMPION = "champion"
_ALIAS_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class RegistryError(Exception):
    """Base class for registry errors."""


class VersionNotFound(RegistryError):
    """The model name or version does not exist."""


class ReadOnlyRegistryError(RegistryError):
    """A write was attempted through a read-only registry."""


def validate_alias(alias: str) -> str:
    """Return ``alias`` if valid.

    Raises:
        ValueError: If it does not match ``^[a-z][a-z0-9_]{0,63}$``.
    """
    if not _ALIAS_RE.fullmatch(alias):
        raise ValueError(f"invalid alias {alias!r}: must match {_ALIAS_RE.pattern}")
    return alias


def validate_model_name(name: str) -> str:
    """Return ``name`` if valid (letters, digits, ``_``, ``-``, ``.``; starts alphanumeric).

    Raises:
        ValueError: If invalid.
    """
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"invalid model name {name!r}: must match {_NAME_RE.pattern}")
    return name


@dataclass(frozen=True)
class ModelVersion:
    """One registered model version."""

    name: str
    number: int
    run_id: str
    tags: Mapping[str, str]
    aliases: tuple[str, ...]
    created_at: datetime

    def __post_init__(self) -> None:
        if self.number < 1:
            raise ValueError(f"version number must be >= 1, got {self.number}")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")


@dataclass(frozen=True)
class FetchedArtifact:
    """A version's artifact files on local disk, with the manifest that describes them.

    ``artifact_id`` is ``<model>:<version>:<sha256 of the manifest JSON>``: a version's artifact
    is immutable, so the id stands for its bytes without hashing them.
    """

    path: Path
    manifest: ArtifactManifest
    artifact_id: str


def artifact_id_for(name: str, version: int, manifest: ArtifactManifest) -> str:
    """The stable id of a version's artifact: model, version and the hash of its manifest."""
    text = json.dumps(manifest.to_json(), sort_keys=True, separators=(",", ":"))
    return f"{name}:{version}:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


@dataclass(frozen=True)
class RegistrationManifest:
    """Lineage recorded with a version as tags."""

    run_id: str
    spec_name: str
    spec_version: int
    spec_hash: str
    plugin: str
    plugin_version: str
    feast_repo_sha: str
    image_tag: str
    params: Mapping[str, Any] = field(default_factory=dict)
    backtest_run_id: str = ""
    requirements: tuple[str, ...] = ()
    model_image: str = ""
    python: str = ""

    def with_requirements(self) -> RegistrationManifest:
        """This manifest, with the registering process's environment if none was given."""
        if self.requirements:
            return self
        return replace(self, requirements=capture_requirements())

    def to_tags(self) -> dict[str, str]:
        """Version tags; the promotion gate starts as ``pending``."""
        tags = {
            "spec_name": self.spec_name,
            "spec_hash": self.spec_hash,
            "plugin": self.plugin,
            "plugin_version": self.plugin_version,
            "feast_repo_sha": self.feast_repo_sha,
            "backtest_run_id": self.backtest_run_id,
            "gate": "pending",
            "spec_version": str(self.spec_version),
            "image_tag": self.image_tag,
            "platform_run_id": self.run_id,
        }
        if self.requirements:
            tags["deps_hash"] = compute_deps_hash(self.requirements)
        if self.model_image:
            tags[MODEL_IMAGE_TAG] = self.model_image
        if self.python:
            tags["python"] = self.python
        return tags


@runtime_checkable
class ModelRegistry(Protocol):
    """Registry of model versions with movable aliases."""

    def register(
        self,
        name: str,
        model_dir: str,
        artifact: ArtifactManifest,
        manifest: RegistrationManifest,
        metrics: Mapping[str, float],
    ) -> int:
        """Register a new version, point ``@challenger`` at it and return its number."""
        ...

    def set_alias(self, name: str, alias: str, version: int) -> None:
        """Point ``alias`` at ``version``."""
        ...

    def delete_alias(self, name: str, alias: str) -> None:
        """Remove ``alias`` (no error if absent)."""
        ...

    def resolve(self, name: str, alias: str) -> int | None:
        """Version the alias points at, or ``None``."""
        ...

    def get_version(self, name: str, version: int) -> ModelVersion:
        """Fetch one version.

        Raises:
            VersionNotFound: If the name or version is unknown.
        """
        ...

    def metrics(self, name: str, version: int) -> Mapping[str, float]:
        """Metrics recorded when the version was registered (read-only).

        Raises:
            VersionNotFound: If the name or version is unknown.
        """
        ...

    def requirements(self, name: str, version: int) -> tuple[str, ...]:
        """Dependencies recorded at registration (empty for old versions).

        Raises:
            VersionNotFound: If the name or version is unknown.
        """
        ...

    def list_versions(self, name: str) -> tuple[ModelVersion, ...]:
        """All versions, ascending by number.

        Raises:
            VersionNotFound: If the name is unknown.
        """
        ...

    def set_tag(self, name: str, version: int, key: str, value: str) -> None:
        """Set or overwrite a version tag."""
        ...

    def fetch_artifact(self, name: str, version: int) -> FetchedArtifact:
        """The version's artifact files on local disk, without loading its plugin.

        The directory is the registry's own copy and must be treated as read-only.

        Raises:
            VersionNotFound: If the name or version is unknown.
        """
        ...

    def load(
        self, name: str, version: int, *, plugins: Mapping[str, type[Any]] | None = None
    ) -> LoadedModel:
        """Load the forecaster of a version.

        ``plugins`` are the installed plugins by name (default: discovered); pass them when
        loading several versions so discovery runs once.

        Raises:
            VersionNotFound: If the name or version is unknown.
        """
        ...


_WRITE_METHODS = frozenset({"register", "set_alias", "delete_alias", "set_tag"})


class ReadOnlyRegistry:
    """Inference-side view: the reads, ``fetch_artifact`` and ``load``; no writes."""

    def __init__(self, inner: ModelRegistry) -> None:
        self._inner = inner

    def resolve(self, name: str, alias: str) -> int | None:
        """See :meth:`ModelRegistry.resolve`."""
        return self._inner.resolve(name, alias)

    def get_version(self, name: str, version: int) -> ModelVersion:
        """See :meth:`ModelRegistry.get_version`."""
        return self._inner.get_version(name, version)

    def metrics(self, name: str, version: int) -> Mapping[str, float]:
        """See :meth:`ModelRegistry.metrics`."""
        return self._inner.metrics(name, version)

    def requirements(self, name: str, version: int) -> tuple[str, ...]:
        """See :meth:`ModelRegistry.requirements`."""
        return self._inner.requirements(name, version)

    def list_versions(self, name: str) -> tuple[ModelVersion, ...]:
        """See :meth:`ModelRegistry.list_versions`."""
        return self._inner.list_versions(name)

    def fetch_artifact(self, name: str, version: int) -> FetchedArtifact:
        """See :meth:`ModelRegistry.fetch_artifact`."""
        return self._inner.fetch_artifact(name, version)

    def load(
        self, name: str, version: int, *, plugins: Mapping[str, type[Any]] | None = None
    ) -> LoadedModel:
        """See :meth:`ModelRegistry.load`."""
        return self._inner.load(name, version, plugins=plugins)

    def __getattr__(self, attr: str) -> Any:
        # Only reached for attributes not defined above, so write access fails loudly.
        if attr in _WRITE_METHODS:
            raise ReadOnlyRegistryError(f"registry is read-only; {attr!r} is not available")
        raise AttributeError(attr)
