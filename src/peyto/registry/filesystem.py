"""Filesystem model registry (dev, tests and single-host deployments)."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from peyto.contracts import ArtifactManifest
from peyto.registry.deps import write_requirements_file
from peyto.registry.loader import LoadedModel, load_forecaster
from peyto.registry.port import (
    ALIAS_CHALLENGER,
    FetchedArtifact,
    ModelVersion,
    RegistrationManifest,
    VersionNotFound,
    artifact_id_for,
    validate_alias,
    validate_model_name,
)

__all__ = ["FilesystemRegistry"]

_LOCK = ".lock"
_ALIASES = "aliases.json"
_ARTIFACT = "artifact.json"
_VERSION = "version.json"
_MODEL = "model"


def _write_json(path: Path, data: Any) -> None:
    """Atomically write ``data`` as JSON (temp file in the same directory + replace)."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))


class FilesystemRegistry:
    """Registry stored as ``root/<name>/versions/<n>/{model/,artifact.json,version.json}``.

    Version numbers are allocated under a per-model ``flock``; JSON is written atomically;
    versions are never deleted.
    """

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

    # -- paths and locking -------------------------------------------------------------
    def _model_dir(self, name: str) -> Path:
        return self._root / validate_model_name(name)

    def _version_dir(self, name: str, version: int) -> Path:
        return self._model_dir(name) / "versions" / str(version)

    @contextmanager
    def _locked(self, name: str) -> Iterator[Path]:
        model = self._model_dir(name)
        (model / "versions").mkdir(parents=True, exist_ok=True)
        with (model / _LOCK).open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield model
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _numbers(self, name: str) -> list[int]:
        versions = self._model_dir(name) / "versions"
        if not versions.is_dir():
            return []
        return sorted(
            int(p.name) for p in versions.iterdir() if p.name.isdigit() and (p / _VERSION).exists()
        )

    def _aliases(self, name: str) -> dict[str, int]:
        path = self._model_dir(name) / _ALIASES
        return {k: int(v) for k, v in _read_json(path).items()} if path.exists() else {}

    def _require(self, name: str, version: int) -> Path:
        directory = self._version_dir(name, version)
        if not (directory / _VERSION).exists():
            raise VersionNotFound(f"model {name!r} has no version {version}")
        return directory

    # -- writes ------------------------------------------------------------------------
    def register(
        self,
        name: str,
        model_dir: str,
        artifact: ArtifactManifest,
        manifest: RegistrationManifest,
        metrics: Mapping[str, float],
    ) -> int:
        """Copy ``model_dir`` into a new version and point ``@challenger`` at it."""
        manifest = manifest.with_requirements()
        with self._locked(name) as model:
            numbers = self._numbers(name)
            number = (numbers[-1] if numbers else 0) + 1
            staging = Path(tempfile.mkdtemp(dir=model / "versions", prefix=".staging-"))
            try:
                shutil.copytree(model_dir, staging / _MODEL)
                _write_json(staging / _ARTIFACT, _artifact_to_json(artifact))
                _write_json(
                    staging / _VERSION,
                    {
                        "run_id": manifest.run_id,
                        "tags": manifest.to_tags(),
                        "created_at": datetime.now(UTC).isoformat(),
                        "metrics": dict(metrics),
                        "params": dict(manifest.params),
                    },
                )
                write_requirements_file(staging / "requirements.txt", manifest.requirements)
                final = model / "versions" / str(number)
                if final.exists():  # leftover from a crash before version.json existed
                    shutil.rmtree(final)
                os.replace(staging, final)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            self._put_alias(model, name, ALIAS_CHALLENGER, number)
        return number

    def _put_alias(self, model: Path, name: str, alias: str, version: int | None) -> None:
        aliases = self._aliases(name)
        if version is None:
            aliases.pop(alias, None)
        else:
            aliases[alias] = version
        _write_json(model / _ALIASES, aliases)

    def set_alias(self, name: str, alias: str, version: int) -> None:
        """Point ``alias`` at an existing ``version``."""
        validate_alias(alias)
        with self._locked(name) as model:
            self._require(name, version)
            self._put_alias(model, name, alias, version)

    def delete_alias(self, name: str, alias: str) -> None:
        """Remove ``alias`` if present."""
        validate_alias(alias)
        with self._locked(name) as model:
            self._put_alias(model, name, alias, None)

    def set_tag(self, name: str, version: int, key: str, value: str) -> None:
        """Set a tag on an existing version."""
        with self._locked(name):
            path = self._require(name, version) / _VERSION
            data = _read_json(path)
            data["tags"][key] = str(value)
            _write_json(path, data)

    # -- reads -------------------------------------------------------------------------
    def resolve(self, name: str, alias: str) -> int | None:
        """Version ``alias`` points at, or ``None``."""
        validate_alias(alias)
        return self._aliases(name).get(alias)

    def get_version(self, name: str, version: int) -> ModelVersion:
        """Fetch one version.

        Raises:
            VersionNotFound: If unknown.
        """
        data = _read_json(self._require(name, version) / _VERSION)
        aliases = tuple(sorted(a for a, v in self._aliases(name).items() if v == version))
        return ModelVersion(
            name=name,
            number=version,
            run_id=data["run_id"],
            tags=dict(data["tags"]),
            aliases=aliases,
            created_at=datetime.fromisoformat(data["created_at"]),
        )

    def metrics(self, name: str, version: int) -> Mapping[str, float]:
        """Metrics recorded at registration.

        Raises:
            VersionNotFound: If unknown.
        """
        data = _read_json(self._require(name, version) / _VERSION)
        return {str(k): float(v) for k, v in data.get("metrics", {}).items()}

    def requirements(self, name: str, version: int) -> tuple[str, ...]:
        """Dependencies recorded at registration (empty for old versions).

        Raises:
            VersionNotFound: If unknown.
        """
        requirements_path = self._require(name, version) / "requirements.txt"
        if not requirements_path.exists():
            return ()
        return tuple(
            line.strip()
            for line in requirements_path.read_text("utf-8").splitlines()
            if line.strip()
        )

    def list_versions(self, name: str) -> tuple[ModelVersion, ...]:
        """All versions ascending.

        Raises:
            VersionNotFound: If the model has no versions.
        """
        numbers = self._numbers(name)
        if not numbers:
            raise VersionNotFound(f"unknown model {name!r}")
        return tuple(self.get_version(name, n) for n in numbers)

    def fetch_artifact(self, name: str, version: int) -> FetchedArtifact:
        """The version's ``model/`` directory (read-only use) and its manifest.

        Raises:
            VersionNotFound: If unknown.
        """
        directory = self._require(name, version)
        artifact = _artifact_from_json(_read_json(directory / _ARTIFACT))
        return FetchedArtifact(
            path=directory / _MODEL,
            manifest=artifact,
            artifact_id=artifact_id_for(name, version, artifact),
        )

    def load(
        self, name: str, version: int, *, plugins: Mapping[str, type[Any]] | None = None
    ) -> LoadedModel:
        """Restore the forecaster of a version via the plugin loader."""
        info = self.get_version(name, version)
        directory = self._version_dir(name, version)
        artifact = _artifact_from_json(_read_json(directory / _ARTIFACT))
        forecaster = load_forecaster(
            str(directory / _MODEL),
            artifact,
            image_tag=info.tags.get("image_tag"),
            plugins=plugins,
        )
        return LoadedModel(name=name, version=version, artifact=artifact, forecaster=forecaster)


def _artifact_to_json(artifact: ArtifactManifest) -> dict[str, Any]:
    return artifact.to_json()


def _artifact_from_json(data: Mapping[str, Any]) -> ArtifactManifest:
    return ArtifactManifest.from_json(data)
