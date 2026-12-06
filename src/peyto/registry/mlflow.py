"""MLflow model registry adapter (optional dependency: ``pip install peyto[mlflow]``).

The module name shadows nothing at runtime because imports are absolute; ``mlflow`` itself is
imported lazily inside methods so ``import peyto.registry`` works without it.

Registration is serialised with a process-local lock: MLflow's SQL stores allocate version
numbers with a read-then-insert that can collide under concurrent writers. Across processes,
the store's own retry/uniqueness handling applies.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from peyto.contracts import ArtifactManifest
from peyto.registry.filesystem import _artifact_from_json, _artifact_to_json
from peyto.registry.loader import LoadedModel, load_forecaster
from peyto.registry.port import (
    ALIAS_CHALLENGER,
    ModelVersion,
    RegistrationManifest,
    VersionNotFound,
    validate_alias,
    validate_model_name,
)

if TYPE_CHECKING:
    from mlflow import MlflowClient

__all__ = ["MlflowRegistry"]

_MODEL_PATH = "model"
_MANIFEST_FILE = "manifest.json"
_RESOURCE_DOES_NOT_EXIST = "RESOURCE_DOES_NOT_EXIST"
_MS_PER_SECOND = 1000


class MlflowRegistry:
    """``ModelRegistry`` backed by an MLflow tracking + registry server.

    Uses ``MlflowClient`` throughout (no global fluent state). ``artifact_root`` optionally
    overrides the artifact location of the ``peyto`` experiment the training runs live in.
    """

    def __init__(
        self,
        tracking_uri: str,
        registry_uri: str | None = None,
        artifact_root: str | None = None,
    ) -> None:
        from mlflow import MlflowClient

        self._client: MlflowClient = MlflowClient(tracking_uri, registry_uri)
        self._artifact_root = artifact_root
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, int], LoadedModel] = {}
        self._cache_dir = Path(tempfile.mkdtemp(prefix="peyto-mlflow-"))

    # -- helpers -----------------------------------------------------------------------
    def _is_missing(self, exc: Exception) -> bool:
        from mlflow.exceptions import MlflowException

        return isinstance(exc, MlflowException) and exc.error_code == _RESOURCE_DOES_NOT_EXIST

    def _ensure_model(self, name: str) -> None:
        from mlflow.exceptions import MlflowException

        try:
            self._client.get_registered_model(name)
        except MlflowException as exc:
            if not self._is_missing(exc):
                raise
            self._client.create_registered_model(name)

    def _experiment_id(self) -> str:
        experiment = self._client.get_experiment_by_name("peyto")
        if experiment is not None:
            return str(experiment.experiment_id)
        return str(self._client.create_experiment("peyto", artifact_location=self._artifact_root))

    def _alias_map(self, name: str) -> dict[str, int]:
        from mlflow.exceptions import MlflowException

        try:
            model = self._client.get_registered_model(name)
        except MlflowException as exc:
            if self._is_missing(exc):
                raise VersionNotFound(f"unknown model {name!r}") from exc
            raise
        return {alias: int(v) for alias, v in model.aliases.items()}

    def _get_mv(self, name: str, version: int) -> Any:
        from mlflow.exceptions import MlflowException

        try:
            return self._client.get_model_version(name, str(version))
        except MlflowException as exc:
            if self._is_missing(exc):
                raise VersionNotFound(f"model {name!r} has no version {version}") from exc
            raise

    def _to_version(self, mv: Any, aliases: Mapping[str, int]) -> ModelVersion:
        number = int(mv.version)
        tags = dict(mv.tags)
        return ModelVersion(
            name=mv.name,
            number=number,
            run_id=tags.get("platform_run_id", ""),
            tags=tags,
            aliases=tuple(sorted(a for a, v in aliases.items() if v == number)),
            created_at=datetime.fromtimestamp(mv.creation_timestamp / _MS_PER_SECOND, tz=UTC),
        )

    # -- writes ------------------------------------------------------------------------
    def register(
        self,
        name: str,
        model_dir: str,
        artifact: ArtifactManifest,
        manifest: RegistrationManifest,
        metrics: Mapping[str, float],
    ) -> int:
        """Log a training run with a pyfunc model, register it and point ``@challenger``."""
        validate_model_name(name)
        with self._lock:
            run_id = self._log_run(name, model_dir, artifact, manifest, metrics)
            self._ensure_model(name)
            mv = self._client.create_model_version(
                name, f"runs:/{run_id}/{_MODEL_PATH}", run_id=run_id
            )
            for key, value in manifest.to_tags().items():
                self._client.set_model_version_tag(name, mv.version, key, value)
            self._client.set_registered_model_alias(name, ALIAS_CHALLENGER, mv.version)
            return int(mv.version)

    def _log_run(
        self,
        name: str,
        model_dir: str,
        artifact: ArtifactManifest,
        manifest: RegistrationManifest,
        metrics: Mapping[str, float],
    ) -> str:
        import mlflow.pyfunc

        from peyto.registry._pyfunc import MANIFEST_KEY, MODEL_DIR_KEY, ForecasterPyFunc

        client = self._client
        run = client.create_run(
            self._experiment_id(),
            tags={"mlflow.runName": f"{name}.train", "platform_run_id": manifest.run_id},
        )
        run_id = str(run.info.run_id)
        try:
            for key, value in manifest.params.items():
                client.log_param(run_id, key, str(value))
            for key, metric in metrics.items():
                client.log_metric(run_id, key, float(metric))
            artifact_json = _artifact_to_json(artifact)
            client.log_dict(run_id, artifact_json, _MANIFEST_FILE)
            with tempfile.TemporaryDirectory() as tmp:
                # Stable names: pyfunc stores each artifact under its basename.
                staged_dir = Path(tmp) / "model_dir"
                shutil.copytree(model_dir, staged_dir)
                manifest_path = Path(tmp) / "artifact_manifest.json"
                manifest_path.write_text(json.dumps(artifact_json), "utf-8")
                saved = Path(tmp) / _MODEL_PATH
                mlflow.pyfunc.save_model(
                    path=str(saved),
                    python_model=ForecasterPyFunc(),
                    artifacts={MODEL_DIR_KEY: str(staged_dir), MANIFEST_KEY: str(manifest_path)},
                    pip_requirements=[],
                )
                client.log_artifacts(run_id, str(saved), _MODEL_PATH)
        except BaseException:
            client.set_terminated(run_id, "FAILED")
            raise
        client.set_terminated(run_id, "FINISHED")
        return run_id

    def set_alias(self, name: str, alias: str, version: int) -> None:
        """Point ``alias`` at an existing ``version``."""
        validate_alias(alias)
        self._get_mv(name, version)
        self._client.set_registered_model_alias(name, alias, str(version))

    def delete_alias(self, name: str, alias: str) -> None:
        """Remove ``alias`` if present."""
        from mlflow.exceptions import MlflowException

        validate_alias(alias)
        try:
            self._client.delete_registered_model_alias(name, alias)
        except MlflowException as exc:
            if not self._is_missing(exc):
                raise

    def set_tag(self, name: str, version: int, key: str, value: str) -> None:
        """Set a tag on an existing version."""
        self._get_mv(name, version)
        self._client.set_model_version_tag(name, str(version), key, str(value))

    # -- reads -------------------------------------------------------------------------
    def resolve(self, name: str, alias: str) -> int | None:
        """Version ``alias`` points at, or ``None``."""
        from mlflow.exceptions import MlflowException

        validate_alias(alias)
        try:
            return int(self._client.get_model_version_by_alias(name, alias).version)
        except MlflowException as exc:
            if self._is_missing(exc) or _is_alias_not_found(exc):
                return None
            raise

    def get_version(self, name: str, version: int) -> ModelVersion:
        """Fetch one version.

        Raises:
            VersionNotFound: If the name or version is unknown.
        """
        mv = self._get_mv(name, version)
        return self._to_version(mv, self._alias_map(name))

    def list_versions(self, name: str) -> tuple[ModelVersion, ...]:
        """All versions ascending.

        Raises:
            VersionNotFound: If the model is unknown or has no versions.
        """
        aliases = self._alias_map(name)
        found = self._client.search_model_versions(f"name = '{name}'", max_results=10_000)
        if not found:
            raise VersionNotFound(f"unknown model {name!r}")
        return tuple(self._to_version(mv, aliases) for mv in sorted(found, key=_number))

    def load(self, name: str, version: int) -> LoadedModel:
        """Download the version's artifacts and restore its forecaster (cached)."""
        cached = self._cache.get((name, version))
        if cached is not None:
            return cached
        info = self.get_version(name, version)
        mv = self._get_mv(name, version)
        dest = self._cache_dir / name / str(version)
        dest.mkdir(parents=True, exist_ok=True)
        local = Path(self._client.download_artifacts(mv.run_id, _MODEL_PATH, str(dest)))
        data = json.loads((local / "artifacts" / "artifact_manifest.json").read_text("utf-8"))
        artifact = _artifact_from_json(data)
        forecaster = load_forecaster(
            str(local / "artifacts" / "model_dir"),
            artifact,
            image_tag=info.tags.get("image_tag"),
        )
        loaded = LoadedModel(name=name, version=version, artifact=artifact, forecaster=forecaster)
        self._cache[(name, version)] = loaded
        return loaded


def _number(mv: Any) -> int:
    return int(mv.version)


def _is_alias_not_found(exc: Exception) -> bool:
    # MLflow reports a missing alias as INVALID_PARAMETER_VALUE ("... alias x not found").
    return "not found" in str(exc).lower()
