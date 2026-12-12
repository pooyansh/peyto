"""MLflow registry adapter: shared contract suite plus mlflow-specific checks."""

from __future__ import annotations

import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from contract import RegistryContract, make_manifest, save_model
from mlflow.exceptions import MlflowException

from peyto.registry import ReadOnlyRegistry, ReadOnlyRegistryError, VersionNotFound
from peyto.registry.deps import compute_deps_hash
from peyto.registry.mlflow import MlflowRegistry

pytestmark = pytest.mark.integration


@pytest.fixture
def mlflow_registry(tmp_path: Path) -> MlflowRegistry:
    # The default experiment's artifact root must live under tmp_path; the adapter's
    # own experiment is created lazily by MlflowRegistry with the store's default root.
    return MlflowRegistry(
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        artifact_root=(tmp_path / "artifacts").as_uri(),
    )


class TestMlflowRegistry(RegistryContract):
    @pytest.fixture
    def registry(self, mlflow_registry: MlflowRegistry) -> MlflowRegistry:
        return mlflow_registry


def test_import_peyto_registry_does_not_import_mlflow() -> None:
    code = "import sys, peyto.registry; sys.exit(1 if 'mlflow' in sys.modules else 0)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_lazy_export_exposes_mlflow_registry() -> None:
    import peyto.registry as pkg

    assert pkg.MlflowRegistry is MlflowRegistry


def test_read_only_wrapper_refuses_writes(mlflow_registry: MlflowRegistry, tmp_path: Path) -> None:
    directory = tmp_path / "m"
    _, artifact = save_model(directory)
    ro = ReadOnlyRegistry(mlflow_registry)
    with pytest.raises(ReadOnlyRegistryError):
        ro.register("m", str(directory), artifact, make_manifest(), {})
    with pytest.raises(ReadOnlyRegistryError):
        ro.set_alias("m", "champion", 1)


def test_load_is_cached(mlflow_registry: MlflowRegistry, tmp_path: Path) -> None:
    directory = tmp_path / "m"
    _, artifact = save_model(directory)
    mlflow_registry.register("m", str(directory), artifact, make_manifest(), {"rmse": 1.0})
    assert mlflow_registry.load("m", 1) is mlflow_registry.load("m", 1)


def test_fetch_artifact_is_cached_and_survives_until_close(
    mlflow_registry: MlflowRegistry, tmp_path: Path
) -> None:
    directory = tmp_path / "m"
    _, artifact = save_model(directory)
    mlflow_registry.register("m", str(directory), artifact, make_manifest(), {})
    first = mlflow_registry.fetch_artifact("m", 1)
    assert mlflow_registry.fetch_artifact("m", 1) is first
    assert first.path.is_relative_to(mlflow_registry._cache_dir)
    assert mlflow_registry.load("m", 1).artifact == first.manifest
    mlflow_registry.close()
    assert not first.path.exists()


@pytest.fixture
def registered(mlflow_registry: MlflowRegistry, tmp_path: Path) -> MlflowRegistry:
    directory = tmp_path / "m"
    _, artifact = save_model(directory)
    mlflow_registry.register("m", str(directory), artifact, make_manifest(), {"rmse": 1.0})
    return mlflow_registry


@pytest.mark.parametrize(
    "code", ["RESOURCE_DOES_NOT_EXIST", "INTERNAL_ERROR", "INVALID_PARAMETER_VALUE"]
)
def test_resolve_propagates_generic_not_found_errors(
    registered: MlflowRegistry, monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    def boom(*_: object, **__: object) -> None:
        raise MlflowException("Not Found", error_code=code)

    monkeypatch.setattr(registered._client, "get_model_version_by_alias", boom)
    with pytest.raises(MlflowException):
        registered.resolve("m", "challenger")


def test_resolve_unknown_model_is_none(mlflow_registry: MlflowRegistry) -> None:
    assert mlflow_registry.resolve("ghost", "challenger") is None


def test_register_failure_after_version_creation_deletes_orphan(
    registered: MlflowRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: object, **__: object) -> None:
        raise RuntimeError("alias failed")

    monkeypatch.setattr(registered._client, "set_registered_model_alias", boom)
    _, artifact = save_model(tmp_path / "m2")
    with pytest.raises(RuntimeError, match="alias failed"):
        registered.register("m", str(tmp_path / "m2"), artifact, make_manifest("r2"), {})
    assert [v.number for v in registered.list_versions("m")] == [1]
    with pytest.raises(VersionNotFound):
        registered.get_version("m", 2)


def test_register_sets_tags_in_create_call(
    mlflow_registry: MlflowRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []
    original = mlflow_registry._client.create_model_version

    def spy(*args: object, **kwargs: object) -> object:
        calls.append(dict(kwargs))
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(mlflow_registry._client, "create_model_version", spy)
    directory = tmp_path / "m"
    _, artifact = save_model(directory)
    mlflow_registry.register("m", str(directory), artifact, make_manifest(), {})
    recorded = mlflow_registry.requirements("m", 1)
    assert recorded
    expected = make_manifest().to_tags()
    expected["deps_hash"] = compute_deps_hash(recorded)
    assert calls[0]["tags"] == expected


def test_list_versions_rejects_invalid_name(mlflow_registry: MlflowRegistry) -> None:
    with pytest.raises(ValueError, match="model name"):
        mlflow_registry.list_versions("x' OR name != '")


def test_list_versions_paginates_across_pages(
    mlflow_registry: MlflowRegistry, tmp_path: Path
) -> None:
    directory = tmp_path / "m"
    _, artifact = save_model(directory)
    for i in range(5):
        mlflow_registry.register("m", str(directory), artifact, make_manifest(f"r{i}"), {})
    mlflow_registry._page_size = 2
    assert [v.number for v in mlflow_registry.list_versions("m")] == [1, 2, 3, 4, 5]


def test_concurrent_loads_share_one_model_and_close_removes_cache(
    registered: MlflowRegistry,
) -> None:
    n = 8
    barrier = threading.Barrier(n)

    def worker(_: int) -> object:
        barrier.wait()
        return registered.load("m", 1)

    with ThreadPoolExecutor(max_workers=n) as pool:
        models = list(pool.map(worker, range(n)))
    assert all(m is models[0] for m in models)
    cache_dir = registered._cache_dir
    assert cache_dir.exists()
    registered.close()
    assert not cache_dir.exists()


def test_context_manager_closes(mlflow_registry: MlflowRegistry) -> None:
    cache_dir = mlflow_registry._cache_dir
    with mlflow_registry as reg:
        assert reg is mlflow_registry
    assert not cache_dir.exists()


def test_logged_model_has_no_uv_project_files(registered: MlflowRegistry) -> None:
    client = registered._client
    mv = client.get_model_version("m", "1")
    names = {a.path for a in client.list_artifacts(mv.run_id, "model")}
    assert "model/MLmodel" in names
    assert not {"model/uv.lock", "model/pyproject.toml", "model/.python-version"} & names
