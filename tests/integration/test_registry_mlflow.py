"""MLflow registry adapter: shared contract suite plus mlflow-specific checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from contract import RegistryContract, make_manifest, save_model

from peyto.registry import ReadOnlyRegistry, ReadOnlyRegistryError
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
