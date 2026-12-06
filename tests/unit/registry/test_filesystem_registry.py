"""Contract suite plus filesystem-specific behaviour."""

from __future__ import annotations

from pathlib import Path

import pytest
from contract import NAME, RegistryContract, make_manifest

from peyto.contracts import ArtifactManifest
from peyto.registry import FilesystemRegistry, ModelRegistry, ReadOnlyRegistry, validate_model_name


class TestFilesystemRegistry(RegistryContract):
    @pytest.fixture
    def registry(self, tmp_path: Path) -> ModelRegistry:
        return FilesystemRegistry(tmp_path / "registry")


def test_filesystem_registry_satisfies_protocol(tmp_path: Path) -> None:
    assert isinstance(FilesystemRegistry(tmp_path), ModelRegistry)


def test_layout_and_state_survive_new_instance(
    tmp_path: Path, saved_model: tuple[Path, ArtifactManifest]
) -> None:
    root = tmp_path / "reg"
    directory, artifact = saved_model
    FilesystemRegistry(root).register(NAME, str(directory), artifact, make_manifest(), {"m": 1.0})
    version_dir = root / NAME / "versions" / "1"
    assert (version_dir / "model" / "params.json").exists()
    assert (version_dir / "artifact.json").exists()
    assert (version_dir / "version.json").exists()
    assert (root / NAME / "aliases.json").exists()
    again = FilesystemRegistry(root)
    assert again.resolve(NAME, "challenger") == 1
    assert again.get_version(NAME, 1).tags["gate"] == "pending"


@pytest.mark.parametrize("name", ["../evil", "a/b", "", ".hidden", "sp ace"])
def test_invalid_model_names_rejected(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="model name"):
        validate_model_name(name)
    with pytest.raises(ValueError, match="model name"):
        FilesystemRegistry(tmp_path).resolve(name, "challenger")


def test_read_only_registry_has_no_hidden_write_attributes(tmp_path: Path) -> None:
    ro = ReadOnlyRegistry(FilesystemRegistry(tmp_path))
    with pytest.raises(AttributeError):
        ro.something_else  # noqa: B018


def test_version_json_persists_params_and_metrics(
    tmp_path: Path, saved_model: tuple[Path, ArtifactManifest]
) -> None:
    import json

    root = tmp_path / "reg"
    directory, artifact = saved_model
    FilesystemRegistry(root).register(NAME, str(directory), artifact, make_manifest(), {"m": 1.0})
    data = json.loads((root / NAME / "versions" / "1" / "version.json").read_text("utf-8"))
    assert data["params"] == {"season_length": 5}
    assert data["metrics"] == {"m": 1.0}
