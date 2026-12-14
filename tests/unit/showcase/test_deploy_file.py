"""The showcase deployment file is a valid deployment (storage aside, until it is merged)."""

from __future__ import annotations

from pathlib import Path

import yaml

from peyto.deploy.config import DeployConfig

FILE = Path(__file__).parents[3] / "showcase" / "deploy.showcase.yaml"


def _document() -> dict[str, object]:
    loaded = yaml.safe_load(FILE.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_deployment_runs_models_in_docker_with_a_big_isolated_profile() -> None:
    document = _document()
    document.pop("storage")  # needs the storage block of feat/compose-data-dir
    config = DeployConfig.model_validate(document)
    assert config.models.executor == "docker"
    assert config.models.allowed_repositories == ("localhost:5050/peyto/models",)
    big = config.models.profiles["big"]
    assert (big.cpu, big.memory_mib, big.isolated) == (4, 8192, True)
    assert "default" in config.models.profiles


def test_data_dir_is_an_absolute_placeholder_path() -> None:
    storage = _document()["storage"]
    assert isinstance(storage, dict) and str(storage["data_dir"]).startswith("/")
