"""Shared registry settings: env parsing and builder."""

from __future__ import annotations

from pathlib import Path

import pytest

from peyto.registry import FilesystemRegistry, RegistrySettings, build_registry


def test_from_env_defaults_to_filesystem_and_maps_empty_to_none() -> None:
    cfg = RegistrySettings.from_env({"PEYTO_REGISTRY_ROOT": "/r", "MLFLOW_TRACKING_URI": ""})
    assert cfg.registry == "filesystem"
    assert cfg.registry_root == "/r"
    assert cfg.mlflow_tracking_uri is None


def test_from_env_rejects_unknown_registry() -> None:
    with pytest.raises(ValueError):
        RegistrySettings.from_env({"PEYTO_REGISTRY": "http://mlflow:5000"})


def test_build_registry_filesystem(tmp_path: Path) -> None:
    reg = build_registry(RegistrySettings(registry_root=str(tmp_path)))
    assert isinstance(reg, FilesystemRegistry)


@pytest.mark.parametrize(
    ("env", "missing"),
    [
        ({}, "PEYTO_REGISTRY_ROOT"),
        ({"PEYTO_REGISTRY": "mlflow"}, "MLFLOW_TRACKING_URI"),
    ],
)
def test_build_registry_names_the_missing_variable(env: dict[str, str], missing: str) -> None:
    with pytest.raises(ValueError, match=missing):
        build_registry(RegistrySettings.from_env(env))


def test_deps_check_defaults_to_warn_and_reads_the_variable() -> None:
    assert RegistrySettings.from_env({"PEYTO_REGISTRY_ROOT": "/r"}).deps_check == "warn"
    env = {"PEYTO_REGISTRY_ROOT": "/r", "PEYTO_DEPS_CHECK": "refuse"}
    assert RegistrySettings.from_env(env).deps_check == "refuse"


def test_deps_check_rejects_a_bad_value_naming_the_variable() -> None:
    with pytest.raises(ValueError, match="PEYTO_DEPS_CHECK"):
        RegistrySettings.from_env({"PEYTO_REGISTRY_ROOT": "/r", "PEYTO_DEPS_CHECK": "strict"})
