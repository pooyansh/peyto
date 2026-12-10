"""Run submission refuses a model version whose dependencies drifted (policy refuse)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from contract import make_manifest, save_model

from peyto.api.routes.runs import Conflict, _resolve_model
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry import DepsPolicy, FilesystemRegistry, depcheck


@pytest.fixture(autouse=True)
def _clear_warned() -> None:
    depcheck._WARNED.clear()


def _registry(tmp_path: Path) -> FilesystemRegistry:
    registry = FilesystemRegistry(tmp_path / "reg")
    _, artifact = save_model(tmp_path / "m")
    manifest = dataclasses.replace(make_manifest(), requirements=("numpy==0.0.1",))
    registry.register("demo", str(tmp_path / "m"), artifact, manifest, {})
    return registry


def _resolve(registry: FilesystemRegistry, policy: DepsPolicy) -> int | None:
    body: Any = SimpleNamespace(kind="predict", model_version=1, spec="demo")
    spec: Any = SimpleNamespace(horizon=SimpleNamespace(steps=5))
    assert SeasonalNaive.name == "seasonal_naive"
    return _resolve_model(body, spec, "adhoc", registry, policy)


def test_resolve_model_under_refuse_conflicts_with_the_mismatch(tmp_path: Path) -> None:
    with pytest.raises(Conflict) as exc:
        _resolve(_registry(tmp_path), "refuse")
    assert exc.value.detail == "model version is not runnable"
    assert "numpy 0.0.1→" in exc.value.reasons[0]


def test_resolve_model_under_warn_accepts_the_version(tmp_path: Path) -> None:
    assert _resolve(_registry(tmp_path), "warn") == 1
