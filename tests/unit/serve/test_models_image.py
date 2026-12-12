"""A champion trained in a model image is refused by serve, with the reason shown."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pytest
from contract import make_manifest, save_model
from fastapi import HTTPException
from fastapi.testclient import TestClient
from serve_fakes import Env, make_grid, make_spec

from peyto.registry import ALIAS_CHAMPION, FilesystemRegistry
from peyto.serve.app import _serving
from peyto.serve.models import ImageOnlyModel, ModelCache, ServedSpec, registry_loader

SPEC = "spec_a"
IMAGE = f"registry.example.com/peyto/models@sha256:{'a' * 64}"


@pytest.fixture
def registry(tmp_path: Path) -> FilesystemRegistry:
    return FilesystemRegistry(tmp_path / "reg")


def register(registry: FilesystemRegistry, tmp_path: Path, *, plugin: str, image: bool) -> int:
    directory = tmp_path / "m"
    _, artifact = save_model(directory)
    artifact = dataclasses.replace(artifact, plugin=plugin)
    manifest = dataclasses.replace(make_manifest(), plugin=plugin)
    number = registry.register(SPEC, str(directory), artifact, manifest, {})
    if image:
        registry.set_tag(SPEC, number, "model_image", IMAGE)
    registry.set_alias(SPEC, ALIAS_CHAMPION, number)
    return number


def cache_for(registry: FilesystemRegistry) -> ModelCache:
    return ModelCache(
        registry,
        (SPEC,),
        lambda _: ServedSpec(1, make_spec(), make_grid()),
        loader=registry_loader(registry),
    )


def test_serve_refuses_image_only_champion_with_reason(
    registry: FilesystemRegistry, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    number = register(registry, tmp_path, plugin="ghost", image=True)
    with pytest.raises(ImageOnlyModel, match=f"needs model image {IMAGE}; online serving"):
        registry_loader(registry)(SPEC, number)
    cache = cache_for(registry)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            cache.refresh()
    assert not cache.ready()
    assert cache.refusals() == {
        SPEC: f"needs model image {IMAGE}; online serving runs in-process (I-23)"
    }
    assert len([r for r in caplog.records if IMAGE in r.getMessage()]) == 1
    assert [r for r in caplog.records if r.exc_info] == []


def test_a_missing_plugin_without_a_model_image_is_not_an_image_refusal(
    registry: FilesystemRegistry, tmp_path: Path
) -> None:
    number = register(registry, tmp_path, plugin="ghost", image=False)
    with pytest.raises(Exception) as exc:
        registry_loader(registry)(SPEC, number)
    assert not isinstance(exc.value, ImageOnlyModel)


def test_a_version_trained_in_an_image_is_refused_even_when_its_plugin_is_installed(
    registry: FilesystemRegistry, tmp_path: Path
) -> None:
    number = register(registry, tmp_path, plugin="seasonal_naive", image=True)
    with pytest.raises(ImageOnlyModel, match="online serving runs in-process"):
        registry_loader(registry)(SPEC, number)


def test_an_installed_plugin_without_a_model_image_tag_serves(
    registry: FilesystemRegistry, tmp_path: Path
) -> None:
    number = register(registry, tmp_path, plugin="seasonal_naive", image=False)
    assert registry_loader(registry)(SPEC, number).version == number


def test_readiness_and_503_show_the_refusal(registry: FilesystemRegistry, tmp_path: Path) -> None:
    register(registry, tmp_path, plugin="ghost", image=True)
    env = Env()
    cache = cache_for(registry)
    cache.refresh()
    # Serve the app from the image-refusing cache instead of the fake one.
    env.app.state.cache = cache
    client = TestClient(env.app)
    ready = client.get("/readyz")
    assert ready.status_code == 503
    assert ready.json()["refused"] == {SPEC: cache.refusals()[SPEC]}
    with pytest.raises(HTTPException) as exc:
        _serving(cache, SPEC, None)
    assert exc.value.status_code == 503
    assert f"needs model image {IMAGE}; online serving runs in-process" in str(exc.value.detail)
