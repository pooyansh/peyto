"""Loader and ``runnable`` tests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from contract import save_model

from peyto.contracts import ArtifactManifest, Capabilities
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry import ModelVersion, PluginNotInstalled, load_forecaster, runnable


def _artifact(tmp_path: Path, **changes: str) -> ArtifactManifest:
    _, artifact = save_model(tmp_path / "m")
    return ArtifactManifest(
        files=artifact.files,
        plugin=changes.get("plugin", artifact.plugin),
        plugin_version=changes.get("plugin_version", artifact.plugin_version),
        params=artifact.params,
    )


def _version(artifact: ArtifactManifest, **tags: str) -> ModelVersion:
    return ModelVersion(
        name="m",
        number=1,
        run_id="r",
        tags=tags,
        aliases=(),
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_load_forecaster_uses_discovered_plugins_by_default(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    assert isinstance(load_forecaster(str(tmp_path / "m"), artifact), SeasonalNaive)


def test_load_forecaster_missing_plugin_raises_with_image_tag(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, plugin="ghost", plugin_version="1.2")
    with pytest.raises(PluginNotInstalled, match="needs image img:7") as exc:
        load_forecaster(str(tmp_path / "m"), artifact, image_tag="img:7", plugins={})
    assert (exc.value.plugin, exc.value.plugin_version, exc.value.image_tag) == (
        "ghost",
        "1.2",
        "img:7",
    )


def test_load_forecaster_version_mismatch_raises(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, plugin_version="9.9.9")
    with pytest.raises(PluginNotInstalled) as exc:
        load_forecaster(
            str(tmp_path / "m"),
            artifact,
            image_tag="img:1",
            plugins={"seasonal_naive": SeasonalNaive},
        )
    assert exc.value.image_tag == "img:1"
    assert exc.value.plugin_version == "9.9.9"


def test_runnable_ok_returns_no_problems(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    problems = runnable(
        _version(artifact),
        artifact,
        installed={"seasonal_naive": SeasonalNaive},
        horizon_requested=10,
        features_exist=lambda _v: True,
    )
    assert problems == []


def test_runnable_reports_missing_plugin_with_image(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, plugin="ghost", plugin_version="1.2")
    problems = runnable(
        _version(artifact, image_tag="img:3"), artifact, installed={}, horizon_requested=1
    )
    assert problems == ["plugin ghost==1.2 not installed; needs image img:3"]


def test_runnable_reports_horizon_and_missing_features(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)

    class Short(SeasonalNaive):
        capabilities = Capabilities(
            requires_fit=False,
            global_model=False,
            past_covariates=False,
            future_covariates=False,
            static_covariates=False,
            output="quantile",
            max_horizon=3,
        )

    problems = runnable(
        _version(artifact),
        artifact,
        installed={"seasonal_naive": Short},
        horizon_requested=5,
        features_exist=lambda _v: False,
    )
    assert problems == ["horizon 5 exceeds model max_horizon 3", "feature service missing"]


class _Catalog:
    """The catalog's ``image`` lookup for ``runnable``: active refs by digest reference."""

    def __init__(self, ref: str, *, max_horizon: int | None = None) -> None:
        from peyto.executor.port import ImageRef
        from peyto.plugins.catalog import PluginInfo

        caps = Capabilities(
            requires_fit=True,
            global_model=True,
            past_covariates=False,
            future_covariates=False,
            static_covariates=False,
            output="point",
            max_horizon=max_horizon,
        )
        self._info = PluginInfo(
            name="ghost",
            version="1.0",
            capabilities=caps,
            params_schema={},
            incremental=False,
            image=ImageRef.parse(ref),
        )
        self._ref = ref

    def image(self, ref: object, *, include_retired: bool = False) -> object:
        assert include_retired, "an existing version must be found even when its image is retired"
        return self._info if str(ref) == self._ref else None


IMAGE = f"registry.example.com/peyto/models@sha256:{'a' * 64}"


def test_runnable_model_image_needs_container_backend(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, plugin="ghost", plugin_version="1.0")
    version = _version(artifact, model_image=IMAGE)
    catalog = _Catalog(IMAGE)
    kwargs = {"installed": {}, "horizon_requested": 3, "catalog": catalog}
    assert runnable(version, artifact, container_backend=True, **kwargs) == []  # type: ignore[arg-type]
    problems = runnable(version, artifact, container_backend=False, **kwargs)  # type: ignore[arg-type]
    assert problems == [f"needs model image {IMAGE}; this deployment has no container executor"]


def test_runnable_model_image_must_be_in_the_catalog(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, plugin="ghost", plugin_version="1.0")
    version = _version(artifact, model_image=IMAGE)
    other = _Catalog(IMAGE.replace("a" * 64, "b" * 64))
    problems = runnable(
        version,
        artifact,
        installed={},
        horizon_requested=1,
        catalog=other,  # type: ignore[arg-type]
        container_backend=True,
    )
    assert problems == [f"model image {IMAGE} is not in the catalog"]


def test_runnable_model_image_checks_the_images_max_horizon(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, plugin="ghost", plugin_version="1.0")
    version = _version(artifact, model_image=IMAGE)
    problems = runnable(
        version,
        artifact,
        installed={},
        horizon_requested=9,
        catalog=_Catalog(IMAGE, max_horizon=4),  # type: ignore[arg-type]
        container_backend=True,
    )
    assert problems == ["horizon 9 exceeds model max_horizon 4"]


def test_a_version_without_model_image_still_needs_its_plugin_installed(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, plugin="ghost", plugin_version="1.0")
    problems = runnable(
        _version(artifact), artifact, installed={}, horizon_requested=1, container_backend=True
    )
    assert problems and "not installed" in problems[0]
