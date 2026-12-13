"""Placement: when a fit needs a container, which image it gets, where a version runs."""

from __future__ import annotations

import copy
from datetime import UTC, datetime
from typing import Any

import pytest

from peyto.contracts import Capabilities
from peyto.executor.port import DEFAULT_PROFILE, ImageRef, ResourceProfile
from peyto.executor.profiles import parse
from peyto.placement import (
    Placement,
    PlacementError,
    needs_container,
    pin_fit_image,
    resolve_version,
)
from peyto.plugins.catalog import PluginInfo
from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry import ModelVersion, PluginNotInstalled
from peyto.specs.model import ForecastSpec

CAPS = Capabilities(
    requires_fit=True,
    global_model=True,
    past_covariates=False,
    future_covariates=False,
    static_covariates=False,
    output="point",
)
IMAGE_A = f"registry.example.com/peyto/models@sha256:{'a' * 64}"
IMAGE_B = f"registry.example.com/peyto/models@sha256:{'b' * 64}"


def info(name: str, version: str, ref: str | None = None) -> PluginInfo:
    return PluginInfo(
        name=name,
        version=version,
        capabilities=CAPS,
        params_schema={},
        incremental=False,
        image=None if ref is None else ImageRef.parse(ref),
    )


class FakeCatalog:
    def __init__(self, installed: list[PluginInfo], images: list[PluginInfo]) -> None:
        self._installed = installed
        self._images = images  # newest first

    def installed_info(self, name: str, version: str | None = None) -> PluginInfo | None:
        for i in self._installed:
            if i.name == name and version in (None, i.version):
                return i
        return None

    def newest_image(self, name: str, version_spec: str = "") -> PluginInfo | None:
        from packaging.specifiers import SpecifierSet

        spec = SpecifierSet(version_spec)
        return next((i for i in self._images if i.name == name and i.version in spec), None)

    def image(self, ref: object) -> PluginInfo | None:
        return next((i for i in self._images if str(i.image) == str(ref)), None)


PROFILES = parse('{"iso": {"isolated": true}, "big": {"cpu": 4}}')


@pytest.fixture
def make_spec(spec_dict: dict[str, Any]) -> Any:
    def make(**model: Any) -> ForecastSpec:
        d = copy.deepcopy(spec_dict)
        d["model"].update(model)
        return ForecastSpec.model_validate(d)

    return make


CLASSES = {"seasonal_naive": SeasonalNaive}
INSTALLED = [info("seasonal_naive", "0.1.0")]


def catalog(images: list[PluginInfo] | None = None) -> Any:
    return FakeCatalog(INSTALLED, images or [])


def test_installed_plugin_runs_inprocess_and_records_no_image(make_spec: Any) -> None:
    spec = make_spec()
    assert needs_container(spec, catalog(), PROFILES) is False
    assert pin_fit_image(spec, catalog(), PROFILES, container_backend=True) is None
    assert pin_fit_image(spec, catalog(), PROFILES, container_backend=False) is None


def test_a_non_isolated_profile_alone_changes_nothing(make_spec: Any) -> None:
    assert needs_container(make_spec(compute="big"), catalog(), PROFILES) is False


def test_missing_plugin_needs_container(make_spec: Any) -> None:
    assert needs_container(make_spec(plugin="other"), catalog(), PROFILES) is True


def test_installed_plugin_at_an_unaccepted_version_needs_container(make_spec: Any) -> None:
    assert needs_container(make_spec(plugin_version=">=5"), catalog(), PROFILES) is True


def test_pin_forces_container_even_when_installed(make_spec: Any) -> None:
    spec = make_spec(image=IMAGE_A)
    images = [info("seasonal_naive", "0.1.0", IMAGE_A)]
    assert needs_container(spec, catalog(images), PROFILES) is True
    assert pin_fit_image(spec, catalog(images), PROFILES, container_backend=True) == ImageRef.parse(
        IMAGE_A
    )


def test_isolated_profile_forces_container(make_spec: Any) -> None:
    spec = make_spec(compute="iso")
    assert needs_container(spec, catalog(), PROFILES) is True
    images = [info("seasonal_naive", "0.1.0", IMAGE_B)]
    got = pin_fit_image(spec, catalog(images), PROFILES, container_backend=True)
    assert got == ImageRef.parse(IMAGE_B)


def test_unknown_compute_profile_is_a_placement_error(make_spec: Any) -> None:
    with pytest.raises(PlacementError, match="compute profile"):
        needs_container(make_spec(compute="nope"), catalog(), PROFILES)


def test_newest_catalog_image_in_range(make_spec: Any) -> None:
    images = [
        info("other", "2.0.0", IMAGE_A),
        info("other", "1.5.0", IMAGE_B),
        info("other", "1.0.0", IMAGE_A.replace("a" * 64, "c" * 64)),
    ]
    spec = make_spec(plugin="other", plugin_version=">=1,<2")
    got = pin_fit_image(spec, catalog(images), PROFILES, container_backend=True)
    assert got == ImageRef.parse(IMAGE_B)


def test_no_image_available_raises_with_build_hint(make_spec: Any) -> None:
    with pytest.raises(PlacementError, match="peyto-model image build"):
        pin_fit_image(make_spec(plugin="other"), catalog(), PROFILES, container_backend=True)


def test_a_pin_must_be_an_active_image_of_the_plugin(make_spec: Any) -> None:
    with pytest.raises(PlacementError, match="not an active catalog image"):
        pin_fit_image(make_spec(image=IMAGE_A), catalog(), PROFILES, container_backend=True)
    wrong = [info("other", "1.0.0", IMAGE_A)]
    with pytest.raises(PlacementError, match="provides plugin 'other'"):
        pin_fit_image(make_spec(image=IMAGE_A), catalog(wrong), PROFILES, container_backend=True)


def test_inprocess_backend_refuses_container_spec(make_spec: Any) -> None:
    images = [info("other", "0.2.0", IMAGE_A)]
    spec = make_spec(plugin="other")
    assert pin_fit_image(spec, catalog(images), PROFILES, container_backend=True) is not None
    with pytest.raises(PlacementError, match="no container executor"):
        pin_fit_image(spec, catalog(images), PROFILES, container_backend=False)


def version(**tags: str) -> ModelVersion:
    return ModelVersion(
        name="m",
        number=1,
        run_id="r",
        tags={"plugin": "seasonal_naive", "plugin_version": "0.1.0", **tags},
        aliases=(),
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_version_with_model_image_runs_in_image() -> None:
    got = resolve_version(version(model_image=IMAGE_A), CLASSES)
    assert got == Placement("seasonal_naive", "0.1.0", ImageRef.parse(IMAGE_A))


def test_version_without_image_runs_inprocess() -> None:
    assert resolve_version(version(), CLASSES) == Placement("seasonal_naive", "0.1.0", None)


def test_old_version_missing_plugin_raises() -> None:
    with pytest.raises(PluginNotInstalled, match="needs image img:3"):
        resolve_version(version(plugin_version="9.9.9", image_tag="img:3"), CLASSES)


def test_gpu_profile_is_isolated(make_spec: Any) -> None:
    profiles = {"default": DEFAULT_PROFILE, "gpu1": ResourceProfile("gpu1", 2, 4096, gpu=1)}
    assert profiles["gpu1"].isolated is True
    assert needs_container(make_spec(compute="gpu1"), catalog(), profiles) is True
