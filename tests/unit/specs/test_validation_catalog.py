"""Validation of specs whose plugin lives in a model image, and of image and compute pins."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import pytest

from peyto.contracts import Capabilities
from peyto.executor.port import ImageRef
from peyto.plugins.catalog import PluginInfo
from peyto.specs.validation import ValidationReport

IMAGE = f"registry.example.com/peyto/models@sha256:{'a' * 64}"
SCHEMA = {
    "type": "object",
    "properties": {"depth": {"type": "integer", "minimum": 1}},
    "required": ["depth"],
    "additionalProperties": False,
}
CAPS = Capabilities(
    requires_fit=True,
    global_model=True,
    past_covariates=False,
    future_covariates=False,
    static_covariates=False,
    output="quantile",
    max_horizon=5,
)


def info(*, name: str = "needs_dep", version: str = "1.2.0", ref: str = IMAGE) -> PluginInfo:
    return PluginInfo(
        name=name,
        version=version,
        capabilities=CAPS,
        params_schema=SCHEMA,
        incremental=False,
        conformance="passed",
        image=ImageRef.parse(ref),
        contract="1.0",
    )


class FakeCatalog:
    def __init__(self, *infos: PluginInfo) -> None:
        self._infos = list(infos)

    def images(self, plugin: str | None = None) -> list[PluginInfo]:
        return [i for i in self._infos if plugin is None or i.name == plugin]

    def newest_image(self, name: str, version_spec: str = "") -> PluginInfo | None:
        from packaging.specifiers import SpecifierSet

        return next((i for i in self.images(name) if i.version in SpecifierSet(version_spec)), None)

    def image(self, ref: ImageRef | str) -> PluginInfo | None:
        return next((i for i in self._infos if str(i.image) == str(ref)), None)


@pytest.fixture
def image_spec(spec_dict: dict[str, Any]) -> dict[str, Any]:
    d = copy.deepcopy(spec_dict)
    d["model"] = {
        "plugin": "needs_dep",
        "plugin_version": ">=1,<2",
        "params": {"depth": 3},
        "quantiles": [0.5],
    }
    d["horizon"] = {"steps": 3, "gap": 0}
    return d


Check = Callable[..., ValidationReport]


def paths(report: ValidationReport) -> list[str]:
    return [i.path for i in report.issues]


def test_spec_for_image_only_plugin_validates(check: Check, image_spec: dict[str, Any]) -> None:
    assert check(image_spec, catalog=FakeCatalog(info())).ok


def test_image_only_plugin_is_unknown_without_the_catalog(
    check: Check, image_spec: dict[str, Any]
) -> None:
    assert paths(check(image_spec)) == ["model.plugin"]
    assert paths(check(image_spec, catalog=FakeCatalog())) == ["model.plugin"]


def test_image_only_params_checked_by_json_schema(check: Check, image_spec: dict[str, Any]) -> None:
    image_spec["model"]["params"] = {"depth": 0, "extra": 1}
    report = check(image_spec, catalog=FakeCatalog(info()))
    assert "model.params.depth" in paths(report)
    assert "model.params" in paths(report)  # the additional property


def test_image_only_capabilities_are_checked(check: Check, image_spec: dict[str, Any]) -> None:
    image_spec["horizon"] = {"steps": 9, "gap": 0}
    assert paths(check(image_spec, catalog=FakeCatalog(info()))) == ["horizon"]


def test_image_version_out_of_range_is_reported(check: Check, image_spec: dict[str, Any]) -> None:
    catalog = FakeCatalog(info(version="2.0.0"))
    assert paths(check(image_spec, catalog=catalog)) == ["model.plugin"]


def test_image_pin_must_be_active_catalog_row(check: Check, image_spec: dict[str, Any]) -> None:
    image_spec["model"]["image"] = IMAGE
    assert check(image_spec, catalog=FakeCatalog(info())).ok
    report = check(image_spec, catalog=FakeCatalog())
    assert paths(report) == ["model.image"]
    assert paths(check(image_spec)) == ["model.image"]


def test_image_pin_plugin_mismatch_rejected(check: Check, image_spec: dict[str, Any]) -> None:
    image_spec["model"]["image"] = IMAGE
    report = check(image_spec, catalog=FakeCatalog(info(name="other")))
    assert paths(report) == ["model.image"]
    assert "other" in report.issues[0].message


def test_image_pin_version_out_of_range_rejected(check: Check, image_spec: dict[str, Any]) -> None:
    image_spec["model"]["image"] = IMAGE
    report = check(image_spec, catalog=FakeCatalog(info(version="3.0.0")))
    assert paths(report) == ["model.plugin_version"]


def test_pin_on_an_installed_plugin_uses_the_image(check: Check, spec_dict: dict[str, Any]) -> None:
    spec_dict["model"]["image"] = IMAGE
    report = check(spec_dict, catalog=FakeCatalog(info(name="seasonal_naive", version="0.1.0")))
    assert "model.params" in paths(report)  # the image's schema requires depth, not season_length


def test_unknown_compute_profile_rejected(check: Check, spec_dict: dict[str, Any]) -> None:
    spec_dict["model"]["compute"] = "huge"
    assert paths(check(spec_dict, compute_profiles={"default"})) == ["model.compute"]
    assert check(spec_dict, compute_profiles={"default", "huge"}).ok
    assert check(spec_dict).ok  # no profiles given: not checked


def test_installed_plugin_is_preferred_over_an_image(
    check: Check, spec_dict: dict[str, Any]
) -> None:
    catalog = FakeCatalog(info(name="seasonal_naive", version="0.1.0"))
    assert check(spec_dict, catalog=catalog).ok  # params checked by the installed class
