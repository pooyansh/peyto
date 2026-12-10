"""Dependency drift check at model load."""

from __future__ import annotations

import importlib.metadata
import logging
from collections.abc import Iterator

import pytest

from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry import depcheck
from peyto.registry.depcheck import (
    DependencyMismatch,
    Drift,
    check_dependencies,
    dependency_drift,
    deps_policy_from_env,
    plugin_distributions,
)


class _LocalPlugin:
    """Defined in a test module, which belongs to no distribution."""


class _FakeRegistry:
    def __init__(self, recorded: tuple[str, ...]) -> None:
        self.recorded = recorded

    def requirements(self, name: str, version: int) -> tuple[str, ...]:
        return self.recorded


@pytest.fixture(autouse=True)
def _clear_warned() -> Iterator[None]:
    depcheck._WARNED.clear()
    yield
    depcheck._WARNED.clear()


def _installed(dist: str) -> str:
    return importlib.metadata.version(dist)


def test_plugin_distributions_include_the_plugin_and_its_requirements() -> None:
    dists = plugin_distributions(SeasonalNaive)
    assert {"peyto", "numpy", "pyarrow"} <= dists
    assert "pytest" not in dists


def test_plugin_distributions_empty_for_a_class_outside_any_distribution() -> None:
    assert plugin_distributions(_LocalPlugin) == frozenset()


def test_dependency_drift_equal_versions_is_empty() -> None:
    recorded = (f"numpy=={_installed('numpy')}",)
    assert dependency_drift(recorded, frozenset({"numpy"})) == ()


def test_dependency_drift_reports_a_different_version() -> None:
    drift = dependency_drift(("numpy==0.0.1",), frozenset({"numpy"}))
    assert drift == (Drift("numpy", "0.0.1", _installed("numpy")),)


def test_dependency_drift_matches_names_after_normalising() -> None:
    drift = dependency_drift(("NumPy==0.0.1", "Typing_Extensions==0.0.1"), frozenset({"numpy"}))
    assert [d.name for d in drift] == ["numpy"]


def test_dependency_drift_ignores_dists_not_recorded() -> None:
    assert dependency_drift(("other==1.0",), frozenset({"numpy"})) == ()


def test_dependency_drift_ignores_recorded_dists_outside_the_plugin_tree() -> None:
    assert dependency_drift(("marimo==0.1",), frozenset({"numpy"})) == ()


def test_dependency_drift_recorded_but_no_longer_installed() -> None:
    drift = dependency_drift(("ghost-pkg==1.0",), frozenset({"ghost-pkg"}))
    assert drift == (Drift("ghost-pkg", "1.0", None),)


def test_deps_policy_defaults_to_warn() -> None:
    assert deps_policy_from_env({}) == "warn"


@pytest.mark.parametrize("value", ["warn", "refuse", "off"])
def test_deps_policy_accepts_each_value(value: str) -> None:
    assert deps_policy_from_env({"PEYTO_DEPS_CHECK": value}) == value


def test_deps_policy_rejects_other_values() -> None:
    with pytest.raises(ValueError, match="PEYTO_DEPS_CHECK"):
        deps_policy_from_env({"PEYTO_DEPS_CHECK": "strict"})


def test_check_off_skips_the_registry() -> None:
    class Boom:
        def requirements(self, name: str, version: int) -> tuple[str, ...]:
            raise AssertionError("must not be read")

    assert check_dependencies(Boom(), "m", 1, SeasonalNaive, "off") == ()


def test_check_skips_old_versions_without_requirements() -> None:
    assert check_dependencies(_FakeRegistry(()), "m", 1, SeasonalNaive, "refuse") == ()


def test_check_skips_plugins_outside_any_distribution() -> None:
    registry = _FakeRegistry(("numpy==0.0.1",))
    assert check_dependencies(registry, "m", 1, _LocalPlugin, "refuse") == ()


def test_check_warn_logs_once_per_version(caplog: pytest.LogCaptureFixture) -> None:
    registry = _FakeRegistry(("numpy==0.0.1",))
    with caplog.at_level(logging.WARNING):
        first = check_dependencies(registry, "m", 1, SeasonalNaive, "warn")
        second = check_dependencies(registry, "m", 1, SeasonalNaive, "warn")
    assert first == second == (Drift("numpy", "0.0.1", _installed("numpy")),)
    assert len([r for r in caplog.records if "numpy" in r.getMessage()]) == 1


def test_check_refuse_raises_naming_package_and_versions() -> None:
    registry = _FakeRegistry(("numpy==0.0.1",))
    with pytest.raises(DependencyMismatch) as exc:
        check_dependencies(registry, "m", 3, SeasonalNaive, "refuse")
    message = str(exc.value)
    assert "m" in message and "3" in message
    assert f"numpy 0.0.1→{_installed('numpy')}" in message


def test_check_with_matching_versions_returns_nothing() -> None:
    registry = _FakeRegistry((f"numpy=={_installed('numpy')}",))
    assert check_dependencies(registry, "m", 1, SeasonalNaive, "refuse") == ()
