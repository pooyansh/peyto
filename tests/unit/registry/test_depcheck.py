"""Dependency drift check at model load."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import logging
import logging.handlers
from collections.abc import Iterator
from pathlib import Path

import pytest
from contract import make_manifest, save_model

from peyto.plugins.seasonal_naive import SeasonalNaive
from peyto.registry import FilesystemRegistry, depcheck
from peyto.registry.depcheck import (
    DependencyCheckFailed,
    DependencyMismatch,
    Drift,
    check_dependencies,
    dependency_drift,
    deps_policy_from_env,
    load_checked,
    plugin_distributions,
)
from peyto.registry.port import RegistryError


class _LocalPlugin:
    """Defined in a test module, which belongs to no distribution."""


class _FakeRegistry:
    def __init__(self, recorded: tuple[str, ...]) -> None:
        self.recorded = recorded

    def requirements(self, name: str, version: int) -> tuple[str, ...]:
        return self.recorded


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    depcheck._reset_for_tests()
    yield
    depcheck._reset_for_tests()


def _installed(dist: str) -> str:
    return importlib.metadata.version(dist)


def test_plugin_distributions_are_the_requirements_without_the_plugin_itself() -> None:
    dists = plugin_distributions(SeasonalNaive)
    assert {"numpy", "pyarrow"} <= dists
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


def test_plugin_distributions_exclude_the_plugins_own_distribution() -> None:
    assert "peyto" not in plugin_distributions(SeasonalNaive)


def test_check_ignores_a_newer_peyto_and_changed_extras_for_a_builtin_plugin() -> None:
    registry = _FakeRegistry(("peyto==99.0", "fastapi==0.0.1"))
    assert check_dependencies(registry, "m", 1, SeasonalNaive, "refuse") == ()


def test_plugin_distributions_are_cached_per_class() -> None:
    assert plugin_distributions(SeasonalNaive) is plugin_distributions(SeasonalNaive)


class _CountingRegistry(_FakeRegistry):
    def __init__(self, recorded: tuple[str, ...]) -> None:
        super().__init__(recorded)
        self.calls = 0

    def requirements(self, name: str, version: int) -> tuple[str, ...]:
        self.calls += 1
        return self.recorded


def test_check_reads_requirements_once_per_version() -> None:
    registry = _CountingRegistry(("numpy==0.0.1",))
    for _ in range(3):
        check_dependencies(registry, "m", 1, SeasonalNaive, "warn")
    with pytest.raises(DependencyMismatch):
        check_dependencies(registry, "m", 1, SeasonalNaive, "refuse")
    assert registry.calls == 1


class _BrokenRegistry:
    def requirements(self, name: str, version: int) -> tuple[str, ...]:
        raise OSError("registry unreachable")


def test_check_failure_under_warn_logs_one_line_and_continues(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        assert check_dependencies(_BrokenRegistry(), "m", 1, SeasonalNaive, "warn") == ()
        assert check_dependencies(_BrokenRegistry(), "m", 1, SeasonalNaive, "warn") == ()
    assert len(caplog.records) == 1
    assert caplog.records[0].exc_info is None


def test_check_failure_under_refuse_raises_a_registry_error() -> None:
    with pytest.raises(DependencyCheckFailed) as exc:
        check_dependencies(_BrokenRegistry(), "m", 1, SeasonalNaive, "refuse")
    assert isinstance(exc.value, RegistryError)


def test_plugin_distributions_failure_is_handled_like_a_registry_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(_: type) -> frozenset[str]:
        raise RuntimeError("metadata broken")

    monkeypatch.setattr(depcheck, "plugin_distributions", boom)
    registry = _FakeRegistry(("numpy==0.0.1",))
    assert check_dependencies(registry, "m", 1, SeasonalNaive, "warn") == ()
    with pytest.raises(DependencyCheckFailed):
        check_dependencies(registry, "m", 2, SeasonalNaive, "refuse")


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("foo===1.0", Drift("foo", "1.0", None)),
        ('foo==1.0; python_version >= "3"', Drift("foo", "1.0", None)),
        ("foo[bar]==1.0", Drift("foo", "1.0", None)),
        ("Foo_Bar==1.0", Drift("foo-bar", "1.0", None)),
        ("foo>=1.0", None),
        ("foo", None),
        ("foo==1.*", None),
        ("not a requirement!!", None),
    ],
)
def test_dependency_drift_parses_recorded_lines(line: str, expected: Drift | None) -> None:
    dists = frozenset({"foo", "foo-bar"})
    assert dependency_drift((line,), dists) == ((expected,) if expected else ())


class _Fake:
    __module__ = "fakeplug.mod"


def _fake_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    requires = {
        "fakeplug-dist": ["lib[extra1]>=1"],
        "lib": [
            'dep-x; extra == "extra1"',
            'dep-y; extra == "other"',
            "base-z",
            'win-only; sys_platform == "nowhere"',
        ],
        "dep-x": [],
        "base-z": [],
    }
    monkeypatch.setattr(
        importlib.metadata, "packages_distributions", lambda: {"fakeplug": ["fakeplug-dist"]}
    )
    monkeypatch.setattr(importlib.metadata, "requires", lambda name: requires[name])
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "1.0" if name in requires or name == "dep-y" else _raise(name),
    )


def _raise(name: str) -> str:
    raise importlib.metadata.PackageNotFoundError(name)


def test_plugin_distributions_follow_the_extras_a_requirement_asks_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_metadata(monkeypatch)
    assert plugin_distributions(_Fake) == frozenset({"lib", "dep-x", "base-z"})


def test_plugin_distributions_log_at_debug_when_no_distribution_provides_the_module(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG, logger=depcheck.__name__):
        assert plugin_distributions(_LocalPlugin) == frozenset()
    assert any(r.levelno == logging.DEBUG for r in caplog.records)


def test_warn_once_is_keyed_on_the_drift() -> None:
    log = logging.getLogger("test_warn_once")
    handler = logging.handlers.MemoryHandler(10)
    log.addHandler(handler)
    try:
        for drift in (Drift("a", "1", "2"), Drift("a", "1", "2"), Drift("a", "1", "3")):
            depcheck._warn_once("m", 1, (drift,), log)
        assert len(handler.buffer) == 2
    finally:
        log.removeHandler(handler)


class _NoLoadRegistry(FilesystemRegistry):
    def load(self, *args: object, **kwargs: object) -> object:  # type: ignore[override]
        raise AssertionError("must not load a refused version")


def _drifted(tmp_path: Path) -> _NoLoadRegistry:
    registry = _NoLoadRegistry(tmp_path / "reg")
    _, artifact = save_model(tmp_path / "m")
    manifest = dataclasses.replace(make_manifest(), requirements=("numpy==0.0.1",))
    registry.register("demo", str(tmp_path / "m"), artifact, manifest, {})
    return registry


def test_load_checked_refuses_before_loading(tmp_path: Path) -> None:
    registry = _drifted(tmp_path)
    for _ in range(2):
        with pytest.raises(DependencyMismatch):
            load_checked(registry, "demo", 1, "refuse", plugins={"seasonal_naive": SeasonalNaive})


def test_load_checked_loads_under_warn(tmp_path: Path) -> None:
    registry = FilesystemRegistry(tmp_path / "reg")
    _, artifact = save_model(tmp_path / "m")
    manifest = dataclasses.replace(make_manifest(), requirements=("numpy==0.0.1",))
    registry.register("demo", str(tmp_path / "m"), artifact, manifest, {})
    loaded = load_checked(registry, "demo", 1, "warn")
    assert loaded.version == 1
