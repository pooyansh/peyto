"""Tests for entry-point plugin discovery."""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from peyto.plugins import discovery
from peyto.plugins.discovery import PluginError, discover_plugins
from peyto.plugins.seasonal_naive import SeasonalNaive


class _FakeDist:
    """Minimal stand-in for ``importlib.metadata.Distribution`` used by entry points."""

    def __init__(self, name: str, version: str = "0.0.0") -> None:
        self.name = name
        self.version = version


class _FakeEP:
    """Minimal stand-in for ``importlib.metadata.EntryPoint``."""

    def __init__(self, name: str, obj: Any, dist: _FakeDist, value: str | None = None) -> None:
        self.name = name
        self.value = value or f"{dist.name}:{name}"
        self.dist = dist
        self._obj = obj

    def load(self) -> Any:
        return self._obj


def _patch(monkeypatch: pytest.MonkeyPatch, name: str, obj: Any) -> None:
    monkeypatch.setattr(
        discovery,
        "entry_points",
        lambda *, group: [_FakeEP(name, obj, _FakeDist(f"fake-{name}"))],
    )


def _patch_many(monkeypatch: pytest.MonkeyPatch, eps: list[_FakeEP]) -> None:
    monkeypatch.setattr(discovery, "entry_points", lambda *, group: list(eps))


def _fake_plugin(name: str) -> type[SeasonalNaive]:
    """A stand-in for SeasonalNaive whose ``name`` matches the entry-point name."""

    class _FakePlugin(SeasonalNaive):  # type: ignore[misc]
        pass

    _FakePlugin.name = name  # type: ignore[attr-defined]
    return _FakePlugin


def test_seasonal_naive_is_discovered() -> None:
    assert discover_plugins()["seasonal_naive"] is SeasonalNaive


def test_mismatched_name_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, "other_name", SeasonalNaive)
    with pytest.raises(PluginError, match="other_name"):
        discover_plugins()


def test_missing_method_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoPredict:
        name: ClassVar[str] = "no_predict"
        version: ClassVar[str] = "1"
        capabilities = SeasonalNaive.capabilities
        params_schema = SeasonalNaive.params_schema

    _patch(monkeypatch, "no_predict", NoPredict)
    with pytest.raises(PluginError, match="no_predict"):
        discover_plugins()


def test_non_class_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, "thing", object())
    with pytest.raises(PluginError, match="thing"):
        discover_plugins()


def test_duplicate_names_from_different_distributions_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two distributions registering the same plugin name must not silently overwrite."""
    eps = [
        _FakeEP("my_plugin", _fake_plugin("my_plugin"), _FakeDist("dist-a", "1.0")),
        _FakeEP("my_plugin", _fake_plugin("my_plugin"), _FakeDist("dist-b", "2.0")),
    ]
    _patch_many(monkeypatch, eps)
    with pytest.raises(PluginError, match=r"my_plugin.*dist-a.*dist-b"):
        discover_plugins()


def test_same_distribution_seen_twice_is_fine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A duplicate entry point from the same dist+value must be tolerated (editable installs)."""
    dist = _FakeDist("dist-a", "1.0")
    plugin = _fake_plugin("my_plugin")
    eps = [
        _FakeEP("my_plugin", plugin, dist, value="dist.a.mod:Cls"),
        _FakeEP("my_plugin", plugin, dist, value="dist.a.mod:Cls"),
    ]
    _patch_many(monkeypatch, eps)
    result = discover_plugins()
    assert "my_plugin" in result


def test_distinct_names_are_fine(monkeypatch: pytest.MonkeyPatch) -> None:
    eps = [
        _FakeEP("plugin_a", _fake_plugin("plugin_a"), _FakeDist("dist-a")),
        _FakeEP("plugin_b", _fake_plugin("plugin_b"), _FakeDist("dist-b")),
    ]
    _patch_many(monkeypatch, eps)
    result = discover_plugins()
    assert set(result) == {"plugin_a", "plugin_b"}
