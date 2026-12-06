"""Tests for entry-point plugin discovery."""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from peyto.plugins import discovery
from peyto.plugins.discovery import PluginError, discover_plugins
from peyto.plugins.seasonal_naive import SeasonalNaive


def _patch(monkeypatch: pytest.MonkeyPatch, name: str, obj: Any) -> None:
    class _EP:
        def __init__(self) -> None:
            self.name = name
            self.value = f"fake:{name}"

        def load(self) -> Any:
            return obj

    monkeypatch.setattr(discovery, "entry_points", lambda *, group: [_EP()])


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
