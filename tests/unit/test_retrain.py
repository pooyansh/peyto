"""Tests for retrain strategy selection."""

from __future__ import annotations

from typing import Any

import pytest

from peyto.contracts import Capabilities
from peyto.retrain import StrategyChoice, choose_strategy, supports_incremental


class FullOnly:
    pass


class Incremental:
    retrain_strategies = ("full", "incremental")

    def fit_incremental(self, inputs: Any, *, budget: Any, seed: int | None) -> Incremental:
        return self


class DeclaredWithoutMethod:
    retrain_strategies = ("full", "incremental")


class MethodWithoutDeclaration:
    def fit_incremental(self, inputs: Any, *, budget: Any, seed: int | None) -> Any:
        return self


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        (FullOnly, False),
        (Incremental, True),
        (DeclaredWithoutMethod, False),
        (MethodWithoutDeclaration, False),
    ],
)
def test_supports_incremental(cls: type, expected: bool) -> None:
    assert supports_incremental(cls) is expected


def test_full_request_returns_full_without_parent() -> None:
    choice = choose_strategy("full", Incremental, parent_version=3)
    assert choice == StrategyChoice("full", None, None)


def test_incremental_with_support_and_parent_is_incremental() -> None:
    choice = choose_strategy("incremental", Incremental, parent_version=3)
    assert choice == StrategyChoice("incremental", 3, None)


def test_incremental_without_plugin_support_falls_back() -> None:
    choice = choose_strategy("incremental", FullOnly, parent_version=3)
    assert choice == StrategyChoice("full", None, "plugin does not support incremental")


def test_incremental_without_parent_falls_back() -> None:
    choice = choose_strategy("incremental", Incremental, parent_version=None)
    assert choice == StrategyChoice("full", None, "no champion to continue from")


def test_declared_but_missing_method_falls_back() -> None:
    choice = choose_strategy("incremental", DeclaredWithoutMethod, parent_version=3)
    assert choice.strategy == "full"
    assert choice.fallback_reason == "plugin does not support incremental"


_CAPS = Capabilities(
    requires_fit=True,
    global_model=True,
    past_covariates=False,
    future_covariates=False,
    static_covariates=False,
    output="point",
)


def test_supports_incremental_accepts_info() -> None:
    from peyto.plugins.catalog import PluginInfo

    def info(*, incremental: bool) -> PluginInfo:
        return PluginInfo(
            name="p",
            version="1",
            capabilities=_CAPS,
            params_schema={},
            incremental=incremental,
        )

    assert supports_incremental(info(incremental=True)) is True
    assert choose_strategy("incremental", info(incremental=False), 3).strategy == "full"
    assert choose_strategy("incremental", info(incremental=True), 3).strategy == "incremental"
