"""Tests for conformance fixture hook (T5 / I-2)."""

from __future__ import annotations

from typing import ClassVar, Self

from peyto.conformance import run_conformance
from peyto.plugins.seasonal_naive import SeasonalNaive


class _PluginRequiringConfig(SeasonalNaive):
    """Plugin that requires config at init - fails without hook."""

    name: ClassVar[str] = "plugin_requiring_config"

    def __init__(self, required_config: str) -> None:
        super().__init__()
        self.config = required_config


class _PluginWithHook(SeasonalNaive):
    """Plugin that provides conformance_instance hook - passes with hook."""

    name: ClassVar[str] = "plugin_with_hook"
    hook_call_count: ClassVar[int] = 0

    def __init__(self, required_config: str) -> None:
        super().__init__()
        self.config = required_config

    @classmethod
    def conformance_instance(cls) -> Self:
        cls.hook_call_count += 1
        return cls(required_config="default_config")


def test_plugin_without_hook_fails_when_init_requires_args() -> None:
    """Plugin requiring config at init fails the gate without hook."""
    report = run_conformance(_PluginRequiringConfig)
    # Should fail on all checks that try to instantiate
    assert not report.ok
    assert len(report.failed) > 0


def test_plugin_with_hook_passes_even_when_init_requires_args() -> None:
    """Plugin providing conformance_instance hook passes the gate."""
    # Reset counter
    _PluginWithHook.hook_call_count = 0
    report = run_conformance(_PluginWithHook)
    # Should pass all checks
    assert report.ok
    assert len(report.failed) == 0
    # Hook should have been called at least once
    assert _PluginWithHook.hook_call_count > 0


def test_hook_is_called_for_every_instance() -> None:
    """Verify the hook is used for every instance creation."""
    # Reset counter
    _PluginWithHook.hook_call_count = 0
    run_conformance(_PluginWithHook)

    # The hook should be called multiple times (once per check that instantiates)
    # At minimum: baseline (4 variants) + deterministic checks + roundtrip checks
    assert _PluginWithHook.hook_call_count >= 4


def test_seasonal_naive_unchanged_without_hook() -> None:
    """SeasonalNaive still works without the hook (backward compatibility)."""
    report = run_conformance(SeasonalNaive)
    assert report.ok
    assert len(report.failed) == 0


def test_hook_receives_correct_class() -> None:
    """Verify the hook receives the correct class context."""

    class _TrackingPlugin(SeasonalNaive):
        name: ClassVar[str] = "tracking_plugin"
        received_cls: ClassVar[type | None] = None

        @classmethod
        def conformance_instance(cls) -> Self:
            cls.received_cls = cls
            return cls()

    _TrackingPlugin.received_cls = None
    run_conformance(_TrackingPlugin)
    assert _TrackingPlugin.received_cls is _TrackingPlugin
