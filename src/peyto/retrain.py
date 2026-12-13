"""Retrain strategy selection: incremental when possible, otherwise full."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self

from peyto.timegrid import format_duration

if TYPE_CHECKING:
    from peyto.plugins.catalog import PluginInfo

__all__ = [
    "IncrementalFit",
    "Strategy",
    "StrategyChoice",
    "choose_strategy",
    "supports_incremental",
    "window_text",
    "winner",
]

Strategy = Literal["full", "incremental"]


class IncrementalFit(Protocol):
    """Plugin method that continues training from an existing fitted model."""

    def fit_incremental(
        self, inputs: Any, *, budget: Mapping[str, float], seed: int | None
    ) -> Self: ...


@dataclass(frozen=True)
class StrategyChoice:
    """Outcome of strategy selection.

    Attributes:
        strategy: The strategy to run.
        parent_version: Version to continue from (incremental only).
        fallback_reason: Why incremental was downgraded to full, if it was.
    """

    strategy: Strategy
    parent_version: int | None
    fallback_reason: str | None


def supports_incremental(plugin_cls: type | PluginInfo) -> bool:
    """Whether the plugin declares ``incremental`` and implements ``fit_incremental``.

    A :class:`PluginInfo` carries the answer already (an image's strategies come from its
    ``describe``).
    """
    if not isinstance(plugin_cls, type):
        return plugin_cls.incremental
    declared = getattr(plugin_cls, "retrain_strategies", ("full",))
    return "incremental" in declared and callable(getattr(plugin_cls, "fit_incremental", None))


def choose_strategy(
    requested: Strategy, plugin_cls: type | PluginInfo, parent_version: int | None
) -> StrategyChoice:
    """Pick the retrain strategy, falling back to full when incremental is impossible.

    Args:
        requested: Strategy asked for by the retrain rule or job.
        plugin_cls: The model plugin class, or the info of an image-provided plugin.
        parent_version: Current champion version, if any.

    Returns:
        The strategy to run, its parent version and any fallback reason.
    """
    if requested == "full":
        return StrategyChoice("full", None, None)
    if not supports_incremental(plugin_cls):
        return StrategyChoice("full", None, "plugin does not support incremental")
    if parent_version is None:
        return StrategyChoice("full", None, "no champion to continue from")
    return StrategyChoice("incremental", parent_version, None)


def window_text(window: Any) -> str | None:
    """A retrain rule's window as ``'all'``, a duration such as ``'30d'``, or None when unset."""
    if window is None or isinstance(window, str):
        return window
    return format_duration(window)


def winner[T](contenders: Sequence[T], strategy: Callable[[T], str | None]) -> T:
    """RET-5: a ``full`` contender wins over an ``incremental`` one; ties go to the first."""
    return next((c for c in contenders if strategy(c) == "full"), contenders[0])
