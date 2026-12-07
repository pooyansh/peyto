"""Discover model plugins registered under the ``peyto.models`` entry-point group."""

from __future__ import annotations

import inspect
from collections import defaultdict
from importlib.metadata import entry_points
from typing import Any

from pydantic import BaseModel

from peyto.contracts import Capabilities, Forecaster

__all__ = ["PluginError", "discover_plugins"]

_GROUP = "peyto.models"
_METHODS = ("fit", "predict", "save", "load")


class PluginError(Exception):
    """A registered plugin does not satisfy the Forecaster contract."""


def _problem(name: str, obj: Any) -> str | None:
    if not inspect.isclass(obj):
        return "is not a class"
    if getattr(obj, "name", None) != name:
        return f"has name {getattr(obj, 'name', None)!r}, expected {name!r}"
    if not isinstance(getattr(obj, "version", None), str):
        return "has no str 'version'"
    if not isinstance(getattr(obj, "capabilities", None), Capabilities):
        return "'capabilities' is not a Capabilities"
    schema = getattr(obj, "params_schema", None)
    if not (inspect.isclass(schema) and issubclass(schema, BaseModel)):
        return "'params_schema' is not a pydantic BaseModel subclass"
    missing = [m for m in _METHODS if not callable(getattr(obj, m, None))]
    if missing:
        return f"is missing methods {missing}"
    return None


def _dist_label(ep: Any) -> str:
    """Human-readable label for an entry point's distribution (name + version)."""
    dist = getattr(ep, "dist", None)
    if dist is None:
        return "unknown distribution"
    name = getattr(dist, "name", None) or "unknown"
    version = getattr(dist, "version", None)
    return f"{name} {version}" if version else name


def _is_same_distribution(ep1: Any, ep2: Any) -> bool:
    """True if both entry points resolve to the same distribution and value."""
    dist1 = getattr(ep1, "dist", None)
    dist2 = getattr(ep2, "dist", None)
    if dist1 is None or dist2 is None:
        return False
    name1 = getattr(dist1, "name", None)
    name2 = getattr(dist2, "name", None)
    value1 = getattr(ep1, "value", None)
    value2 = getattr(ep2, "value", None)
    return name1 == name2 and value1 == value2


def discover_plugins() -> dict[str, type[Forecaster]]:
    """Load and validate every ``peyto.models`` entry point.

    Returns:
        Mapping from plugin name to plugin class.

    Raises:
        PluginError: If an entry point fails to load, violates the contract, or if
            two different distributions register a plugin under the same name.
    """
    by_name: dict[str, list[Any]] = defaultdict(list)
    for ep in entry_points(group=_GROUP):
        by_name[ep.name].append(ep)

    # Check for duplicate names from different distributions.
    for name, eps in by_name.items():
        if len(eps) <= 1:
            continue
        # All entry points for this name must come from the same distribution and value
        # (e.g., duplicate metadata from editable installs). Otherwise, raise.
        first = eps[0]
        if not all(_is_same_distribution(first, ep) for ep in eps[1:]):
            labels = [_dist_label(ep) for ep in eps]
            raise PluginError(
                f"plugin {name!r} is registered by multiple distributions: {', '.join(labels)}"
            )

    found: dict[str, type[Forecaster]] = {}
    for ep in entry_points(group=_GROUP):
        try:
            obj = ep.load()
        except Exception as exc:
            raise PluginError(f"entry point {ep.name!r} failed to load: {exc}") from exc
        problem = _problem(ep.name, obj)
        if problem is not None:
            raise PluginError(f"entry point {ep.name!r}: plugin {problem}")
        found[ep.name] = obj
    return found
