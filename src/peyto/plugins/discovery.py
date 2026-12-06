"""Discover model plugins registered under the ``peyto.models`` entry-point group."""

from __future__ import annotations

import inspect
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


def discover_plugins() -> dict[str, type[Forecaster]]:
    """Load and validate every ``peyto.models`` entry point.

    Returns:
        Mapping from plugin name to plugin class.

    Raises:
        PluginError: If an entry point fails to load or violates the contract.
    """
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
