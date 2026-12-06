"""Grid plugin lookup through the ``peyto.grids`` entry-point group."""

from __future__ import annotations

from collections.abc import Mapping
from importlib.metadata import entry_points
from typing import Any

from peyto.timegrid.calendar import CalendarSource
from peyto.timegrid.period import GridError, TimeGrid

__all__ = ["build_grid"]

GROUP = "peyto.grids"


def build_grid(
    cfg: Mapping[str, Any], tz: str, calendars: CalendarSource | None = None
) -> TimeGrid:
    """Build a grid from config using the plugin named by ``cfg["kind"]``.

    Raises:
        GridError: If ``kind`` is missing, not a string or unknown (message lists installed
            kinds), or the plugin does not return a TimeGrid.
    """
    eps = {ep.name: ep for ep in entry_points(group=GROUP)}
    kind = cfg.get("kind")
    # Guard against unhashable kinds (e.g. lists) before the dict lookup.
    if not isinstance(kind, str) or kind not in eps:
        raise GridError(f"unknown grid kind {kind!r}; installed kinds: {sorted(eps)}")
    grid = eps[kind].load()(cfg, tz, calendars)
    if not isinstance(grid, TimeGrid):
        raise GridError(f"grid plugin {kind!r} returned {type(grid).__name__}, not a TimeGrid")
    return grid
