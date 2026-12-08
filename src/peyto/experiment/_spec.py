"""Spec and grid resolution shared by the experiment functions."""

from __future__ import annotations

from pathlib import Path

from peyto.specs.model import ForecastSpec
from peyto.specs.store import load_spec_yaml
from peyto.timegrid import TimeGrid, build_grid

__all__ = ["SpecLike", "resolve_grid", "resolve_spec"]

SpecLike = ForecastSpec | Path | str


def resolve_spec(spec: SpecLike) -> ForecastSpec:
    """A :class:`ForecastSpec` from a model, a YAML file path or YAML text.

    A string naming an existing file is read as a path; any other string is parsed as YAML.

    Raises:
        ValueError: If the YAML is not a valid spec.
        OSError: If a ``Path`` cannot be read.
    """
    if isinstance(spec, ForecastSpec):
        return spec
    if isinstance(spec, Path):
        return load_spec_yaml(spec.read_text(encoding="utf-8"))
    try:
        is_file = Path(spec).is_file()
    except OSError:  # YAML text too long or odd to be a file name
        is_file = False
    return load_spec_yaml(Path(spec).read_text(encoding="utf-8") if is_file else spec)


def resolve_grid(spec: ForecastSpec, grid: TimeGrid | None) -> TimeGrid:
    """``grid`` if given, else the spec's grid built without a calendar source.

    Named-calendar grids need their days: build the grid yourself (``build_grid`` with a
    ``CalendarSource``) and pass it as ``grid``.

    Raises:
        GridError: If the grid cannot be built (e.g. a named calendar with no source).
    """
    return grid if grid is not None else build_grid(spec.time.grid, spec.time.timezone, None)
