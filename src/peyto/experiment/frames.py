"""Entity frames and point-in-time inputs for notebooks."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

import pandas as pd

from peyto.contracts import ForecastInputs
from peyto.experiment._spec import SpecLike, resolve_grid, resolve_spec
from peyto.features import FeatureSource
from peyto.features.factory import build_feature_source
from peyto.features.keys import target_key
from peyto.timegrid import TimeGrid, period_starting, target_periods, to_utc
from peyto.worker.inputs import build_inputs as worker_build_inputs
from peyto.worker.inputs import training_window

__all__ = ["build_inputs", "entity_frame", "natural_as_of"]

ENTITY_COLUMNS = ["entity_id", "origin", "step", "target_ts", "event_timestamp"]


def natural_as_of(spec_grid: TimeGrid, origin: datetime, data_lag: timedelta) -> datetime:
    """Run time of ``origin``'s period: its end plus the data lag.

    Raises:
        ValueError: If ``origin`` is not the start of a period of the grid.
    """
    origin = to_utc(origin)
    period = period_starting(spec_grid, origin)
    if period is None:
        raise ValueError(f"{origin.isoformat()} is not the start of a period of the grid")
    return period.end + data_lag


def entity_frame(
    spec: SpecLike,
    origins: Sequence[datetime],
    *,
    source: FeatureSource | None = None,
    as_of: datetime | None = None,
    grid: TimeGrid | None = None,
) -> pd.DataFrame:
    """The stacked entity rows (series x origin x target) a Feast read would join.

    Columns: ``entity_id`` (series id), ``origin``, ``step`` (steps ahead), ``target_ts``
    (ISO UTC key, as stored in the feature view) and ``event_timestamp`` (the knowledge time:
    ``as_of`` if given, else the origin's natural run time). Series are those the source knows
    at the latest knowledge time.

    Raises:
        ValueError: If an origin is not a period start of the grid.
    """
    resolved = resolve_spec(spec)
    the_grid = resolve_grid(resolved, grid)
    feeds = source if source is not None else build_feature_source()
    steps, gap = resolved.horizon.steps, resolved.horizon.gap
    knowledge = {
        to_utc(o): to_utc(as_of) if as_of else natural_as_of(the_grid, o, resolved.time.data_lag)
        for o in origins
    }
    if not knowledge:
        return pd.DataFrame(columns=ENTITY_COLUMNS)
    ids = feeds.series(resolved.data.target.feature_view, as_of=max(knowledge.values()))
    rows: list[tuple[str, datetime, int, str, datetime]] = []
    for origin, when in knowledge.items():
        targets = [
            (step, target_key(target.start))
            for step, target in enumerate(target_periods(the_grid, origin, steps, gap), gap + 1)
        ]
        rows.extend((sid, origin, step, key, when) for sid in ids for step, key in targets)
    return pd.DataFrame(rows, columns=ENTITY_COLUMNS)


def build_inputs(
    spec: SpecLike,
    origin: datetime,
    *,
    as_of: datetime | None = None,
    source: FeatureSource | None = None,
    grid: TimeGrid | None = None,
) -> ForecastInputs:
    """Inputs for one origin exactly as the worker builds them.

    Args:
        spec: Spec model, YAML path or YAML text.
        origin: Origin period start.
        as_of: Knowledge time; defaults to the origin's natural run time
            (period end + ``data_lag``), so a notebook sees what production would have seen.
        source: Feature source; defaults to :func:`peyto.features.build_feature_source`
            (environment; Feast when ``PEYTO_FEATURE_SOURCE=feast``).
        grid: Time grid; defaults to the spec's grid (see ``resolve_grid``).

    Raises:
        ValueError: If ``origin`` is not a period start of the grid.
        StaleHistory: If a series' history does not end at the origin.
    """
    resolved = resolve_spec(spec)
    the_grid = resolve_grid(resolved, grid)
    knowledge = to_utc(as_of) if as_of else natural_as_of(the_grid, origin, resolved.time.data_lag)
    feeds = source if source is not None else build_feature_source()
    return worker_build_inputs(
        resolved,
        the_grid,
        feeds,
        origin=origin,
        as_of=knowledge,
        window=training_window(resolved),
    )
