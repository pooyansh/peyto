"""Online reads of recent history: one keyed lookup per request instead of a scan.

The online store holds, per series, the last ``L`` target values as one array
(``target_recent``, built by ``features.rebuild_target_recent``) and the key of the newest
period in it (``window_end``). :class:`FeastOnlineSource` turns that back into the observation
table the batch path reads, so a model sees the same history online and offline.

The array has no timestamps: its values are taken to be consecutive grid periods ending at
``window_end``. That holds when the offline table has every period of the window; a missing
period would shift the older values by one.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol

import numpy as np
import pyarrow as pa

from peyto.features.errors import StaleHistory
from peyto.features.keys import RECENT_VIEW, parse_target_key
from peyto.features.port import OBSERVATION_SCHEMA, observation_table
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, previous_periods, to_utc

__all__ = ["FeastOnlineSource", "OnlineFeatureSource", "StaleHistory"]

_ENTITY = "entity_id"
_WINDOW = "y_window"
_END = "window_end"


class OnlineFeatureSource(Protocol):
    """Low-latency read of the latest history window of many series."""

    def latest_history(
        self, spec: ForecastSpec, grid: TimeGrid, series: Sequence[str], origin: datetime
    ) -> pa.Table:
        """The last ``spec.data.features.history_window`` periods of ``series``, ending at origin.

        Returns:
            Table with schema ``OBSERVATION_SCHEMA`` sorted by (series_id, ds). A missing
            value (None) is left out; NaN is kept.

        Raises:
            StaleHistory: If a requested series is unknown online or its window does not end
                at ``origin``.
        """
        ...


class FeastOnlineSource:
    """``OnlineFeatureSource`` over ``target_recent`` in a ``feast.FeatureStore``.

    Args:
        store: Feast store with the ``target_recent`` view applied and materialized.
        view: Name of the online history view.
    """

    def __init__(self, store: Any, *, view: str = RECENT_VIEW) -> None:
        self._store = store
        self._features = [f"{view}:{_WINDOW}", f"{view}:{_END}"]

    def latest_history(
        self, spec: ForecastSpec, grid: TimeGrid, series: Sequence[str], origin: datetime
    ) -> pa.Table:
        """See OnlineFeatureSource.latest_history (one ``get_online_features`` call)."""
        origin = to_utc(origin)
        ids = sorted(set(series))
        if not ids:
            return OBSERVATION_SCHEMA.empty_table()
        got = self._store.get_online_features(
            features=self._features, entity_rows=[{_ENTITY: s} for s in ids]
        ).to_dict()
        window = spec.data.features.history_window
        stale: list[str] = []
        sids: list[str] = []
        stamps: list[datetime] = []
        values: list[float] = []
        for sid, raw, end in zip(got[_ENTITY], got[_WINDOW], got[_END], strict=True):
            if raw is None or end is None or parse_target_key(end) != origin:
                stale.append(sid)
                continue
            ys = np.asarray(raw, dtype=float)[-window:]
            periods = _window_periods(grid, origin, len(ys))
            sids += [sid] * len(ys)
            stamps += periods
            values += ys.tolist()
        if stale:
            raise StaleHistory(origin, stale)
        return observation_table(sids, stamps, values)


def _window_periods(grid: TimeGrid, end: datetime, n: int) -> list[datetime]:
    """Starts of the ``n`` grid periods ending with the one that starts at ``end``."""
    if n == 0:
        return []
    earlier = previous_periods(grid, end, n - 1) if n > 1 else ()
    if earlier is None:
        raise ValueError(f"grid has fewer than {n} periods up to {end.isoformat()}")
    return [*(p.start for p in earlier), end]
