"""Online reads of recent history: one keyed lookup per request instead of a scan.

The online store holds, per series, the last ``L`` target values as one array
(``target_recent``, built by ``features.rebuild_target_recent``) and the key of the newest
period in it (``window_end``). :class:`FeastOnlineSource` turns that back into the observation
table the batch path reads, so a model sees the same history online and offline.

Every value comes with its own period key (``ds_window``), so a period missing offline leaves
a gap online too instead of shifting the older values. Only the grid periods of the requested
window are kept, which is what the offline read returns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

import numpy as np
import pyarrow as pa

from peyto.features.errors import StaleHistory
from peyto.features.keys import RECENT_VIEW, parse_target_key
from peyto.features.port import OBSERVATION_SCHEMA, observation_table
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, previous_periods, to_utc

__all__ = ["FeastOnlineSource", "OnlineFeatureSource", "OnlineWindow", "StaleHistory"]

_ENTITY = "entity_id"
_WINDOW = "y_window"
_DS = "ds_window"
_END = "window_end"


@dataclass(frozen=True)
class OnlineWindow:
    """The raw ``target_recent`` row of one series.

    Attributes:
        series_id: Entity id.
        ds: Period starts (UTC), oldest first.
        y: Values aligned with ``ds`` (NaN kept).
        window_end: Start of the newest period in the window.
    """

    series_id: str
    ds: tuple[datetime, ...]
    y: tuple[float, ...]
    window_end: datetime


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
        self._features = [f"{view}:{_WINDOW}", f"{view}:{_DS}", f"{view}:{_END}"]

    def _fetch(self, ids: Sequence[str]) -> list[tuple[str, Any, Any, Any]]:
        got = self._store.get_online_features(
            features=self._features, entity_rows=[{_ENTITY: s} for s in ids]
        ).to_dict()
        return list(zip(got[_ENTITY], got[_WINDOW], got[_DS], got[_END], strict=True))

    def ping(self) -> None:
        """One keyed lookup for an id that does not exist; raises if the store is unreachable."""
        self._fetch(["__peyto_ping__"])

    def raw_windows(self, series: Sequence[str]) -> dict[str, OnlineWindow | None]:
        """The stored window of each series (None: unknown, or a row without ``ds_window``)."""
        ids = sorted(set(series))
        if not ids:
            return {}
        out: dict[str, OnlineWindow | None] = {}
        for sid, raw, keys, end in self._fetch(ids):
            if raw is None or keys is None or end is None:
                out[sid] = None
                continue
            ys = np.asarray(raw, dtype=float)
            if len(ys) != len(keys):
                raise ValueError(f"series {sid!r}: {len(ys)} values but {len(keys)} timestamps")
            out[sid] = OnlineWindow(
                sid,
                tuple(parse_target_key(k) for k in keys),
                tuple(ys.tolist()),
                parse_target_key(end),
            )
        return out

    def latest_history(
        self, spec: ForecastSpec, grid: TimeGrid, series: Sequence[str], origin: datetime
    ) -> pa.Table:
        """See OnlineFeatureSource.latest_history (one ``get_online_features`` call)."""
        origin = to_utc(origin)
        ids = sorted(set(series))
        if not ids:
            return OBSERVATION_SCHEMA.empty_table()
        wanted = set(_window_periods(grid, origin, spec.data.features.history_window))
        windows = self.raw_windows(ids)
        stale = [sid for sid in ids if (w := windows.get(sid)) is None or w.window_end != origin]
        if stale:
            raise StaleHistory(origin, stale)
        sids: list[str] = []
        stamps: list[datetime] = []
        values: list[float] = []
        for sid in ids:
            window = windows[sid]
            assert window is not None  # stale was empty
            for ds, y in zip(window.ds, window.y, strict=True):
                if ds in wanted:
                    sids.append(sid)
                    stamps.append(ds)
                    values.append(y)
        return observation_table(sids, stamps, values)


def _window_periods(grid: TimeGrid, end: datetime, n: int) -> list[datetime]:
    """Starts of the ``n`` grid periods ending with the one that starts at ``end``."""
    if n == 0:
        return []
    earlier = previous_periods(grid, end, n - 1) if n > 1 else ()
    if earlier is None:
        raise ValueError(f"grid has fewer than {n} periods up to {end.isoformat()}")
    return [*(p.start for p in earlier), end]
