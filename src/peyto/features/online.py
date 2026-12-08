"""Online reads of recent history: one keyed lookup per request instead of a scan.

The online store holds, per series, the last ``L`` target values as one array
(``target_recent``, built by ``features.rebuild_target_recent``) and the key of the newest
period in it (``window_end``). :class:`FeastOnlineSource` reads those rows and
:func:`history_from_windows` turns them back into the observation table the batch path reads,
so a model sees the same history online and offline.

Every value comes with its own period key (``ds_window``), so a period missing offline leaves
a gap online too instead of shifting the older values. Only the grid periods of the requested
window are kept, which is what the offline read returns. A window may hold periods newer than
the requested origin (it was rebuilt after the origin passed); they are never part of the
history of that origin.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from typing import Any, Protocol

import numpy as np
import psycopg
import pyarrow as pa
import pyarrow.compute as pc

from peyto.contracts import TS_UTC
from peyto.features.errors import OnlineDataError, OnlineStoreUnavailable, StaleHistory
from peyto.features.keys import RECENT_VIEW, parse_target_key
from peyto.features.port import OBSERVATION_SCHEMA
from peyto.specs.model import ForecastSpec
from peyto.timegrid import TimeGrid, previous_periods, to_utc

__all__ = [
    "FeastOnlineSource",
    "OnlineFeatureSource",
    "OnlineWindow",
    "history_from_windows",
    "newest_at",
]

_ENTITY = "entity_id"
_WINDOW = "y_window"
_DS = "ds_window"
_END = "window_end"
_PING_ID = "__peyto_ping__"


@dataclass(frozen=True)
class OnlineWindow:
    """The raw ``target_recent`` row of one series.

    Attributes:
        series_id: Entity id.
        ds: Period starts (``timestamp[us, UTC]``), oldest first.
        y: Values aligned with ``ds`` (``float64``, NaN kept).
        window_end: Start of the newest period in the window.
    """

    series_id: str
    ds: pa.Array[Any]
    y: pa.Array[Any]
    window_end: datetime


class OnlineFeatureSource(Protocol):
    """Low-latency read of the latest history window of many series."""

    def raw_windows(self, series: Sequence[str]) -> dict[str, OnlineWindow | None]:
        """The stored windows of ``series`` (None: unknown online).

        Raises:
            OnlineStoreUnavailable: If the store does not answer.
            OnlineDataError: If a stored row does not fit its shape.
        """
        ...

    def latest_history(
        self, spec: ForecastSpec, grid: TimeGrid, series: Sequence[str], origin: datetime
    ) -> pa.Table:
        """The last ``spec.data.features.history_window`` periods of ``series``, ending at origin.

        Returns:
            Table with schema ``OBSERVATION_SCHEMA`` sorted by (series_id, ds). A missing
            value (None) is left out; NaN is kept.

        Raises:
            StaleHistory: If a requested series is unknown online or its newest period at or
                before ``origin`` is not ``origin``.
        """
        ...

    def ping(self) -> None:
        """Raise if the store does not answer."""
        ...


@cache
def _store_errors() -> tuple[type[BaseException], ...]:
    """Exceptions that mean the online store (not the request) is the problem."""
    from feast.errors import FeastError
    from sqlalchemy.exc import SQLAlchemyError

    return (FeastError, SQLAlchemyError, psycopg.Error, OSError, TimeoutError)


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
        try:
            got = self._store.get_online_features(
                features=self._features, entity_rows=[{_ENTITY: s} for s in ids]
            ).to_dict()
        except _store_errors() as exc:
            raise OnlineStoreUnavailable(f"online store unavailable: {exc}") from exc
        return list(zip(got[_ENTITY], got[_WINDOW], got[_DS], got[_END], strict=True))

    def ping(self) -> None:
        """One keyed lookup for an id that does not exist; raises if the store is unreachable."""
        self._fetch([_PING_ID])

    def raw_windows(self, series: Sequence[str]) -> dict[str, OnlineWindow | None]:
        """The stored window of each series (None: unknown, or a row without ``ds_window``)."""
        ids = sorted(set(series))
        if not ids:
            return {}
        out: dict[str, OnlineWindow | None] = {}
        for sid, raw, keys, end in self._fetch(ids):
            out[sid] = (
                None if raw is None or keys is None or end is None else _window(sid, raw, keys, end)
            )
        return out

    def latest_history(
        self, spec: ForecastSpec, grid: TimeGrid, series: Sequence[str], origin: datetime
    ) -> pa.Table:
        """See OnlineFeatureSource.latest_history (one ``get_online_features`` call)."""
        return history_from_windows(self.raw_windows(series), spec, grid, origin)


def _window(sid: str, raw: Any, keys: Any, end: Any) -> OnlineWindow:
    ys = np.asarray(raw, dtype=float)
    if len(ys) != len(keys):
        raise OnlineDataError(f"series {sid!r}: {len(ys)} values but {len(keys)} timestamps")
    try:
        ds = pa.array(list(keys), pa.string()).cast(TS_UTC)
        window_end = parse_target_key(end)
    except (ValueError, pa.ArrowInvalid) as exc:
        raise OnlineDataError(f"series {sid!r}: bad period key: {exc}") from exc
    return OnlineWindow(sid, ds, pa.array(ys, pa.float64()), window_end)


def newest_at(window: OnlineWindow, origin: datetime) -> datetime | None:
    """The newest period of ``window`` that starts at or before ``origin`` (None if none)."""
    kept = window.ds.filter(pc.less_equal(window.ds, pa.scalar(to_utc(origin), TS_UTC)))
    newest: datetime | None = pc.max(kept).as_py() if len(kept) else None
    return newest


def history_from_windows(
    windows: Mapping[str, OnlineWindow | None], spec: ForecastSpec, grid: TimeGrid, origin: datetime
) -> pa.Table:
    """The history table at ``origin`` from already read windows (no I/O).

    Keeps, per series, the grid periods of the ``history_window`` ending at ``origin``;
    periods after ``origin`` are dropped.

    Returns:
        Table with schema ``OBSERVATION_SCHEMA`` sorted by (series_id, ds).

    Raises:
        StaleHistory: If a series has no window or its newest period at or before ``origin``
            is not ``origin``.
        OnlineDataError: If the grid has fewer periods than the history window.
    """
    origin = to_utc(origin)
    ids = sorted(windows)
    stale = [sid for sid in ids if (w := windows[sid]) is None or newest_at(w, origin) != origin]
    if stale:
        raise StaleHistory(origin, stale)
    if not ids:
        return OBSERVATION_SCHEMA.empty_table()
    wanted = pa.array(_window_periods(grid, origin, spec.data.features.history_window), TS_UTC)
    parts: list[pa.Table] = []
    for sid in ids:
        window = windows[sid]
        assert window is not None  # stale was empty
        keep = pc.is_in(window.ds, value_set=wanted)
        ds, y = window.ds.filter(keep), window.y.filter(keep)
        parts.append(
            pa.table(
                {"series_id": pa.repeat(sid, len(ds)).cast(pa.string()), "ds": ds, "y": y},
                schema=OBSERVATION_SCHEMA,
            )
        )
    return pa.concat_tables(parts).sort_by([("series_id", "ascending"), ("ds", "ascending")])


def _window_periods(grid: TimeGrid, end: datetime, n: int) -> list[datetime]:
    """Starts of the ``n`` grid periods ending with the one that starts at ``end``."""
    if n == 0:
        return []
    earlier = previous_periods(grid, end, n - 1) if n > 1 else ()
    if earlier is None:
        raise OnlineDataError(f"grid has fewer than {n} periods up to {end.isoformat()}")
    return [*(p.start for p in earlier), end]
