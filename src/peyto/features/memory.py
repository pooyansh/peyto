"""In-memory FeatureSource for tests and notebooks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import pyarrow as pa

from peyto.features.port import OBSERVATION_SCHEMA, observation_table

__all__ = ["InMemoryFeatureSource"]

_Row = tuple[str, str, datetime, float, datetime]  # dataset, series, ds, y, loaded_at


class InMemoryFeatureSource:
    """Holds (dataset, series_id, ds, y, loaded_at) rows and answers point-in-time reads."""

    def __init__(self) -> None:
        self._rows: list[_Row] = []

    def add(self, dataset: str, table: pa.Table, loaded_at: datetime) -> None:
        """Append observations from ``table`` (series_id, ds, y) loaded at ``loaded_at``."""
        sids: list[Any] = table.column("series_id").to_pylist()
        stamps: list[Any] = table.column("ds").to_pylist()
        values: list[Any] = table.column("y").to_pylist()
        for sid, ds, y in zip(sids, stamps, values, strict=True):
            self._rows.append((dataset, sid, ds, y, loaded_at))

    def history(
        self,
        dataset: str,
        *,
        start: datetime | None,
        end: datetime,
        as_of: datetime,
        series: Sequence[str] | None = None,
        periods: Sequence[datetime] | None = None,
    ) -> pa.Table:
        """See FeatureSource.history (``periods`` is ignored: this adapter scans)."""
        wanted = None if series is None else set(series)
        latest: dict[tuple[str, datetime], tuple[datetime, float]] = {}
        for ds_name, sid, ds, y, loaded in self._rows:
            if ds_name != dataset or loaded > as_of or ds > end:
                continue
            if (start is not None and ds < start) or (wanted is not None and sid not in wanted):
                continue
            key = (sid, ds)
            if key not in latest or loaded >= latest[key][0]:
                latest[key] = (loaded, y)
        keys = sorted(latest)
        if not keys:
            return OBSERVATION_SCHEMA.empty_table()
        return observation_table(
            [k[0] for k in keys], [k[1] for k in keys], [latest[k][1] for k in keys]
        )

    def series(self, dataset: str, *, as_of: datetime) -> tuple[str, ...]:
        """See FeatureSource.series."""
        return tuple(
            sorted(
                {
                    sid
                    for name, sid, _, _, loaded in self._rows
                    if name == dataset and loaded <= as_of
                }
            )
        )

    def materialize(
        self,
        end: datetime,
        *,
        windows: Mapping[str, int] | None = None,
        since: Mapping[str, datetime] | None = None,
    ) -> Mapping[str, Any]:
        """See FeatureSource.materialize: nothing to do for a plain source."""
        return {"materialize": "noop: plain feature source"}
