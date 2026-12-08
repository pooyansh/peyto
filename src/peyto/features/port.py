"""FeatureSource port: point-in-time reads of target observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Protocol

import pyarrow as pa

__all__ = ["OBSERVATION_SCHEMA", "FeatureSource", "observation_table"]

_FIELDS: list[tuple[str, pa.DataType]] = [
    ("series_id", pa.string()),
    ("ds", pa.timestamp("us", tz="UTC")),
    ("y", pa.float64()),
]
OBSERVATION_SCHEMA = pa.schema(_FIELDS)


def observation_table(
    series_id: Sequence[str], ds: Sequence[datetime], y: Sequence[float]
) -> pa.Table:
    """Build an observation table with the exact port schema.

    Args:
        series_id: Series identifiers.
        ds: Timezone-aware timestamps.
        y: Observed values.

    Returns:
        Table with schema OBSERVATION_SCHEMA (not sorted).
    """
    return pa.table(
        {"series_id": list(series_id), "ds": list(ds), "y": list(y)}, schema=OBSERVATION_SCHEMA
    )


class FeatureSource(Protocol):
    """Read access to observations, as known at a point in time."""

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
        """Observations with start <= ds <= end, as known at as_of.

        Point-in-time: for each (series_id, ds), the row with the latest loaded_at <= as_of
        (corrections are new rows). Schema: series_id string, ds timestamp[us, UTC], y float64,
        sorted by (series_id, ds). ``start=None`` means from the first observation.

        ``periods`` optionally lists the candidate period starts (the time grid). Adapters that
        scan (memory, Postgres) ignore it; adapters that join an entity frame (Feast) use it
        and otherwise derive candidates from their store.
        """
        ...

    def series(self, dataset: str, *, as_of: datetime) -> tuple[str, ...]:
        """Distinct series ids known at as_of, sorted."""
        ...

    def materialize(
        self,
        end: datetime,
        *,
        windows: Mapping[str, int] | None = None,
        since: Mapping[str, datetime] | None = None,
    ) -> Mapping[str, Any]:
        """Make values known up to ``end`` available for online serving.

        ``windows`` maps a dataset to the history length ``L`` its online path needs; a source
        with an online history view rebuilds it (as of ``end``) before loading the online store.
        ``since`` maps a dataset to the oldest target period that rebuild needs to read.

        Returns:
            Entries for the job's run manifest. Plain sources have nothing to do and say so.
        """
        ...
