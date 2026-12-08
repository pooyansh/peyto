"""Feast adapter for FeatureSource: history through ``get_historical_features``.

Needs the ``feast`` extra. Conventions (see ``peyto.feast_repo``): the dataset is a Feast
feature view with the single feature ``y``, entities ``entity_id`` (the series id) and
``target_ts`` (the period start as ``datetime.isoformat()`` in UTC), and an ``event_timestamp``
that is the time the value became known.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import psycopg
import pyarrow as pa
from feast import FeatureStore
from feast.errors import FeatureViewNotFoundException
from psycopg import sql

from peyto.features.port import OBSERVATION_SCHEMA, observation_table

__all__ = ["FeastFeatureSource"]

_FEATURE = "y"
_SERIES_SQL = "SELECT DISTINCT entity_id FROM {table} WHERE event_timestamp <= %s ORDER BY 1"
_PERIODS_SQL = (
    "SELECT DISTINCT target_ts FROM {table} WHERE event_timestamp <= %s"
    " AND target_ts::timestamptz <= %s"
    " AND (%s::timestamptz IS NULL OR target_ts::timestamptz >= %s)"
)


class FeastFeatureSource:
    """Point-in-time reads through a ``feast.FeatureStore``.

    Args:
        store: Feast store whose registry contains the dataset's feature view.
        connect: Opens a read-only-capable connection to the offline store database. Used for
            the two things Feast cannot answer: which entities exist and which periods exist.
    """

    def __init__(self, store: FeatureStore, connect: Callable[[], psycopg.Connection[Any]]) -> None:
        self._store = store
        self._connect = connect

    def _table(self, dataset: str) -> sql.SQL | None:
        """The offline table behind a feature view, or None when the view is unknown."""
        try:
            view = self._store.get_feature_view(dataset)
        except FeatureViewNotFoundException:
            return None
        source = view.batch_source
        if source is None:
            return None
        return sql.SQL(source.get_table_query_string())

    def _query(self, query: sql.Composed, params: Sequence[Any]) -> list[tuple[Any, ...]]:
        with self._connect() as conn:
            conn.read_only = True
            with conn.cursor() as cur:
                cur.execute(query, params)
                return cur.fetchall()

    def series(self, dataset: str, *, as_of: datetime) -> tuple[str, ...]:
        """Distinct series ids with a value known at ``as_of``, sorted.

        Feast has no entity listing (it only answers keyed lookups), so this reads the
        distinct ``entity_id`` of the feature view's offline table with a read-only query.
        """
        table = self._table(dataset)
        if table is None:
            return ()
        rows = self._query(sql.SQL(_SERIES_SQL).format(table=table), [as_of])
        return tuple(r[0] for r in rows)

    def _candidate_periods(
        self, table: sql.SQL, start: datetime | None, end: datetime, as_of: datetime
    ) -> list[datetime]:
        query = sql.SQL(_PERIODS_SQL).format(table=table)
        rows = self._query(query, [as_of, end, start, start])
        return [datetime.fromisoformat(r[0]) for r in rows]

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
        """See FeatureSource.history.

        Feast joins an entity frame, it cannot scan. The frame is series x periods with
        ``event_timestamp = as_of``, so Feast picks, per key, the latest value known at
        ``as_of`` and corrections stay invisible earlier. ``periods`` come from the caller
        (the time grid) and are clipped to ``[start, end]``. Without them the candidates are
        the distinct ``target_ts`` in ``[start, end]`` known at ``as_of`` in the offline table,
        read with SQL; cells with no value come back null and are dropped.
        """
        table = self._table(dataset)
        if table is None:
            return OBSERVATION_SCHEMA.empty_table()
        if periods is None:
            wanted = self._candidate_periods(table, start, end, as_of)
        else:
            wanted = [p for p in periods if p <= end and (start is None or p >= start)]
        ids = list(series) if series is not None else list(self.series(dataset, as_of=as_of))
        if not ids or not wanted:
            return OBSERVATION_SCHEMA.empty_table()
        keys = sorted({p.astimezone(UTC).isoformat() for p in wanted})
        entity_df = pd.DataFrame(
            [(sid, ts) for sid in ids for ts in keys], columns=["entity_id", "target_ts"]
        )
        entity_df["event_timestamp"] = pd.Timestamp(as_of)
        # Feast drops its feast_entity_df_* upload table once the frame is materialized
        # (to_df); test_reads_leave_no_entity_frame_tables guards that.
        job = self._store.get_historical_features(
            entity_df=entity_df, features=[f"{dataset}:{_FEATURE}"]
        )
        frame = job.to_df()
        frame = frame.dropna(subset=[_FEATURE])
        if frame.empty:
            return OBSERVATION_SCHEMA.empty_table()
        stamps = [datetime.fromisoformat(t).astimezone(UTC) for t in frame["target_ts"]]
        out = observation_table(frame["entity_id"].tolist(), stamps, frame[_FEATURE].tolist())
        return out.sort_by([("series_id", "ascending"), ("ds", "ascending")])

    def materialize(self, end: datetime) -> None:
        """Load values known up to ``end`` into the online store, from the last materialized end.

        Feast tracks the materialized interval per feature view, so a repeat call with nothing
        new written since is a no-op.
        """
        self._store.materialize_incremental(end_date=end)
