"""Feast adapter for FeatureSource: history through ``get_historical_features``.

Needs the ``feast`` extra. Conventions (see ``peyto.feast_repo``): the dataset is a Feast
feature view with the single feature ``y``, entities ``entity_id`` (the series id) and
``target_ts`` (the period start as ``datetime.isoformat()`` in UTC), and an ``event_timestamp``
that is the time the value became known.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import psycopg
import pyarrow as pa
from feast import FeatureStore
from feast.errors import FeatureViewNotFoundException
from psycopg import sql

from peyto.features.keys import RECENT_VIEW, target_key
from peyto.features.port import OBSERVATION_SCHEMA

__all__ = ["DEFAULT_OVERLAP", "FeastFeatureSource"]

logger = logging.getLogger(__name__)

_FEATURE = "y"
DEFAULT_OVERLAP = timedelta(hours=1)
_EARLIEST_SQL = "SELECT min(event_timestamp) FROM {table}"
_REBUILD_SQL = "SELECT features.rebuild_target_recent(%s, %s, %s, %s)"
_SERIES_SQL = "SELECT DISTINCT entity_id FROM {table} WHERE event_timestamp <= %s ORDER BY 1"
_KEYS_SQL = (
    "SELECT DISTINCT entity_id, target_ts FROM {table} WHERE event_timestamp <= %s"
    " AND target_ts::timestamptz <= %s"
    " AND (%s::timestamptz IS NULL OR target_ts::timestamptz >= %s)"
    " AND (%s::text[] IS NULL OR entity_id = ANY(%s::text[]))"
)


class FeastFeatureSource:
    """Point-in-time reads through a ``feast.FeatureStore``.

    Args:
        store: Feast store whose registry contains the dataset's feature view.
        connect: Opens a read-only-capable connection to the offline store database. Used for
            the two things Feast cannot answer: which entities and periods exist.
        overlap: How far before the last materialized end each materialize run starts again,
            so rows the loader committed late (``event_timestamp`` below that end) still reach
            the online store.
    """

    def __init__(
        self,
        store: FeatureStore,
        connect: Callable[[], psycopg.Connection[Any]],
        *,
        overlap: timedelta = DEFAULT_OVERLAP,
    ) -> None:
        self._store = store
        self._connect = connect
        self._overlap = overlap
        self._tables: dict[str, sql.SQL] = {}

    def _table(self, dataset: str) -> sql.SQL | None:
        """The offline table behind a feature view, or None when the view is unknown.

        Known views are memoized per instance; an unknown one is looked up again, so a view
        applied later is found.
        """
        cached = self._tables.get(dataset)
        if cached is not None:
            return cached
        try:
            view = self._store.get_feature_view(dataset)
        except FeatureViewNotFoundException:
            return None
        source = view.batch_source
        if source is None:
            return None
        table = sql.SQL(source.get_table_query_string())
        self._tables[dataset] = table
        return table

    @staticmethod
    def _query(
        conn: psycopg.Connection[Any], query: sql.Composed, params: Sequence[Any]
    ) -> list[tuple[Any, ...]]:
        with conn.cursor() as cur:
            cur.execute(query, params)
            return cur.fetchall()

    def _read_only(self) -> psycopg.Connection[Any]:
        conn = self._connect()
        # conn.read_only is ignored on an autocommit connection, so set the session default.
        conn.execute("SET default_transaction_read_only = on")
        return conn

    def _series(self, conn: psycopg.Connection[Any], table: sql.SQL, as_of: datetime) -> list[str]:
        rows = self._query(conn, sql.SQL(_SERIES_SQL).format(table=table), [as_of])
        return [r[0] for r in rows]

    def series(self, dataset: str, *, as_of: datetime) -> tuple[str, ...]:
        """Distinct series ids with a value known at ``as_of``, sorted.

        Feast has no entity listing (it only answers keyed lookups), so this reads the
        distinct ``entity_id`` of the feature view's offline table with a read-only query.
        """
        table = self._table(dataset)
        if table is None:
            return ()
        with self._read_only() as conn:
            return tuple(self._series(conn, table, as_of))

    def _known_keys(
        self,
        conn: psycopg.Connection[Any],
        table: sql.SQL,
        start: datetime | None,
        end: datetime,
        as_of: datetime,
        series: Sequence[str] | None,
    ) -> pd.DataFrame:
        """Distinct (entity_id, target_ts) known at ``as_of`` within ``[start, end]``."""
        query = sql.SQL(_KEYS_SQL).format(table=table)
        ids = None if series is None else list(series)
        rows = self._query(conn, query, [as_of, end, start, start, ids, ids])
        return pd.DataFrame(rows, columns=["entity_id", "target_ts"])

    def _entity_frame(
        self,
        table: sql.SQL,
        *,
        start: datetime | None,
        end: datetime,
        as_of: datetime,
        series: Sequence[str] | None,
        periods: Sequence[datetime] | None,
    ) -> pd.DataFrame:
        """The (entity_id, target_ts) rows to read; the database is only opened if needed."""
        if periods is None:
            with self._read_only() as conn:
                return self._known_keys(conn, table, start, end, as_of, series)
        keys = self._keys(self._clip(periods, start, end))
        if series is None:
            with self._read_only() as conn:
                ids = self._series(conn, table, as_of)
        else:
            ids = list(series)
        return pd.MultiIndex.from_product([ids, keys], names=["entity_id", "target_ts"]).to_frame(
            index=False
        )

    @staticmethod
    def _keys(periods: Sequence[datetime]) -> list[str]:
        return sorted({target_key(p) for p in periods})

    @staticmethod
    def _clip(periods: Sequence[datetime], start: datetime | None, end: datetime) -> list[datetime]:
        return [p for p in periods if p <= end and (start is None or p >= start)]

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

        Feast joins an entity frame, it cannot scan. The frame has ``event_timestamp = as_of``,
        so Feast picks, per key, the latest value known at ``as_of`` and corrections stay
        invisible earlier. ``periods`` come from the caller (the time grid, so bounded): they
        are clipped to ``[start, end]`` and crossed with the series. Without them the frame is
        exactly the distinct (entity_id, target_ts) pairs in ``[start, end]`` known at ``as_of``
        in the offline table, read with SQL, so sparse series are not crossed with each other's
        periods. Cells with no value at ``as_of`` come back null and are dropped.
        """
        table = self._table(dataset)
        if table is None:
            return OBSERVATION_SCHEMA.empty_table()
        entity_df = self._entity_frame(
            table, start=start, end=end, as_of=as_of, series=series, periods=periods
        )
        if entity_df.empty:
            return OBSERVATION_SCHEMA.empty_table()
        entity_df["event_timestamp"] = pd.Timestamp(as_of)
        # Feast drops its feast_entity_df_* upload table once the frame is materialized
        # (to_df); test_reads_leave_no_entity_frame_tables guards that.
        job = self._store.get_historical_features(
            entity_df=entity_df, features=[f"{dataset}:{_FEATURE}"]
        )
        frame = job.to_df().dropna(subset=[_FEATURE])
        if frame.empty:
            return OBSERVATION_SCHEMA.empty_table()
        observed = pd.DataFrame(
            {
                "series_id": frame["entity_id"],
                "ds": pd.to_datetime(frame["target_ts"], utc=True),
                "y": frame[_FEATURE],
            }
        )
        out = pa.Table.from_pandas(observed, schema=OBSERVATION_SCHEMA, preserve_index=False)
        return out.sort_by([("series_id", "ascending"), ("ds", "ascending")])

    def _earliest(self, view_name: str) -> datetime | None:
        """Earliest ``event_timestamp`` in the view's offline table (None when it is empty)."""
        table = self._table(view_name)
        if table is None:
            return None
        with self._read_only() as conn:
            rows = self._query(conn, sql.SQL(_EARLIEST_SQL).format(table=table), [])
        return rows[0][0] if rows else None

    def _window_start(self, view_name: str, last_end: datetime | None) -> datetime | None:
        if last_end is not None:
            return last_end - self._overlap
        return self._earliest(view_name)

    def _recent_datasets(self, windows: Mapping[str, int]) -> tuple[list[str], list[str]]:
        """The dataset ``target_recent`` serves, and the ones skipped (a warning is logged).

        ``target_recent`` has no dataset column, so it serves exactly one dataset (I-17): the
        first (by name) of the datasets that are Feast views with an offline table. Returns two
        empty lists when the ``target_recent`` view is not registered.
        """
        if self._table(RECENT_VIEW) is None:
            return [], []
        datasets = sorted(d for d in windows if self._table(d) is not None)
        served, skipped = datasets[:1], datasets[1:]
        if skipped:
            logger.warning(
                "%s serves one dataset (I-17): rebuilding %s, skipping %s",
                RECENT_VIEW,
                served,
                skipped,
            )
        return served, skipped

    def _rebuild(
        self,
        datasets: Sequence[str],
        windows: Mapping[str, int],
        as_of: datetime,
        since: Mapping[str, datetime] | None,
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        with self._connect() as conn:
            for dataset in datasets:
                args = (dataset, windows[dataset], as_of, (since or {}).get(dataset))
                row = conn.execute(_REBUILD_SQL, args).fetchone()
                counts[dataset] = int(row[0]) if row else 0
        return counts

    def rebuild_recent(
        self,
        windows: Mapping[str, int],
        as_of: datetime,
        *,
        since: Mapping[str, datetime] | None = None,
    ) -> dict[str, int]:
        """Append the ``target_recent`` rows for the datasets that have an online path.

        A dataset is rebuilt when it is a Feast view with an offline table and the
        ``target_recent`` view is registered; others (the plain-Postgres datasets) are skipped.
        ``target_recent`` serves one dataset (I-17); when several are asked for, the first by
        name is rebuilt and the others are skipped with a warning.

        Args:
            windows: Dataset name to history length ``L`` (the max over the specs using it).
            as_of: Knowledge time; becomes the rows' ``event_timestamp``.
            since: Dataset name to the oldest target period worth reading; older observations
                are not scanned (see ``features.rebuild_target_recent``).

        Returns:
            Rows appended per rebuilt dataset.
        """
        served, _ = self._recent_datasets(windows)
        return self._rebuild(served, windows, as_of, since)

    def materialize(
        self,
        end: datetime,
        *,
        windows: Mapping[str, int] | None = None,
        since: Mapping[str, datetime] | None = None,
    ) -> Mapping[str, Any]:
        """Load values known up to ``end`` into the online store.

        First, with ``windows``, the ``target_recent`` windows are rebuilt as of ``end`` (see
        :meth:`rebuild_recent` for ``since``).

        Per feature view the window starts ``overlap`` before the end of the last materialized
        interval (the earliest value on the first run) and re-upserts the latest value of every
        key in it, which is idempotent. The overlap catches rows committed late; see
        :func:`peyto.features.postgres.load_feast_observations` for the loader's side of that
        contract.

        Returns:
            Manifest entries: ``materialized_to`` (``end`` as ISO-8601) and, when windows were
            rebuilt, ``target_recent_rows`` (rows appended per dataset) and, when datasets
            were left out, ``target_recent_skipped``.
        """
        served, skipped = self._recent_datasets(windows) if windows else ([], [])
        rebuilt = self._rebuild(served, windows or {}, end, since)
        for view in self._store.list_feature_views():
            start = self._window_start(view.name, view.most_recent_end_time)
            if start is not None and start <= end:
                self._store.materialize(start_date=start, end_date=end, feature_views=[view.name])
        manifest: dict[str, Any] = {"materialized_to": end.isoformat()}
        if rebuilt:
            manifest["target_recent_rows"] = rebuilt
        if skipped:
            manifest["target_recent_skipped"] = skipped
        return manifest
