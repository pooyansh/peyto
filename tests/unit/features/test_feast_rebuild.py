"""FeastFeatureSource.rebuild_recent / materialize with a fake store and connection."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from feast.errors import FeatureViewNotFoundException

from peyto.features.feast import FeastFeatureSource

AS_OF = datetime(2026, 2, 1, tzinfo=UTC)
SINCE = datetime(2026, 1, 25, tzinfo=UTC)


class FakeStore:
    def __init__(self, views: set[str]) -> None:
        self.views = views
        self.materialized: list[str] = []

    def get_feature_view(self, name: str) -> Any:
        if name not in self.views:
            raise FeatureViewNotFoundException(name, "p")
        return SimpleNamespace(
            batch_source=SimpleNamespace(get_table_query_string=lambda: f"features.{name}")
        )

    def list_feature_views(self) -> list[Any]:
        return [SimpleNamespace(name=v, most_recent_end_time=AS_OF) for v in sorted(self.views)]

    def materialize(self, *, start_date: datetime, end_date: datetime, feature_views: list[str]):
        self.materialized += feature_views


class FakeConn:
    def __init__(self, calls: list[tuple[Any, ...]]) -> None:
        self.calls = calls

    def __enter__(self) -> FakeConn:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, query: str, args: tuple[Any, ...]) -> Any:
        self.calls.append(args)
        return SimpleNamespace(fetchone=lambda: (3,))


def _source(views: set[str]) -> tuple[FeastFeatureSource, FakeStore, list[tuple[Any, ...]]]:
    calls: list[tuple[Any, ...]] = []
    store = FakeStore(views)
    return FeastFeatureSource(store, lambda: FakeConn(calls)), store, calls  # type: ignore[arg-type]


def test_more_than_one_dataset_rebuilds_the_first_and_skips_the_rest(
    caplog: pytest.LogCaptureFixture,
) -> None:
    source, _, calls = _source({"target_recent", "ds_a", "ds_b"})
    with caplog.at_level(logging.WARNING):
        counts = source.rebuild_recent({"ds_b": 5, "ds_a": 7}, AS_OF)
    assert counts == {"ds_a": 3}
    assert calls == [("ds_a", 7, AS_OF, None)]
    assert "ds_b" in caplog.text


def test_materialize_records_skipped_datasets_and_still_materializes_every_view() -> None:
    source, store, calls = _source({"target_recent", "ds_a", "ds_b"})
    manifest = source.materialize(AS_OF, windows={"ds_a": 7, "ds_b": 5}, since={"ds_a": SINCE})
    assert manifest["target_recent_rows"] == {"ds_a": 3}
    assert manifest["target_recent_skipped"] == ["ds_b"]
    assert calls == [("ds_a", 7, AS_OF, SINCE)]
    assert sorted(store.materialized) == ["ds_a", "ds_b", "target_recent"]
