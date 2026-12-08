"""Feast data sources over the feature-store Postgres tables."""

from feast.infra.offline_stores.contrib.postgres_offline_store.postgres_source import (
    PostgreSQLSource,
)

target_values_source = PostgreSQLSource(
    name="target_values_source",
    table="features.target_values",
    timestamp_field="event_timestamp",
    created_timestamp_column="created",
)

target_recent_source = PostgreSQLSource(
    name="target_recent_source",
    table="features.target_recent",
    timestamp_field="event_timestamp",
    created_timestamp_column="created",
)

__all__ = ["target_recent_source", "target_values_source"]
