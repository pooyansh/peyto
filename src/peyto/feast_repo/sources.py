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

__all__ = ["target_values_source"]
