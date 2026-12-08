"""Feast feature views."""

from datetime import timedelta

from feast import FeatureView, Field
from feast.types import Array, Float64, String

from peyto.feast_repo.entities import entity_id, target_ts
from peyto.feast_repo.sources import target_recent_source, target_values_source
from peyto.features.keys import RECENT_VIEW

# Feast 0.68: a zero TTL means the values never expire, for historical retrieval (no lower bound
# on event_timestamp) and for materialization. The SQL helpers apply no age bound either.
TTL = timedelta(0)

target_values = FeatureView(
    name="target_values",
    entities=[entity_id, target_ts],
    schema=[Field(name="y", dtype=Float64)],
    ttl=TTL,
    source=target_values_source,
    online=True,
)

# The last L target values per entity as one array (see features.rebuild_target_recent), read
# online with a single keyed lookup. Only the online store serves it; the TTL bounds how old a
# window may be before Feast stops returning it.
RECENT_TTL = timedelta(days=7)

target_recent = FeatureView(
    name=RECENT_VIEW,
    entities=[entity_id],
    schema=[
        Field(name="y_window", dtype=Array(Float64)),
        Field(name="ds_window", dtype=Array(String)),
        Field(name="window_end", dtype=String),
    ],
    ttl=RECENT_TTL,
    source=target_recent_source,
    online=True,
)

__all__ = ["target_recent", "target_values"]
