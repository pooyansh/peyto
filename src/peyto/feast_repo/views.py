"""Feast feature views."""

from datetime import timedelta

from feast import FeatureView, Field
from feast.types import Float64

from peyto.feast_repo.entities import entity_id, target_ts
from peyto.feast_repo.sources import target_values_source

TTL = timedelta(days=3650)

target_values = FeatureView(
    name="target_values",
    entities=[entity_id, target_ts],
    schema=[Field(name="y", dtype=Float64)],
    ttl=TTL,
    source=target_values_source,
    online=True,
)

__all__ = ["target_values"]
