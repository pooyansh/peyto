"""Feast entities. Both are strings: the period start is an ISO-8601 UTC join key."""

from feast import Entity
from feast.value_type import ValueType

entity_id = Entity(name="entity_id", join_keys=["entity_id"], value_type=ValueType.STRING)
target_ts = Entity(name="target_ts", join_keys=["target_ts"], value_type=ValueType.STRING)

__all__ = ["entity_id", "target_ts"]
