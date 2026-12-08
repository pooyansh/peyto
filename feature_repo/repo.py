"""Entry point for the ``feast`` CLI: the definitions live in the ``peyto.feast_repo`` package."""

from peyto.feast_repo import (
    entity_id,
    target_recent,
    target_recent_online_v1,
    target_recent_source,
    target_ts,
    target_values,
    target_values_source,
    target_values_v1,
)

__all__ = [
    "entity_id",
    "target_recent",
    "target_recent_online_v1",
    "target_recent_source",
    "target_ts",
    "target_values",
    "target_values_source",
    "target_values_v1",
]
