"""Feast definitions (entities, sources, views, services) and applying them to a store."""

from __future__ import annotations

from typing import Any

from peyto.feast_repo.entities import entity_id, target_ts
from peyto.feast_repo.services import target_recent_online_v1, target_values_v1
from peyto.feast_repo.sources import target_recent_source, target_values_source
from peyto.feast_repo.views import target_recent, target_values

__all__ = [
    "apply_repo",
    "entity_id",
    "target_recent",
    "target_recent_online_v1",
    "target_recent_source",
    "target_ts",
    "target_values",
    "target_values_source",
    "target_values_v1",
]


def apply_repo(store: Any) -> None:
    """Register the repo objects in the store's registry (idempotent).

    Args:
        store: A ``feast.FeatureStore``.
    """
    store.apply(
        [
            entity_id,
            target_ts,
            target_values,
            target_values_v1,
            target_recent,
            target_recent_online_v1,
        ]
    )
