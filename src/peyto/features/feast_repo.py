"""Apply the declared feature repo (entities, views, services) to a Feast store."""

from __future__ import annotations

from typing import Any

from feature_repo.entities import entity_id, target_ts
from feature_repo.services import target_values_v1
from feature_repo.views import target_values

__all__ = ["apply_repo"]


def apply_repo(store: Any) -> None:
    """Register the repo objects in the store's registry (idempotent).

    Args:
        store: A ``feast.FeatureStore``.
    """
    store.apply([entity_id, target_ts, target_values, target_values_v1])
