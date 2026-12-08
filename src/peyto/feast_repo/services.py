"""Feast feature services (the versioned read contracts that specs refer to)."""

from feast import FeatureService

from peyto.feast_repo.views import target_recent, target_values

target_values_v1 = FeatureService(name="target_values_v1", features=[target_values])

target_recent_online_v1 = FeatureService(name="target_recent_online_v1", features=[target_recent])

__all__ = ["target_recent_online_v1", "target_values_v1"]
