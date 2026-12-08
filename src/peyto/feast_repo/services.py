"""Feast feature services (the versioned read contracts that specs refer to)."""

from feast import FeatureService

from peyto.feast_repo.views import target_values

target_values_v1 = FeatureService(name="target_values_v1", features=[target_values])

__all__ = ["target_values_v1"]
