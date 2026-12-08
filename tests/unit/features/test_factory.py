"""build_feature_source: kind selection and configuration errors (no database needed)."""

from __future__ import annotations

import pytest

from peyto.features.factory import build_feature_source


def test_unknown_kind_is_rejected() -> None:
    with pytest.raises(ValueError, match="PEYTO_FEATURE_SOURCE"):
        build_feature_source({"PEYTO_FEATURE_SOURCE": "csv"})


def test_default_kind_is_postgres_and_needs_its_dsn() -> None:
    with pytest.raises(ValueError, match="PEYTO_FEATURES_DSN"):
        build_feature_source({})


def test_feast_kind_names_the_missing_setting() -> None:
    with pytest.raises(ValueError, match="FEAST_PG_HOST"):
        build_feature_source({"PEYTO_FEATURE_SOURCE": "feast"})
