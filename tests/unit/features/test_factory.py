"""build_feature_source: kind selection and configuration errors (no database needed)."""

from __future__ import annotations

from datetime import timedelta

import psycopg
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


FEAST_ENV = {
    "PEYTO_FEATURE_SOURCE": "feast",
    "FEAST_PG_HOST": "h",
    "FEAST_PG_DB": "d",
    "FEAST_PG_USER": "u",
}


class _Conn:
    def close(self) -> None:
        return None


def _stub_feast(monkeypatch: pytest.MonkeyPatch) -> None:
    import feast

    monkeypatch.setattr(feast, "FeatureStore", lambda config: object())
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: _Conn())


def test_feast_overlap_defaults_to_one_hour(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_feast(monkeypatch)
    source = build_feature_source(FEAST_ENV)
    assert source._overlap == timedelta(hours=1)  # type: ignore[attr-defined]


def test_feast_overlap_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_feast(monkeypatch)
    source = build_feature_source({**FEAST_ENV, "PEYTO_MATERIALIZE_OVERLAP": "30m"})
    assert source._overlap == timedelta(minutes=30)  # type: ignore[attr-defined]


def test_feast_overlap_must_be_a_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_feast(monkeypatch)
    with pytest.raises(ValueError, match="PEYTO_MATERIALIZE_OVERLAP"):
        build_feature_source({**FEAST_ENV, "PEYTO_MATERIALIZE_OVERLAP": "soon"})
