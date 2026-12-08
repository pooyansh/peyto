"""Choose the FeatureSource adapter from the environment."""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import timedelta
from typing import Any

import psycopg

from peyto.features.port import FeatureSource
from peyto.features.postgres import PostgresFeatureSource
from peyto.timegrid import parse_duration

__all__ = [
    "FEATURE_SOURCE_ENV",
    "MATERIALIZE_OVERLAP_ENV",
    "build_feast_store",
    "build_feature_source",
]

FEATURE_SOURCE_ENV = "PEYTO_FEATURE_SOURCE"
MATERIALIZE_OVERLAP_ENV = "PEYTO_MATERIALIZE_OVERLAP"
_KINDS = ("postgres", "feast")


def build_feature_source(env: Mapping[str, str] | None = None) -> FeatureSource:
    """Build the feature source selected by ``PEYTO_FEATURE_SOURCE`` (default ``postgres``).

    The source is probed once (a connection is opened and closed), so a bad DSN fails here.

    Args:
        env: Environment to read; defaults to ``os.environ``.

    Returns:
        ``PostgresFeatureSource`` (reads ``PEYTO_FEATURES_DSN``) or ``FeastFeatureSource``
        (reads ``FEAST_PG_HOST/PORT/DB/USER/PW/SSLMODE`` and the optional
        ``PEYTO_MATERIALIZE_OVERLAP`` duration such as ``30m``, default ``1h``).

    Raises:
        ValueError: On an unknown kind, missing settings, a missing feast extra or an
            unreachable Feast registry.
        psycopg.Error: If the database cannot be reached.
    """
    e = os.environ if env is None else env
    kind = e.get(FEATURE_SOURCE_ENV) or "postgres"
    if kind == "postgres":
        return _postgres(e)
    if kind == "feast":
        return _feast(e)
    raise ValueError(f"{FEATURE_SOURCE_ENV} must be one of {_KINDS}, got {kind!r}")


def _postgres(env: Mapping[str, str]) -> FeatureSource:
    dsn = env.get("PEYTO_FEATURES_DSN")
    if not dsn:
        raise ValueError("PEYTO_FEATURES_DSN is not set")

    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(dsn, autocommit=True)

    connect().close()
    return PostgresFeatureSource(connect=connect)


def build_feast_store(env: Mapping[str, str] | None = None) -> Any:
    """The ``feast.FeatureStore`` configured from ``FEAST_PG_*`` (login: the caller's role).

    Raises:
        ValueError: If a Feast setting is missing, the feast extra is not installed, or the
            registry cannot be opened.
    """
    # Imported here: feast is an optional extra and heavy to import.
    try:
        from feast import FeatureStore
        from sqlalchemy.exc import SQLAlchemyError

        from peyto.feast_repo.config import DsnParts, repo_config
    except ImportError as exc:
        raise ValueError(f"this needs the feast extra (uv sync --extra feast): {exc}") from exc
    parts = DsnParts.from_env(env)
    try:
        return FeatureStore(config=repo_config(parts))
    except SQLAlchemyError as exc:
        raise ValueError(f"cannot open the Feast registry: {exc}") from exc


def _feast(env: Mapping[str, str]) -> FeatureSource:
    try:
        import feast  # noqa: F401  (fail on a missing extra before touching the database)

        from peyto.feast_repo.config import DsnParts
        from peyto.features.feast import DEFAULT_OVERLAP, FeastFeatureSource
    except ImportError as exc:
        raise ValueError(
            f"{FEATURE_SOURCE_ENV}=feast needs the feast extra (uv sync --extra feast): {exc}"
        ) from exc

    parts = DsnParts.from_env(env)
    overlap = _overlap(env, DEFAULT_OVERLAP)

    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(**parts.connect_kwargs(), autocommit=True)

    connect().close()
    return FeastFeatureSource(build_feast_store(env), connect, overlap=overlap)


def _overlap(env: Mapping[str, str], default: timedelta) -> timedelta:
    raw = env.get(MATERIALIZE_OVERLAP_ENV)
    if not raw:
        return default
    try:
        return parse_duration(raw)
    except ValueError as exc:
        raise ValueError(f"{MATERIALIZE_OVERLAP_ENV}: {exc}") from exc
