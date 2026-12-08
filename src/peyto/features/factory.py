"""Choose the FeatureSource adapter from the environment."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import psycopg

from peyto.features.port import FeatureSource
from peyto.features.postgres import PostgresFeatureSource

__all__ = ["FEATURE_SOURCE_ENV", "build_feature_source"]

FEATURE_SOURCE_ENV = "PEYTO_FEATURE_SOURCE"
_KINDS = ("postgres", "feast")


def build_feature_source(env: Mapping[str, str] | None = None) -> FeatureSource:
    """Build the feature source selected by ``PEYTO_FEATURE_SOURCE`` (default ``postgres``).

    The source is probed once (a connection is opened and closed), so a bad DSN fails here.

    Args:
        env: Environment to read; defaults to ``os.environ``.

    Returns:
        ``PostgresFeatureSource`` (reads ``PEYTO_FEATURES_DSN``) or ``FeastFeatureSource``
        (reads ``FEAST_PG_HOST/PORT/DB/USER/PW/SSLMODE``).

    Raises:
        ValueError: On an unknown kind or missing settings.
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


def _feast(env: Mapping[str, str]) -> FeatureSource:
    # Imported here: feast is an optional extra and heavy to import.
    from feast import FeatureStore

    from peyto.feast_repo.config import DsnParts, repo_config
    from peyto.features.feast import FeastFeatureSource

    try:
        parts = DsnParts.from_env(env)
    except KeyError as exc:
        raise ValueError(f"{exc.args[0]} is not set") from exc

    def connect() -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=parts.host,
            port=parts.port,
            dbname=parts.database,
            user=parts.user,
            password=parts.password,
            sslmode=parts.sslmode,
            autocommit=True,
        )

    connect().close()
    return FeastFeatureSource(FeatureStore(config=repo_config(parts)), connect)
