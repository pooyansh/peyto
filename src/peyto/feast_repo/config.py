"""Build the Feast RepoConfig in code from connection parts (no YAML path dependency)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from feast.infra.offline_stores.contrib.postgres_offline_store.postgres import (
    PostgreSQLOfflineStoreConfig,
)
from feast.infra.online_stores.postgres_online_store.postgres import PostgreSQLOnlineStoreConfig
from feast.repo_config import RepoConfig

__all__ = ["DsnParts", "repo_config"]

PROJECT = "peyto"
OFFLINE_SCHEMA = "features"
ONLINE_SCHEMA = "online"
DEFAULT_PORT = 5432
# Feast defaults sslmode to "require", which fails against a plain local Postgres.
DEFAULT_SSLMODE = "prefer"


@dataclass(frozen=True)
class DsnParts:
    """Connection parts for the feature-store database."""

    host: str
    database: str
    user: str
    port: int = DEFAULT_PORT
    password: str = ""
    sslmode: str = DEFAULT_SSLMODE

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> DsnParts:
        """Read FEAST_PG_HOST/PORT/DB/USER/PW (the names feature_store.yaml expands).

        Raises:
            ValueError: If FEAST_PG_HOST, FEAST_PG_DB or FEAST_PG_USER is not set or empty.
        """
        e = os.environ if env is None else env

        def required(name: str) -> str:
            value = e.get(name)
            if not value:
                raise ValueError(f"{name} is not set")
            return value

        return cls(
            host=required("FEAST_PG_HOST"),
            port=int(e.get("FEAST_PG_PORT", DEFAULT_PORT)),
            database=required("FEAST_PG_DB"),
            user=required("FEAST_PG_USER"),
            password=e.get("FEAST_PG_PW", ""),
            sslmode=e.get("FEAST_PG_SSLMODE", DEFAULT_SSLMODE),
        )

    def connect_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``psycopg.connect`` to this database."""
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.database,
            "user": self.user,
            "password": self.password,
            "sslmode": self.sslmode,
        }

    def sqlalchemy_url(self) -> str:
        """SQLAlchemy URL (psycopg 3 driver) used by the SQL registry."""
        auth = quote(self.user, safe="")
        if self.password:
            auth += f":{quote(self.password, safe='')}"
        return (
            f"postgresql+psycopg://{auth}@{self.host}:{self.port}/{self.database}"
            f"?sslmode={self.sslmode}"
        )


def repo_config(dsn_parts: DsnParts) -> RepoConfig:
    """RepoConfig: SQL registry, Postgres offline and online stores, one database."""
    conn = dsn_parts.connect_kwargs()
    # Feast's store configs call the database "database"; psycopg calls it "dbname".
    conn["database"] = conn.pop("dbname")
    return RepoConfig(
        project=PROJECT,
        provider="local",
        # A dict, not a RegistryConfig: Feast resolves the SQL subclass from registry_type.
        registry={"registry_type": "sql", "path": dsn_parts.sqlalchemy_url()},
        offline_store=PostgreSQLOfflineStoreConfig(db_schema=OFFLINE_SCHEMA, **conn),
        online_store=PostgreSQLOnlineStoreConfig(db_schema=ONLINE_SCHEMA, **conn),
        entity_key_serialization_version=3,
    )
