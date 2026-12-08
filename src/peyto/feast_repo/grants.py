"""Registry write grants for the workers' ``feast_worker`` login.

``db/features/012`` leaves ``feast_worker`` read-only on the registry. Materialization has to
record the materialized interval on the feature view, and those tables only exist after the
first apply, so the grant is issued by ``peyto-feast-apply`` once the repo is applied.
"""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg import sql

__all__ = ["REGISTRY_WRITE_TABLES", "WORKER_ROLE", "grant_worker_writes"]

WORKER_ROLE = "feast_worker"
# What FeatureStore.materialize_incremental updates in the SQL registry.
REGISTRY_WRITE_TABLES = ("feature_views", "feast_metadata")


def grant_worker_writes(conn: psycopg.Connection[Any]) -> None:
    """Let the workers' role UPDATE the registry tables materialization writes (idempotent).

    Run as the owner of the registry tables (the ``feast`` role). Does nothing when the
    worker role does not exist (a database without the ``db/features/011`` migration).

    Args:
        conn: Autocommit connection logged in as the registry owner.
    """
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (WORKER_ROLE,)).fetchone()
    if exists is None:
        return
    for table in REGISTRY_WRITE_TABLES:
        conn.execute(
            sql.SQL("GRANT UPDATE ON {} TO {}").format(
                sql.Identifier("public", table), sql.Identifier(WORKER_ROLE)
            )
        )
