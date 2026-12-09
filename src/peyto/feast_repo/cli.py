"""``peyto-feast-apply``: register the peyto Feast objects in the registry (idempotent)."""

from __future__ import annotations

import sys

import psycopg

from peyto.config.secrets import resolve_or_exit
from peyto.feast_repo import apply_repo
from peyto.feast_repo.config import DsnParts, repo_config
from peyto.feast_repo.grants import grant_worker_writes

__all__ = ["main"]

EXIT_BAD_CONFIG = 2


def main() -> int:
    """Apply the repo using ``FEAST_PG_*`` from the environment; returns an exit code.

    Safe to run on every ``docker compose up``: applying the same objects again changes
    nothing (never call ``FeatureStore.teardown`` first, it breaks the next apply).
    """
    resolve_or_exit()
    from feast import FeatureStore

    try:
        parts = DsnParts.from_env()
    except ValueError as exc:
        print(f"peyto-feast-apply: {exc}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    apply_repo(FeatureStore(config=repo_config(parts)))
    with psycopg.connect(**parts.connect_kwargs(), autocommit=True) as conn:
        grant_worker_writes(conn)
    print("peyto-feast-apply: applied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
