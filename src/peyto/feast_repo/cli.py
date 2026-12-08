"""``peyto-feast-apply``: register the peyto Feast objects in the registry (idempotent)."""

from __future__ import annotations

import sys

from peyto.feast_repo import apply_repo
from peyto.feast_repo.config import DsnParts, repo_config

__all__ = ["main"]

EXIT_BAD_CONFIG = 2


def main() -> int:
    """Apply the repo using ``FEAST_PG_*`` from the environment; returns an exit code.

    Safe to run on every ``docker compose up``: applying the same objects again changes
    nothing (never call ``FeatureStore.teardown`` first, it breaks the next apply).
    """
    from feast import FeatureStore

    try:
        parts = DsnParts.from_env()
    except KeyError as exc:
        print(f"peyto-feast-apply: {exc.args[0]} is not set", file=sys.stderr)
        return EXIT_BAD_CONFIG
    apply_repo(FeatureStore(config=repo_config(parts)))
    print("peyto-feast-apply: applied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
