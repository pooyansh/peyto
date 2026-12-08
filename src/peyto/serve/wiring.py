"""Build serve's collaborators from the environment."""

from __future__ import annotations

from collections.abc import Mapping

from peyto.features.online import FeastOnlineSource

__all__ = ["build_online_source"]


def build_online_source(env: Mapping[str, str] | None = None) -> FeastOnlineSource:
    """The Feast online reader, configured from ``FEAST_PG_*`` (login: ``feast_serve``).

    Raises:
        ValueError: If a Feast setting is missing, the feast extra is not installed, or the
            registry cannot be opened.
    """
    try:
        from feast import FeatureStore
        from sqlalchemy.exc import SQLAlchemyError

        from peyto.feast_repo.config import DsnParts, repo_config
    except ImportError as exc:
        raise ValueError(f"serve needs the feast extra (uv sync --extra feast): {exc}") from exc
    parts = DsnParts.from_env(env)
    try:
        store = FeatureStore(config=repo_config(parts))
    except SQLAlchemyError as exc:
        raise ValueError(f"cannot open the Feast registry: {exc}") from exc
    return FeastOnlineSource(store)
