"""``feature_repo/repo.py`` (the ``feast`` CLI entry point) must import and expose the objects."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

pytest.importorskip("feast")

REPO_FILE = Path(__file__).resolve().parents[3] / "feature_repo" / "repo.py"


def test_repo_file_exposes_entities_views_and_service() -> None:
    namespace = runpy.run_path(str(REPO_FILE))
    assert namespace["entity_id"].name == "entity_id"
    assert namespace["target_ts"].name == "target_ts"
    assert namespace["target_values"].name == "target_values"
    assert namespace["target_values_v1"].name == "target_values_v1"
    assert namespace["target_values_source"].name == "target_values_source"
    assert namespace["target_recent"].name == "target_recent"
    assert namespace["target_recent_online_v1"].name == "target_recent_online_v1"
