"""Shared spec + grid loading against real Postgres."""

from __future__ import annotations

from typing import Any

import psycopg
import pytest
from api_job_support import new_spec

from peyto.specs import SpecNotFound, load_spec_with_grid, spec_grid

pytestmark = pytest.mark.integration

Db = dict[str, psycopg.Connection[Any]]


def test_load_spec_with_grid_returns_latest_version_and_its_grid(db: Db) -> None:
    name = new_spec(db)
    stored, spec, grid = load_spec_with_grid(db["api"], name)
    assert (stored.name, stored.version) == (name, 1)
    assert spec.metadata.name == name
    assert grid is not None
    assert spec_grid(db["api"], spec) is not None


def test_load_spec_with_grid_unknown_version_raises_spec_not_found(db: Db) -> None:
    name = new_spec(db)
    with pytest.raises(SpecNotFound):
        load_spec_with_grid(db["api"], name, 99)
