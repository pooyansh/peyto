"""core.model_images: the catalog of model images by digest, and who may touch it."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import psycopg
import pytest

pytestmark = pytest.mark.integration

DIGEST = "a" * 64
REF = f"registry.example.com:5000/peyto/models@sha256:{DIGEST}"
READERS = ("api", "exp", "inf", "monitor", "console")
INSERT = """
INSERT INTO core.model_images
  (ref, repository, lock_hash, plugin, plugin_version, capabilities, params_schema, contract,
   python, peyto_version, conformance, requirements, created_by)
VALUES (%s, 'peyto/models', 'l' , 'p', '1.0.0', '{}', '{}', '1.0', '3.12', '0.1.0', 'passed',
        '{}', 'tester')
"""


@pytest.fixture(autouse=True)
def _clean(db: dict[str, psycopg.Connection[Any]]) -> Iterator[None]:
    db["super"].execute("DELETE FROM core.model_images")
    yield
    db["super"].execute("DELETE FROM core.model_images")


def test_insert_and_read_as_each_reader_role(db: dict[str, psycopg.Connection[Any]]) -> None:
    db["api"].execute(INSERT, (REF,))
    for role in READERS:
        row = (
            db[role].execute("SELECT plugin, retrain_strategies FROM core.model_images").fetchall()
        )
        assert row == [("p", ["full"])], role
    # the serve role reads it too
    assert db["super"].execute(
        "SELECT has_table_privilege('serve_role', 'core.model_images', 'SELECT')"
    ).fetchone() == (True,)


def test_ref_must_be_registry_qualified_digest(db: dict[str, psycopg.Connection[Any]]) -> None:
    for bad in (f"peyto/models@sha256:{DIGEST}", "registry.example.com/peyto/models:latest"):
        with pytest.raises(psycopg.errors.CheckViolation):
            db["api"].execute(INSERT, (bad,))
    db["api"].execute(INSERT, (f"localhost:5000/peyto/models@sha256:{DIGEST}",))


def test_worker_roles_cannot_insert(db: dict[str, psycopg.Connection[Any]]) -> None:
    for role in ("exp", "inf", "monitor", "console"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            db[role].execute(INSERT, (REF,))


def test_only_retired_at_updatable(db: dict[str, psycopg.Connection[Any]]) -> None:
    db["api"].execute(INSERT, (REF,))
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["api"].execute("UPDATE core.model_images SET plugin = 'x'")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db["api"].execute("DELETE FROM core.model_images")
    db["api"].execute("UPDATE core.model_images SET retired_at = now()")
    row = db["api"].execute("SELECT retired_at IS NOT NULL FROM core.model_images").fetchone()
    assert row == (True,)


def test_table_is_owned_by_queue_owner(db: dict[str, psycopg.Connection[Any]]) -> None:
    row = (
        db["super"]
        .execute("SELECT tableowner FROM pg_tables WHERE tablename = 'model_images'")
        .fetchone()
    )
    assert row == ("queue_owner",)
