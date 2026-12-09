"""Idempotency-key shapes and collision-freedom for the Postgres job queue."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from peyto.jobqueue import job_key

ORIGIN = datetime(2026, 12, 8, 10, 10, tzinfo=UTC)
ORIGIN_ISO = "2026-12-08T10:10:00+00:00"

# Minimal valid arguments per purpose; also drives the missing-argument cases.
VALID: dict[str, dict[str, Any]] = {
    "official": {"spec": "s", "kind": "predict", "origin": ORIGIN},
    "adhoc": {"spec": "s", "kind": "predict", "origin": ORIGIN, "version": 3},
    "shadow": {"spec": "s", "kind": "predict", "origin": ORIGIN, "version": 3},
    "materialize": {"scope": "feast", "trigger": "w123"},
    "rerun": {"request_id": "r1"},
    "dry_run": {"request_id": "r1"},
}


def test_official_key() -> None:
    key = job_key(purpose="official", spec="s", kind="predict", origin=ORIGIN)
    assert key == f"official:s:predict:{ORIGIN_ISO}:champion"


def test_adhoc_key() -> None:
    key = job_key(purpose="adhoc", spec="s", kind="predict", origin=ORIGIN, version=3)
    assert key == f"adhoc:s:predict:{ORIGIN_ISO}:v3"


def test_shadow_key() -> None:
    key = job_key(purpose="shadow", spec="s", kind="predict", origin=ORIGIN, version=3)
    assert key == f"shadow:s:predict:{ORIGIN_ISO}:v3"


def test_materialize_key() -> None:
    assert job_key(purpose="materialize", scope="feast", trigger="w123") == "materialize:feast:w123"


def test_rerun_key() -> None:
    assert job_key(purpose="rerun", request_id="r1") == "rerun:r1"


def test_dry_run_key() -> None:
    assert job_key(purpose="dry_run", request_id="r1") == "dry_run:r1"


def test_same_instant_in_different_zones_gives_same_key() -> None:
    toronto = datetime(2026, 12, 8, 5, 10, tzinfo=ZoneInfo("America/Toronto"))
    assert toronto == ORIGIN  # sanity: same instant, different wall clock
    utc_key = job_key(purpose="official", spec="s", kind="predict", origin=ORIGIN)
    local_key = job_key(purpose="official", spec="s", kind="predict", origin=toronto)
    assert local_key == utc_key


def test_purposes_never_collide_for_same_spec_and_origin() -> None:
    keys = [
        job_key(purpose="official", spec="s", kind="predict", origin=ORIGIN),
        job_key(purpose="adhoc", spec="s", kind="predict", origin=ORIGIN, version=3),
        job_key(purpose="shadow", spec="s", kind="predict", origin=ORIGIN, version=3),
        job_key(purpose="rerun", request_id="r1"),
    ]
    assert len(set(keys)) == len(keys)


def test_versions_never_collide() -> None:
    v3 = job_key(purpose="adhoc", spec="s", kind="predict", origin=ORIGIN, version=3)
    v4 = job_key(purpose="adhoc", spec="s", kind="predict", origin=ORIGIN, version=4)
    assert v3 != v4


MISSING_CASES = [(purpose, name) for purpose, args in VALID.items() for name in args]


@pytest.mark.parametrize(("purpose", "omitted"), MISSING_CASES)
def test_missing_required_argument(purpose: str, omitted: str) -> None:
    args = {k: v for k, v in VALID[purpose].items() if k != omitted}
    with pytest.raises(ValueError, match=omitted):
        job_key(purpose=purpose, **args)


FORBIDDEN_CASES = [
    ("materialize", "spec", "s"),
    ("materialize", "origin", ORIGIN),
    ("materialize", "version", 3),
    ("rerun", "spec", "s"),
    ("rerun", "origin", ORIGIN),
    ("dry_run", "version", 3),
    ("official", "version", 3),
    ("official", "request_id", "r1"),
    ("adhoc", "scope", "feast"),
    ("shadow", "trigger", "w123"),
]


@pytest.mark.parametrize(("purpose", "name", "value"), FORBIDDEN_CASES)
def test_forbidden_argument(purpose: str, name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        job_key(purpose=purpose, **VALID[purpose], **{name: value})


def test_unknown_purpose() -> None:
    with pytest.raises(ValueError, match="unknown purpose"):
        job_key(purpose="bogus", spec="s", kind="predict", origin=ORIGIN)


def test_naive_origin() -> None:
    naive = datetime(2026, 12, 8, 10, 10)
    with pytest.raises(ValueError, match="timezone-aware"):
        job_key(purpose="official", spec="s", kind="predict", origin=naive)


@pytest.mark.parametrize("version", [0, -1])
def test_version_must_be_positive(version: int) -> None:
    with pytest.raises(ValueError, match="version"):
        job_key(purpose="adhoc", spec="s", kind="predict", origin=ORIGIN, version=version)


@pytest.mark.parametrize("command", ["create-key --principal p", "bootstrap-key"])
def test_cli_rejects_empty_roles_before_connecting(command: str) -> None:
    from peyto.api.app import main

    with pytest.raises(SystemExit) as err:
        main([*command.split(), "--roles", " , ", "--dsn", "postgresql://unreachable.invalid/x"])
    assert err.value.code == 2
