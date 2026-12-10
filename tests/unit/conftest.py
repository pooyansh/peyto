"""Shared unit-test fixtures."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import make_secrets as ms

TEST_BCRYPT_ROUNDS = 4  # the lowest cost bcrypt accepts


@pytest.fixture(scope="session", autouse=True)
def _cheap_bcrypt() -> Iterator[None]:
    """Hash the demo passwords of ``make_secrets`` at the lowest cost, for every test.

    The tests check behaviour, not hash strength; the production default is unchanged.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ms, "BCRYPT_ROUNDS", TEST_BCRYPT_ROUNDS)
        yield
