"""Shared unit-test fixtures."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from peyto.secrets_cli import catalog as ms

TEST_BCRYPT_ROUNDS = 4  # the lowest cost bcrypt accepts


@pytest.fixture(scope="session", autouse=True)
def _cheap_bcrypt() -> Iterator[None]:
    """Hash the demo passwords of the secrets catalog at the lowest cost, for every test.

    The tests check behaviour, not hash strength; the production default is unchanged.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ms, "BCRYPT_ROUNDS", TEST_BCRYPT_ROUNDS)
        yield
