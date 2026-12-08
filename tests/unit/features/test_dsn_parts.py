"""DsnParts.from_env rejects missing and empty required settings."""

from __future__ import annotations

import pytest

from peyto.feast_repo.config import DsnParts

ENV = {"FEAST_PG_HOST": "h", "FEAST_PG_DB": "d", "FEAST_PG_USER": "u"}


@pytest.mark.parametrize("name", sorted(ENV))
@pytest.mark.parametrize("value", [None, ""])
def test_missing_or_empty_required_setting_is_rejected(name: str, value: str | None) -> None:
    env = {k: v for k, v in ENV.items() if k != name}
    if value is not None:
        env[name] = value
    with pytest.raises(ValueError, match=f"{name} is not set"):
        DsnParts.from_env(env)


def test_complete_settings_are_read() -> None:
    parts = DsnParts.from_env({**ENV, "FEAST_PG_PORT": "6543"})
    assert (parts.host, parts.database, parts.user, parts.port) == ("h", "d", "u", 6543)
