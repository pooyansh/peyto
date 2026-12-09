"""Principal cache and the pooled API-key lookup."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from peyto.api.deps import hash_key
from peyto.serve.auth import PrincipalCache, get_principal


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class FakePool:
    """Counts lookups; knows one key."""

    def __init__(self) -> None:
        self.lookups = 0
        self.revoked = False

    def connection(self) -> FakePool:
        return self

    def __enter__(self) -> FakePool:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, query: str, args: tuple[Any, ...]) -> Any:
        self.lookups += 1
        known = args[0] == hash_key("good") and not self.revoked
        return SimpleNamespace(fetchone=lambda: ("ann", ["viewer"]) if known else None)


def _request(pool: FakePool, cache: PrincipalCache, key: str | None) -> Any:
    state = SimpleNamespace(pool=pool, principals=cache)
    headers = {} if key is None else {"X-API-Key": key}
    return SimpleNamespace(headers=headers, app=SimpleNamespace(state=state))


def test_a_key_is_looked_up_once_per_ttl_then_again_after_it() -> None:
    clock, pool = Clock(), FakePool()
    cache = PrincipalCache(30.0, clock)
    request = _request(pool, cache, "good")
    assert get_principal(request).name == "ann"
    pool.revoked = True  # revocation is seen only after the TTL
    clock.t = 29.0
    assert get_principal(request).name == "ann"
    assert pool.lookups == 1
    clock.t = 30.0
    with pytest.raises(HTTPException) as caught:
        get_principal(request)
    assert caught.value.status_code == 401 and pool.lookups == 2


@pytest.mark.parametrize("key", [None, "", "bad"])
def test_missing_or_unknown_keys_are_401_and_not_cached(key: str | None) -> None:
    pool = FakePool()
    request = _request(pool, PrincipalCache(), key)
    for _ in range(2):
        with pytest.raises(HTTPException) as caught:
            get_principal(request)
        assert caught.value.status_code == 401
    assert pool.lookups == (0 if not key else 2)


def test_a_cached_principal_is_dropped_when_its_key_expires() -> None:
    from datetime import UTC, datetime, timedelta

    from peyto.api.deps import Principal

    now = datetime(2026, 12, 8, tzinfo=UTC)
    wall = [now]
    cache = PrincipalCache(1000.0, Clock(), lambda: wall[0])
    principal = Principal("ann", frozenset({"viewer"}), now + timedelta(minutes=5))
    cache.put(b"k", principal)
    assert cache.get(b"k") == principal
    wall[0] = now + timedelta(minutes=5)
    assert cache.get(b"k") is None
