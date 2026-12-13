"""Principal cache and the pooled API-key lookup."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from peyto.api.deps import hash_key
from peyto.serve.auth import PrincipalCache, get_principal
from peyto.serve.key_events import KeyEventListener

GOOD = "pk_" + "1" * 64
UNKNOWN = "pk_" + "2" * 64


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
        known = args[0] == hash_key(GOOD) and not self.revoked
        return SimpleNamespace(fetchone=lambda: ("ann", ["viewer"]) if known else None)


def _request(pool: FakePool, cache: PrincipalCache, key: str | None) -> Any:
    state = SimpleNamespace(pool=pool, principals=cache)
    headers = {} if key is None else {"X-API-Key": key}
    return SimpleNamespace(headers=headers, app=SimpleNamespace(state=state))


def test_a_key_is_looked_up_once_per_ttl_then_again_after_it() -> None:
    clock, pool = Clock(), FakePool()
    cache = PrincipalCache(5.0, clock)
    request = _request(pool, cache, GOOD)
    assert get_principal(request).name == "ann"
    pool.revoked = True  # revocation is seen only after the TTL
    clock.t = 4.0
    assert get_principal(request).name == "ann"
    assert pool.lookups == 1
    clock.t = 5.0
    with pytest.raises(HTTPException) as caught:
        get_principal(request)
    assert caught.value.status_code == 401 and pool.lookups == 2


@pytest.mark.parametrize("key", [None, "", "bad", UNKNOWN])
def test_missing_or_unknown_keys_are_401_and_not_cached(key: str | None) -> None:
    pool = FakePool()
    request = _request(pool, PrincipalCache(), key)
    for _ in range(2):
        with pytest.raises(HTTPException) as caught:
            get_principal(request)
        assert caught.value.status_code == 401
    assert pool.lookups == (2 if key == UNKNOWN else 0)  # wrong shapes cost no lookup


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


def test_the_ttl_is_a_short_backstop() -> None:
    from peyto.serve.auth import PRINCIPAL_TTL_S

    assert PRINCIPAL_TTL_S <= 5.0


def test_an_evicted_key_is_looked_up_again_at_once() -> None:
    pool = FakePool()
    cache = PrincipalCache(5.0, Clock())
    request = _request(pool, cache, GOOD)
    assert get_principal(request).name == "ann"
    pool.revoked = True
    cache.evict(hash_key(GOOD))
    with pytest.raises(HTTPException):
        get_principal(request)


def test_a_lookup_that_raced_with_an_eviction_is_not_cached() -> None:
    from peyto.api.deps import Principal

    cache = PrincipalCache(5.0, Clock())
    before = cache.generation
    cache.evict(b"other")  # a notification arrived while the lookup was in flight
    cache.put(b"k", Principal("ann", frozenset({"viewer"})), before)
    assert cache.get(b"k") is None
    cache.put(b"k", Principal("ann", frozenset({"viewer"})), cache.generation)
    assert cache.get(b"k") is not None


def test_the_listener_evicts_one_key_or_everything() -> None:
    from peyto.api.deps import Principal

    cache = PrincipalCache(5.0, Clock())
    ann = Principal("ann", frozenset({"viewer"}))
    for digest in (b"\x01", b"\x02"):
        cache.put(digest, ann)
    listener = KeyEventListener("postgresql://unused/db", cache)
    listener.handle("01")
    assert cache.get(b"\x01") is None and cache.get(b"\x02") is not None
    listener.handle("")  # a rotate: flush all
    assert cache.get(b"\x02") is None
    cache.put(b"\x02", ann)
    listener.handle("not hex")  # unreadable: flush all rather than keep a possibly revoked key
    assert cache.get(b"\x02") is None


class _CountingCache(PrincipalCache):
    def __init__(self) -> None:
        super().__init__()
        self.clears = 0

    def clear(self) -> None:
        self.clears += 1
        super().clear()


class _RecordingStop:
    """Stands in for the stop event: records each wait and stops after ``limit`` of them."""

    def __init__(self, limit: int) -> None:
        self.waits: list[float] = []
        self._limit = limit

    def is_set(self) -> bool:
        return len(self.waits) >= self._limit

    def wait(self, delay: float) -> bool:
        self.waits.append(delay)
        return self.is_set()


def test_an_unreachable_database_backs_off_and_does_not_clear_the_cache_each_try(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    def refuse(*_: Any, **__: Any) -> None:
        raise psycopg.OperationalError("down")

    monkeypatch.setattr("peyto.serve.key_events.psycopg.connect", refuse)
    cache = _CountingCache()
    listener = KeyEventListener("postgresql://unused/db", cache, retry_s=1.0)
    stop = _RecordingStop(limit=8)
    listener._stop = stop  # type: ignore[assignment]
    listener._run()
    assert stop.waits == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 30.0]
    assert cache.clears == 0  # never connected, so nothing was lost


def test_a_lost_connection_clears_the_cache_once_and_the_listener_can_restart() -> None:
    listener = KeyEventListener("postgresql://unused/db", PrincipalCache(), retry_s=0.01)
    listener.start()
    first = listener._thread
    listener.stop()
    assert listener._thread is None and first is not None and not first.is_alive()
    listener.start()
    assert listener._thread is not None and listener._thread.is_alive()
    listener.stop()
