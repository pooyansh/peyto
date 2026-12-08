"""SpecCatalog: TTL reuse, reload, and keeping the old entry when a reload fails."""

from __future__ import annotations

import psycopg
import pytest
from serve_fakes import NAME, make_grid, make_spec

from peyto.serve.catalog import ServedSpec, SpecCatalog, UnknownSpec


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _catalog(loads: list[int], fail: list[bool], clock: Clock) -> SpecCatalog:
    def load(name: str) -> ServedSpec:
        if fail and fail[0]:
            raise psycopg.OperationalError("down")
        loads.append(1)
        return ServedSpec(len(loads), make_spec(), make_grid())

    return SpecCatalog((NAME,), load, ttl=10.0, monotonic=clock)


def test_entries_are_reused_within_the_ttl_and_reloaded_after_it() -> None:
    loads: list[int] = []
    clock = Clock()
    catalog = _catalog(loads, [], clock)
    assert catalog.get(NAME).version == 1
    clock.t = 9.0
    assert catalog.get(NAME).version == 1
    clock.t = 10.0
    assert catalog.get(NAME).version == 2


def test_a_failed_reload_keeps_the_previous_entry() -> None:
    fail = [False]
    clock = Clock()
    catalog = _catalog([], fail, clock)
    first = catalog.get(NAME)
    fail[0] = True
    clock.t = 11.0
    assert catalog.get(NAME) is first


def test_a_spec_that_never_loaded_raises_and_an_unserved_one_is_unknown() -> None:
    catalog = _catalog([], [True], Clock())
    with pytest.raises(psycopg.OperationalError):
        catalog.get(NAME)
    with pytest.raises(UnknownSpec):
        catalog.get("other")
